#!/usr/bin/env python3
"""独立全流程：按目标面顺时针旋转，再复用最新连续复位与固定翻转。"""
import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import actionlib
from actionlib_msgs.msg import GoalStatus
import numpy as np
import rosnode
import rospkg
import rospy
from geometry_msgs.msg import TransformStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool
import yaml

import agent_hw
import continuous_reset_flip_trial as continuous
from cube_avoidance import CubeAvoidancePlanner, CubeAvoidanceUnavailable
from four_finger_collision import prepare_four_finger_collision
from leap_hardware.guarded_ft import load_limits
from leap_hardware.srv import face_pose, face_poseRequest
from leap_task_B.msg import RunPolicyAction, RunPolicyGoal
from leap_task_B.taskB_utils import (DESIRED_YAW_DICT, get_euler_from_quat, get_z_axis_from_pos_quat,
                                    get_z_up_quat)
from middle_thumb_trial import (CENTER_HEIGHT, CENTER_TIP_OFFSET, HELD_MOTORS, HELD_SIM, RAD_PER_TICK,
                                CenteredPlanUnreachable, middle_thumb_raw_target)
from parallel_reset_planner import MIDDLE_CONTACT_MARGIN_M, ParallelResetPlanners
from reset_feedback_guard import ResetActionPreempted, ResetTrackingError
from ring_thumb_trial_planner import (CONTACT_OFFSET_M, FINGERS, HELD_MOTORS as RING_HELD_MOTORS,
                                      PLAN_HEIGHT_M, THUMB_PRECONTACT_GAP_M, cube_yaw_offset_deg)
from worldx_reset_trial import PLAN_REJECTION_STATUS_PREFIX, check_trial_conflicts, measure_pose
from worldx_reset_trial_planner import cube_edge_yaw_deg, horizontal_rotation
from thumb_return_clearance import ThumbReturnPlanner, predicted_return_cube


ACTION = "/full_reorientation_flow/run_policy"
TARGET_TOPIC = "/full_reorientation_flow_view/trial_target_xy"
ROTATION_REGION = Path(__file__).resolve().with_name("rotation_start_cylinder_20261130.json")
ROTATION_RESET = "RESET_FOR_ROTATION_FULL_FLOW"
ROTATE = "ROT_CW"
FLIP = continuous.POLICY
REGION_CHANGED = "旋转起点不在范围："
NEED_ROTATION = "翻转前需重新旋转："
RECHECK_FLIP = "视觉恢复后重新检查翻转位置："
WAIT_FOR_ADJUSTMENT = "复位规划无解，等待手动调整："
ROTATION_TIMEOUT_S = 30.
ROTATION_FACE_WAIT_S = 1.
ROTATION_Y_LIMIT_M = .080
FACE_SERVICE_TIMEOUT_S = 1.
ROTATION_VISION_MAX_AGE_S = .5
TRANSITION_MAX_SPEED_DEG_S = 60.
TRANSITION_MIN_TIME_S = .2
PRECONTACT_MAX_YAW_CHANGE_DEG = 20.
UPWARD_FACE_MIN_Z = math.cos(math.pi / 4.)
MIDDLE_PREFERENCE_MARGIN_MM = .5
CYCLE = ("A", "B", "C", "D", "E", "F", "E", "D", "C", "B")


def load_rotation_region(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        center = tuple(map(float, data["center_xy_mm"]))
        radius = float(data["radius_mm"])
        theta = tuple(map(float, data["theta_deg"]))
        if (data["frame_id"] != "world" or len(center) != 2 or len(theta) != 2 or
                not all(map(math.isfinite, (*center, radius, *theta))) or radius <= 0. or
                not (-45. <= theta[0] <= 0. <= theta[1] <= 45.)):
            raise ValueError("旋转范围、XY 中心或 θ=0 目标无效")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise RuntimeError("无法加载旋转起点范围 {}：{}".format(path, exc)) from exc
    return (*center, 0.), (*center, radius, *theta)


def inside_rotation_region(pose, region):
    x, y, theta = pose
    cx, cy, radius, theta_min, theta_max = region
    return (all(map(math.isfinite, (x, y, theta))) and
            math.hypot(x - cx, y - cy) <= radius + 1e-9 and
            theta_min - 1e-9 <= theta <= theta_max + 1e-9)


def angle_distance(first, second):
    return abs(math.atan2(math.sin(first - second), math.cos(first - second)))


class RotationRegionChanged(Exception):
    """The latest cube pose left the measured rotation-start envelope."""


class NeedRotation(Exception):
    """Reset changed the face direction before the fixed flip."""


class RecheckFlip(Exception):
    """The cube moved out of the flip region while awaiting vision."""


class VisionUnavailable(RuntimeError):
    """No valid camera observation is currently available."""


class RotationVisionPause(Exception):
    """Leave the policy loop without sending a target based on stale vision."""


class RotationYGuardPreempted(Exception):
    """Stop a rotation transition without releasing torque or moving the hand."""


class RotationAutomaticPreempted(Exception):
    """An automatic rotation stop completed its normal hand reset."""


class RotationFaceWaitTimeout(Exception):
    """No stable upward face was observed before the rotation deadline."""


class RotationFaceWaitInterrupted(Exception):
    """The cube pose or Y guard changed while waiting for a stable face."""


class UpwardFaceChanged(Exception):
    """A stable camera observation found a different face pointing up."""

    def __init__(self, face):
        self.face = face
        super().__init__(face)


class ResetCandidatesExhausted(CenteredPlanUnreachable):
    """No complete safe reset path has an IK error below the requested bound."""


class ThumbReturnReplan(Exception):
    """The observed cube or measured joints invalidated a return command."""


class ManualResetNeeded(Exception):
    """Keep the guarded hand running while the operator adjusts the cube."""


class FaceAndCubeObserver:
    """Read recent world poses and the same face orientations as Task B."""

    def __init__(self):
        self._lock = threading.Lock()
        self._service_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._pending_face = None
        self._cube = None
        self._control_fail = False
        self._cube_sub = rospy.Subscriber("/object_transform", TransformStamped, self._on_cube, queue_size=1)
        self._fail_sub = rospy.Subscriber("/hand_control_fail", Bool, self._on_control_fail, queue_size=1)
        while not rospy.is_shutdown():
            try:
                rospy.wait_for_service("/face_pose", timeout=1.)
                break
            except rospy.ROSException:
                rospy.logwarn_throttle(5., "等待相机方块面识别服务 /face_pose")
        if rospy.is_shutdown():
            raise RuntimeError("ROS 已关闭")
        self._face_service = rospy.ServiceProxy("/face_pose", face_pose)

    def _on_cube(self, message):
        p, q = message.transform.translation, message.transform.rotation
        cube = (p.x, p.y, p.z, q.x, q.y, q.z, q.w)
        stamp = message.header.stamp.to_sec()
        if (message.header.frame_id.lstrip("/") != "world" or stamp <= 0 or
                not all(map(math.isfinite, cube)) or math.hypot(*cube[3:]) < 1e-6):
            sample = None
        else:
            sample = (cube, stamp, time.monotonic())
        with self._lock:
            self._cube = sample

    def _on_control_fail(self, message):
        with self._lock:
            self._control_fail = bool(message.data)

    def clear_control_fail(self):
        with self._lock:
            self._control_fail = False

    def control_failed(self):
        with self._lock:
            return self._control_fail

    def latest_cube(self):
        with self._lock:
            sample = self._cube
        if sample is None:
            return None
        cube, stamp, received = sample
        if not -.1 <= rospy.get_time() - stamp <= .5 or time.monotonic() - received > .5:
            return None
        if cube[2] < continuous.MIN_CUBE_Z_M:
            raise VisionUnavailable("方块 world Z={:.1f} mm 明显无效".format(cube[2] * 1000.))
        return cube

    def wait_cube(self, interrupt=None):
        while not rospy.is_shutdown():
            if interrupt is not None:
                interrupt()
            try:
                cube = self.latest_cube()
            except VisionUnavailable:
                cube = None
            if cube is not None:
                return cube
            rospy.logwarn_throttle(5., "等待相机恢复有效的 world 方块位姿，保持当前电机目标")
            time.sleep(.05)
        raise RuntimeError("ROS 已关闭")

    def face(self, name, *, timeout=None, interrupt=None):
        request = face_poseRequest()
        request.face = name
        timeout = FACE_SERVICE_TIMEOUT_S if timeout is None else timeout
        deadline = time.monotonic() + timeout
        while True:
            with self._pending_lock:
                if self._pending_face is None:
                    done, result = threading.Event(), {}

                    def query():
                        try:
                            with self._service_lock:
                                result["response"] = self._face_service(request)
                        except Exception as exc:
                            result["error"] = exc
                        finally:
                            done.set()

                    self._pending_face = (name, done, result)
                    threading.Thread(target=query, name="face_pose_query", daemon=True).start()
                pending_name, done, result = self._pending_face
            # Only one call may remain in flight if the ROS service hangs.
            while not done.is_set():
                if interrupt is not None:
                    interrupt()
                remaining = deadline - time.monotonic()
                if remaining <= 0.:
                    result["expired"] = True
                    raise VisionUnavailable("读取方块面 {} 超时".format(pending_name))
                done.wait(min(.05, remaining) if interrupt is not None else remaining)
            if interrupt is not None:
                interrupt()
            with self._pending_lock:
                if self._pending_face is not None and self._pending_face[1] is done:
                    self._pending_face = None
            if pending_name != name:
                continue
            if result.get("expired"):
                raise VisionUnavailable("读取方块面 {} 的响应已过期".format(name))
            if "error" in result:
                raise VisionUnavailable("读取方块面 {} 失败：{}".format(name, result["error"])) from result["error"]
            response = result["response"]
            break
        if not response.visible:
            return None
        try:
            pose = np.asarray(response.pose, dtype=float)
            if pose.shape != (7,) or not np.isfinite(pose).all() or np.linalg.norm(pose[3:]) < 1e-6:
                raise ValueError("invalid face pose")
            yaw = float(get_euler_from_quat(pose[3:])[2])
            vertical = float(get_z_axis_from_pos_quat(pose[:3], pose[3:])[2])
        except (TypeError, ValueError) as exc:
            raise VisionUnavailable("方块面 {} 的位姿无效".format(name)) from exc
        return yaw, vertical

    def wait_face(self, name, interrupt=None, detect_change=False):
        while not rospy.is_shutdown():
            if interrupt is not None:
                interrupt()
            try:
                result = self.face(name) if self.latest_cube() is not None else None
            except VisionUnavailable:
                result = None
            if result is not None and (not detect_change or result[1] > UPWARD_FACE_MIN_Z):
                return result
            if detect_change:
                try:
                    cube_available = self.latest_cube() is not None
                except VisionUnavailable:
                    cube_available = False
                if cube_available:
                    observed = self.initial_face()
                    if observed != name:
                        raise UpwardFaceChanged(observed)
                    continue
            rospy.logwarn_throttle(5., "等待相机重新识别当前面 %s，保持当前电机目标", name)
            time.sleep(.1)
        raise RuntimeError("ROS 已关闭")

    def initial_face(self, *, timeout=None, interrupt=None):
        candidate, consecutive = None, 0
        deadline = None if timeout is None else time.monotonic() + timeout

        def check():
            if interrupt is not None:
                interrupt()
            if deadline is not None and time.monotonic() >= deadline:
                raise RotationFaceWaitTimeout()

        while not rospy.is_shutdown():
            check()
            self.wait_cube(interrupt=check if deadline is not None or interrupt is not None else None)
            upward = []
            for name in "ABCDEF":
                check()
                try:
                    if deadline is None and interrupt is None:
                        pose = self.face(name)
                    else:
                        remaining = FACE_SERVICE_TIMEOUT_S if deadline is None else max(0., deadline - time.monotonic())
                        pose = self.face(name, timeout=min(FACE_SERVICE_TIMEOUT_S, remaining), interrupt=check)
                except VisionUnavailable:
                    upward = []
                    break
                if pose is not None and pose[1] > UPWARD_FACE_MIN_Z:
                    upward.append(name)
            face = upward[0] if len(upward) == 1 else None
            if face is not None and face == candidate:
                consecutive += 1
            else:
                candidate, consecutive = face, 1 if face else 0
            if consecutive >= 3:
                check()
                return candidate
            rospy.loginfo_throttle(5., "等待相机稳定识别唯一的朝上面")
            time.sleep(.2 if deadline is None else min(.2, max(0., deadline - time.monotonic())))
        raise RuntimeError("ROS 已关闭")

    def face_after_flip(self, current, target):
        candidate, consecutive = None, 0
        while not rospy.is_shutdown():
            try:
                have_cube = self.latest_cube() is not None
                current_pose = self.face(current) if have_cube else None
                target_pose = self.face(target) if have_cube else None
            except VisionUnavailable:
                have_cube = False
            if have_cube:
                current_up = current_pose is not None and current_pose[1] > UPWARD_FACE_MIN_Z
                target_up = target_pose is not None and target_pose[1] > UPWARD_FACE_MIN_Z
                observed = target if target_up and not current_up else current if current_up and not target_up else None
                if observed is not None and observed == candidate:
                    consecutive += 1
                else:
                    candidate, consecutive = observed, 1 if observed else 0
                if consecutive >= 3:
                    return candidate
            else:
                candidate, consecutive = None, 0
            rospy.logwarn_throttle(5., "等待相机稳定识别翻转后的方块面")
            time.sleep(.2)
        raise RuntimeError("ROS 已关闭")


class FullFlowPlayer(continuous.ContinuousTrialPlayer):
    node_name = "full_reorientation_flow_agent"
    trial_action = ACTION
    trial_topic = TARGET_TOPIC
    load_policy_checkpoints = True
    centered_trial_policies = continuous.ContinuousTrialPlayer.centered_trial_policies + (ROTATION_RESET, "RESET_HAND", ROTATE)
    full_flow_cube_margin = -.006
    full_flow_x_tolerance_mm = 2.
    full_flow_ring_avoidance_ticks = (1408, 2378, 2642, 2812, 1642, 2258, 2840, 2655)
    flip_offsets = dict(continuous.FLIP_OFFSETS, thumb_x_mm=5.)
    rot_cw_thumb_min_z_m = .060

    def _full_flow_motion_duration(self, current, target):
        current, target = np.asarray(current, dtype=float), np.asarray(target, dtype=float)
        if (current.shape != (16,) or target.shape != (16,) or
                not np.isfinite(current).all() or not np.isfinite(target).all() or
                not math.isfinite(self.control_hz) or self.control_hz <= 0.):
            raise ResetTrackingError("无法根据有效关节状态计算限速过渡时间")
        travel = math.degrees(float(np.max(np.abs(target - current))))
        # Leave one encoder tick of headroom for rounding each command.
        max_step = TRANSITION_MAX_SPEED_DEG_S / self.control_hz - 360. / 4096.
        if max_step <= 0.:
            raise ResetTrackingError("控制频率过高，无法按电机分辨率限制关节速度")
        steps = max(math.ceil(TRANSITION_MIN_TIME_S * self.control_hz), math.ceil(travel / max_step))
        duration = steps / self.control_hz
        self._log_action("限速过渡: 最大关节行程 %.1f°，上限 %.1f°/s，计划 %.2f 秒",
                         travel, TRANSITION_MAX_SPEED_DEG_S, duration)
        return duration

    def __init__(self, rotation_target, rotation_faces, *args):
        self.rotation_target = rotation_target
        self.rotation_faces = rotation_faces
        self.rotation_deployed = threading.Event()
        self.normal_rotation_stop = threading.Event()
        self.rotation_vision_ready = threading.Event()
        self.rotation_vision_stamp = 0.
        self.rotation_waiting = threading.Event()
        self.rotation_grasp_pause = threading.Event()
        self.rotation_y_guard_triggered = threading.Event()
        self.rotation_y_guard_holding = threading.Event()
        self.rotation_y_guard_pose = None
        self._rotation_y_guard_lock = threading.Lock()
        self._rotation_command_checks = False
        self._full_flow_probe_middle = False
        self._full_flow_probe_ring = False
        self._full_flow_cached_middle = None
        self._full_flow_cached_ring = None
        self._full_flow_precontact_replan = False
        self._full_flow_excluded_methods = set()
        self._full_flow_prepared_kind = None
        self._ineffective_edge_cube = None
        self.vision = None
        self.expected_face = None
        self.expected_yaw = None
        self.yaw_tolerance = None
        self.workflow_ready = False
        super().__init__(*args)
        CubeAvoidancePlanner.prepare_model(self.grasp_commander.leap_kin.model)
        self._parallel_reset_planners = ParallelResetPlanners()
        rospy.on_shutdown(self._parallel_reset_planners.close)
        self._four_finger_collision = prepare_four_finger_collision(self.grasp_commander.leap_kin.model)

    def execute_cb(self, goal):
        if not self.workflow_ready or goal.policy_name not in ("RESET_HAND", ROTATION_RESET, ROTATE, FLIP):
            self._action_server.set_aborted(text="全流程未就绪或动作不受支持")
            return
        self.trial_start_pose = self.trial_end_pose = None
        agent_hw.MultiHardwarePlayer.execute_cb(self, goal)

    def _execute_cb(self, goal):
        if goal.policy_name in (ROTATION_RESET, FLIP):
            self._full_flow_excluded_methods.clear()
            self._full_flow_precontact_replan = False
            self._full_flow_prepared_kind = None
        if goal.policy_name == ROTATION_RESET:
            self.current_policy_name = ROTATION_RESET
            previous_target, previous_xy = self.trial_target, self.trial_target_xy
            self.trial_target = self.rotation_target
            self.trial_target_xy = np.asarray(self.rotation_target[:2], dtype=float) / 1000.
            self.publish_target(self.trial_target_xy)
            try:
                self._run_rotation_reset()
            except ResetCandidatesExhausted as exc:
                self._action_server.set_aborted(text=WAIT_FOR_ADJUSTMENT + str(exc))
                return
            finally:
                self.trial_target, self.trial_target_xy = previous_target, previous_xy
                self.publish_target(self.trial_target_xy)
            self._action_server.set_succeeded()
        elif goal.policy_name == ROTATE:
            self._fast_reset_target_raw = None
            self.current_policy_name = ROTATE
            self.rotation_deployed.clear()
            self.normal_rotation_stop.clear()
            previous_time = self.smooth_move_time
            self.smooth_move_time = 1.5  # Match clockwise_z_offset_trial.py.
            try:
                self._require_rotation_start()
                # The rotation grasp moves all fingers from measured feedback;
                # do not insert a separate passive-finger return beforehand.
                self._centered_return_raw = None
                agent_hw.MultiHardwarePlayer._execute_cb(self, goal)
            except RotationYGuardPreempted:
                self.grasp_commander.reset_fingertip_radius()
                self._log_action("旋转 Y 保护：已停止动作，保持当前手势")
                self._action_server.set_preempted()
            except RotationAutomaticPreempted:
                self.grasp_commander.reset_fingertip_radius()
                self._action_server.set_preempted()
            except RotationRegionChanged as exc:
                self._action_server.set_aborted(text=REGION_CHANGED + str(exc))
            except (ResetActionPreempted, ResetTrackingError):
                raise
            except Exception as exc:
                raise ResetTrackingError("顺时针执行失败：{}".format(exc)) from exc
            finally:
                self.smooth_move_time = previous_time
        elif goal.policy_name == FLIP:
            try:
                continuous.ContinuousTrialPlayer._execute_cb(self, goal)
            except NeedRotation as exc:
                self._action_server.set_aborted(text=NEED_ROTATION + str(exc))
            except RecheckFlip as exc:
                self._action_server.set_aborted(text=RECHECK_FLIP + str(exc))
            except ResetCandidatesExhausted as exc:
                self._action_server.set_aborted(text=WAIT_FOR_ADJUSTMENT + str(exc))
        else:
            agent_hw.MultiHardwarePlayer._execute_cb(self, goal)

    def _observe_cube(self, stage):
        """Wait for a fresh valid pose at a decision boundary, without moving."""
        waiting = False
        while not rospy.is_shutdown():
            cube = continuous.fresh_world_cube(lambda: self._check_reset_interrupt(True))
            if cube is not None and cube[2] >= continuous.MIN_CUBE_Z_M:
                pose = measure_pose(cube)
                if waiting:
                    self._record(stage, pose, "camera_restored")
                    self._log_action("相机已恢复有效方块位姿，重新检查后继续")
                self._log_action("连续测试: %s 方块 X=%.2f mm，Y=%.2f mm，θ=%+.2f°", stage, *pose)
                return cube
            if not waiting:
                self._record(stage, decision="waiting_for_camera")
                self._log_action("等待相机恢复有效方块位姿，保持当前电机目标")
                waiting = True
            rospy.logwarn_throttle(5., "等待相机恢复有效方块位姿，保持当前电机目标")
            time.sleep(.1)
        raise ResetTrackingError("ROS 已关闭")

    def read_cube(self):
        # The ring/thumb planner calls this before and after its bounded move.
        # Reject stale/invalid samples by waiting for the next usable pose.
        cube = np.asarray(self._observe_cube("ring_pose_check"), dtype=float)
        return cube, continuous.cube_yaw_offset_deg(cube[3:])

    def read_supported_pose(self):
        waiting = False
        while not rospy.is_shutdown():
            try:
                result = super().read_supported_pose(check_tilt=False)
                if waiting:
                    self._log_action("方块位姿重新满足双指规划条件")
                return result
            except CenteredPlanUnreachable as exc:
                if not waiting:
                    self._log_action("方块高度不满足双指规划，保持电机目标并等待：%s", exc)
                    waiting = True
                rospy.logwarn_throttle(5., "等待方块高度满足双指规划条件")
                self._check_reset_interrupt(True)
                time.sleep(.1)
        raise ResetTrackingError("ROS 已关闭")

    def _middle_thumb_trial_start(self):
        # The inherited routine makes its own fresh camera read. It can still
        # race with a camera dropout after the previous decision-boundary read.
        while not rospy.is_shutdown():
            self._observe_cube("middle_pose_wait")
            try:
                return super()._middle_thumb_trial_start()
            except ResetTrackingError as exc:
                if not str(exc).startswith(("没有新的方块位姿", "方块位姿坐标系或时间无效", "方块 world Z=")):
                    raise
            except CenteredPlanUnreachable as exc:
                if str(exc) != "方块位姿无效":
                    raise
            self._log_action("方块位姿暂不可用，保持当前电机目标并等待相机恢复")
        raise ResetTrackingError("ROS 已关闭")

    def _require_rotation_start(self):
        self._check_command_conflicts()
        cube = self._observe_cube("rotation_start_check")
        pose = measure_pose(cube)
        if not inside_rotation_region(pose, self.rotation_faces):
            self._record("rotation_start_check", pose, "outside")
            raise RotationRegionChanged("X={:.2f} mm，Y={:.2f} mm，θ={:+.2f}°".format(*pose))
        self._record("rotation_start_check", pose, "inside")
        return cube

    def grasp_object(self):
        if self.current_policy_name == ROTATE:
            # The inherited branch may have moved avoidance fingers after the
            # first check; recheck the cube immediately before grasp planning.
            self._require_rotation_start()
            original_proxy = self.object_state_proxy
            # Use a fresh checked world pose rather than the object service's
            # potentially stale cached value during grasp planning.
            self.object_state_proxy = lambda: SimpleNamespace(pose=self._require_rotation_start())
            try:
                return super().grasp_object()
            finally:
                self.object_state_proxy = original_proxy
        return super().grasp_object()

    def _clear_rotation_y_guard(self):
        with self._rotation_y_guard_lock:
            self.rotation_y_guard_pose = None
            self.rotation_y_guard_triggered.clear()

    def _latch_rotation_y_guard(self, cube):
        if cube is None or cube[1] <= ROTATION_Y_LIMIT_M:
            return False
        with self._rotation_y_guard_lock:
            if not self.rotation_y_guard_triggered.is_set():
                self.rotation_y_guard_pose = tuple(cube)
                self.rotation_y_guard_triggered.set()
        self.rotation_vision_ready.clear()
        return True

    def _check_reset_interrupt(self, enable_preempt):
        if self.current_policy_name == ROTATE:
            while True:
                if (self.rotation_y_guard_triggered.is_set() or
                        (self.rotation_y_guard_holding.is_set() and self._action_server.is_preempt_requested())):
                    raise RotationYGuardPreempted()
                try:
                    cube = self.vision.latest_cube()
                except VisionUnavailable:
                    cube = None
                if self._latch_rotation_y_guard(cube):
                    raise RotationYGuardPreempted()
                if enable_preempt and self._action_server.is_preempt_requested():
                    if self.normal_rotation_stop.is_set():
                        self.preempt_cb()
                        raise RotationAutomaticPreempted()
                    break
                pause = getattr(self, "rotation_grasp_pause", None)
                if not enable_preempt or pause is None or not pause.is_set():
                    break
                if rospy.is_shutdown():
                    raise ResetTrackingError("ROS 已关闭，无法确认电机到位")
                time.sleep(.05)
        return super()._check_reset_interrupt(enable_preempt)

    def _rotation_vision_allowed(self):
        try:
            cube = self.vision.latest_cube()
        except VisionUnavailable:
            cube = None
        if self.rotation_y_guard_triggered.is_set() or self._latch_rotation_y_guard(cube):
            self.rotation_vision_ready.clear()
            return False
        if (not self.rotation_vision_ready.is_set() or
                not 0. <= time.monotonic() - self.rotation_vision_stamp <= ROTATION_VISION_MAX_AGE_S or
                cube is None):
            # Only the coordinator may reauthorize motion after observing a
            # fresh cube *and* checking the face and target angle again.
            self.rotation_vision_ready.clear()
            return False
        return True

    def check_hand_control_failed(self):
        if self.current_policy_name == ROTATE:
            if not self._rotation_vision_allowed():
                raise RotationVisionPause()
            try:
                cube = self.vision.latest_cube()
            except VisionUnavailable:
                cube = None
            if cube is None:
                raise RotationVisionPause()
            # The generic checker uses /object_state, which can still return
            # stale data or fail independently of the fresh transform.
            original_proxy = self.object_state_proxy
            self.object_state_proxy = lambda: SimpleNamespace(pose=cube)
            try:
                return super().check_hand_control_failed()
            finally:
                self.object_state_proxy = original_proxy
        return super().check_hand_control_failed()

    def _deploy_current_policy(self, recorder=None):
        if self.current_policy_name != ROTATE:
            return super()._deploy_current_policy(recorder)
        original_command = self.leap_hw.command_joint_position
        self._rotation_command_checks = True
        next_conflict_check = 0.

        def checked_command(commands):
            nonlocal next_conflict_check
            if self._rotation_command_checks and not self._rotation_vision_allowed():
                raise RotationVisionPause()
            if self._rotation_command_checks:
                try:
                    now = time.monotonic()
                    if now >= next_conflict_check:
                        self._check_command_conflicts()
                        next_conflict_check = now + .5
                    if self.leap_hw.pub_joint.get_num_connections() < 1:
                        raise RuntimeError("旋转命令未连接守护驱动")
                except Exception as exc:
                    raise ResetTrackingError("旋转命令检查失败：{}".format(exc)) from exc
            sent = original_command(commands)
            if self._rotation_command_checks and not sent:
                raise ResetTrackingError("顺时针旋转命令发送失败")
            return sent

        self.leap_hw.command_joint_position = checked_command
        try:
            self.rotation_deployed.set()
            while True:
                try:
                    return super()._deploy_current_policy(recorder)
                except RotationVisionPause:
                    self.rotation_waiting.set()
                    self._log_action("旋转暂停：等待有效方块位姿，保持当前电机目标")
                    next_check = 0.
                    try:
                        while not self._rotation_vision_allowed():
                            if self._action_server.is_preempt_requested():
                                self.preempt_cb()
                                self._action_server.set_preempted()
                                return
                            if rospy.is_shutdown():
                                raise ResetTrackingError("ROS 已关闭")
                            if time.monotonic() >= next_check:
                                self._check_command_conflicts()
                                if self.leap_hw.pub_joint.get_num_connections() < 1:
                                    raise ResetTrackingError("旋转命令未连接守护驱动")
                                next_check = time.monotonic() + .5
                            time.sleep(.05)
                        if self._action_server.is_preempt_requested():
                            self.preempt_cb()
                            self._action_server.set_preempted()
                            return
                    finally:
                        self.rotation_waiting.clear()
                    self._log_action("视觉已恢复，使用最新电机反馈重新初始化旋转策略")
        finally:
            self._rotation_command_checks = False
            self.rotation_vision_ready.clear()
            self.rotation_waiting.clear()
            self.leap_hw.command_joint_position = original_command

    def preempt_cb(self):
        self._rotation_command_checks = False
        if self.current_policy_name == ROTATE and self.rotation_y_guard_holding.is_set():
            self._log_action("旋转 Y 保护：已停止动作，保持当前手势")
            return
        if self.current_policy_name == ROTATE and self.normal_rotation_stop.is_set():
            return agent_hw.MultiHardwarePlayer.preempt_cb(self)
        raise ResetActionPreempted()

    def _flip(self):
        while not rospy.is_shutdown():
            self._check_reset_interrupt(True)
            cube = self._observe_cube("pre_flip_face_check")
            try:
                face = self.vision.face(self.expected_face)
            except VisionUnavailable:
                face = None
            if face is not None and face[1] > UPWARD_FACE_MIN_Z:
                try:
                    current_cube = self.vision.latest_cube()
                except VisionUnavailable:
                    current_cube = None
                if current_cube is not None:
                    cube = current_cube
                    break
            rospy.logwarn_throttle(5., "等待相机识别到朝上的当前面 %s", self.expected_face)
            time.sleep(.1)
        else:
            raise ResetTrackingError("ROS 已关闭")
        # Waiting can invalidate the earlier flip-region check.
        pose = measure_pose(cube)
        yaw, _ = face
        error = angle_distance(yaw, self.expected_yaw)
        if error >= math.pi / 4.:
            self._record("flip_check", pose, "wrong_target", "face_yaw_error_deg={:.2f}".format(math.degrees(error)))
            raise NeedRotation("复位未达到目标方向：当前面 {} 需角度 {:.1f}°，当前 {:.1f}°，误差 {:.1f}°".format(
                self.expected_face, math.degrees(self.expected_yaw), math.degrees(yaw), math.degrees(error)))
        if not continuous.inside_tolerance(pose, self.trial_target, self.tolerance_faces):
            self._record("flip_check", pose, "outside", "retry_reset_check")
            raise RecheckFlip("方块已离开翻转范围")
        self._record("flip_check", pose, "inside", "fixed_flip")
        # The replay moves all fingers directly to its own first frame.
        self._centered_return_raw = None
        self._fast_reset_target_raw = None
        return super()._flip()

    def _full_flow_validate_cube_unchanged(self, before, after):
        if (not continuous.edge_pose_unchanged(before, after, x_tolerance_mm=self.full_flow_x_tolerance_mm) or
                continuous.reset_pose_moved(measure_pose(before), measure_pose(after),
                                            x_tolerance_mm=self.full_flow_x_tolerance_mm) or
                np.linalg.norm(np.asarray(before)[:2] - np.asarray(after)[:2]) > .002 + 1e-12):
            raise continuous.ResetStartChanged()

    def _full_flow_check_precontact(self, cached):
        """Re-read the cube after approach and reject a large full-yaw change."""
        observed = self._observe_cube("reset_precontact_check")
        before = get_euler_from_quat(get_z_up_quat(cached["cube"][3:]))[2]
        after = get_euler_from_quat(get_z_up_quat(observed[3:]))[2]
        change = math.degrees(math.atan2(math.sin(after - before), math.cos(after - before)))
        needs_replan = abs(change) > PRECONTACT_MAX_YAW_CHANGE_DEG + 1e-9
        kind = cached.get("kind", "")
        self._record("reset_precontact_check", measure_pose(observed),
                     "replan" if needs_replan else "continue",
                     "kind={}, yaw_change_deg={:+.2f}".format(kind, change))
        self._log_action("复位预接触检查: 方块朝向变化 %+.1f°，阈值 %.1f°", change,
                         PRECONTACT_MAX_YAW_CHANGE_DEG)
        if needs_replan:
            self._full_flow_precontact_replan = True
            self._log_action("预接触后方块朝向变化超过阈值，保持当前手势并重新规划")
            raise continuous.ResetStartChanged()

    def _cube_avoidance_planner(self, cube, start_raw, limits):
        if getattr(self, "_full_flow_probe_ring", False) or getattr(self, "_full_flow_cached_ring", None) is not None:
            fingers = ("finger2", "thumb")
        elif (getattr(self, "_full_flow_probe_middle", False) or
              getattr(self, "_full_flow_cached_middle", None) is not None):
            fingers = ("finger1", "thumb")
        else:
            fingers = None
        return CubeAvoidancePlanner(self.grasp_commander.leap_kin.model, self.leap_hw, limits,
                                    start_raw, cube, lambda: self._check_reset_interrupt(True),
                                    cube_margin=self.full_flow_cube_margin, reuse_model=True,
                                    simplify_path=True, active_fingers=fingers)

    def _full_flow_validate_cached_start(self, cached, cube, raw, goal_xy):
        self._full_flow_validate_cube_unchanged(cached["cube"], cube)
        if not np.allclose(goal_xy, cached["goal_xy"], atol=1e-9, rtol=0.):
            raise continuous.ResetStartChanged()
        # Reuse only if the hand has not moved beyond its existing feedback
        # tolerance during the candidate search.
        error = np.rad2deg(np.max(np.abs(np.asarray(raw) - cached["raw"])))
        if not math.isfinite(error) or error > self.reset_feedback.tolerance_deg:
            raise continuous.ResetStartChanged()

    def _validate_cached_approach(self, avoidance, start_sim, path, held_motors, extra_clear=None):
        current = np.asarray(start_sim, dtype=float)
        checked = []
        for point in path:
            if not avoidance.segment_clear(current, point, held_motors, extra_clear=extra_clear):
                raise CubeAvoidanceUnavailable("实测起点到缓存预接触路径未通过避碰检查")
            current = avoidance.quantize(point, held_motors)
            if current is None:
                raise CubeAvoidanceUnavailable("缓存的预接触路径超出关节范围")
            checked.append(current)
        return checked

    def _check_reused_error(self, cached, error_mm):
        limit = cached["allowed_error_mm"]
        self._record("reset_reuse_check", decision=cached["kind"],
                     detail="max_ik_error_mm={:.3f}, limit_mm={:.1f}".format(error_mm, limit))
        if not math.isfinite(error_mm) or error_mm > limit or (limit == 4. and error_mm >= 4.):
            raise CenteredPlanUnreachable("复核缓存路径的指尖误差 {:.2f} mm 超过本次 {:.1f} mm 范围".format(
                error_mm, limit))

    def _full_flow_four_clear(self, joints):
        if not self._four_finger_collision.clear(joints):
            raise ResetCandidatesExhausted("中指复位的实测起点未通过手指间距检查")
        return True

    def _full_flow_four_preparation_clear(self, joints):
        if not self._four_finger_collision.clear(joints):
            raise CubeAvoidanceUnavailable("reset_hand 准备姿态未通过手指间距检查")
        return True

    def _full_flow_check_four_motion(self, avoidance, current, goal, held_motors, iterations):
        if not self._four_finger_collision.segment_clear(
                avoidance, current, goal, held_motors, iterations,
                interrupt=lambda: self._check_reset_interrupt(True)):
            raise ResetCandidatesExhausted("中指复位的实测路径未通过手指间距检查")

    def _thumb_return_planner(self, cube, raw, limits):
        return ThumbReturnPlanner(self.grasp_commander.leap_kin.model, self.leap_hw, limits,
                                  raw, cube, lambda: self._check_reset_interrupt(True))

    def _plan_thumb_return(self, planner, start, home, passive_reset_hand):
        collision = self._four_finger_collision.clear
        return planner.plan_return(start, home, direct_clear=collision if passive_reset_hand else None,
                                   detour_clear=collision)

    def _hold_middle_return(self):
        """Replace a stale return goal with the latest measured motor ticks."""
        self._check_reset_interrupt(True)
        self.reset_feedback.begin_motion()
        _, _, actual_deg = self.reset_feedback.snapshot()
        actual = np.asarray(actual_deg, dtype=float)
        if actual.shape != (16,) or not np.isfinite(actual).all():
            raise ResetTrackingError("拇指返回暂停时电机反馈无效")
        if self._middle_thumb_command_pub.get_num_connections() < 1:
            raise ResetTrackingError("拇指返回暂停时无法连接守护驱动")
        ticks = np.rint((np.deg2rad(actual) + math.pi) / RAD_PER_TICK)
        hold = (ticks + .25) * RAD_PER_TICK
        self.reset_feedback.check_motion(np.rad2deg(hold - math.pi))
        self._check_reset_interrupt(True)
        self._fast_reset_target_raw = None
        self._middle_thumb_command_pub.publish(JointState(position=hold.tolist()))

    def _execute_middle_return(self, home_sim, home_raw, limits, passive_reset_hand):
        """Replan from live feedback whenever the cube invalidates a return."""
        for attempt in range(4):
            cube = self._observe_cube("middle_return_plan")
            measured_raw, measured_sim = self._middle_thumb_joint_feedback()
            hold_raw = measured_raw.copy()
            hold_raw[HELD_MOTORS] = home_raw[HELD_MOTORS]
            planner = self._thumb_return_planner(cube, hold_raw, limits)
            stages = self._plan_thumb_return(planner, measured_sim, home_sim, passive_reset_hand)
            if stages is None:
                self._hold_middle_return()
                raise ResetCandidatesExhausted("拇指返回没有通过 −6 mm 方块避碰检查的路径")
            self._log_action("拇指返回: 使用%s路径，方块间隙阈值 −6 mm",
                             "绕行" if any(stage["detour"] for stage in stages) else "直接")

            def refresh_cube():
                try:
                    observed = self.vision.latest_cube()
                except VisionUnavailable:
                    observed = None
                if observed is None:
                    raise ThumbReturnReplan("返回时方块位姿不可用")
                try:
                    planner.update_cube(observed)
                except ValueError as exc:
                    raise ThumbReturnReplan("返回时方块位姿无效") from exc

            try:
                for stage in stages:
                    held_sim, held_motors = stage["held_sim"], stage["held_motors"]
                    stage_raw = home_raw if stage["returning"] else stage["hold_raw"]
                    planner.start_raw = np.asarray(stage_raw, dtype=float).copy()
                    planner.use_active_pairs(stage["detour"])
                    extra = self._four_finger_collision.clear if passive_reset_hand or stage["detour"] else None

                    def validate(current, iterations):
                        refresh_cube()
                        goal = np.asarray(stage["q"], dtype=float).copy()
                        goal[np.asarray(held_sim, dtype=int)] = current[np.asarray(held_sim, dtype=int)]
                        if not planner.segment_clear(current, goal, held_motors, iterations, extra):
                            raise ThumbReturnReplan("返回路径或手指间距发生变化")

                    def check_command(command):
                        refresh_cube()
                        _, current = self._middle_thumb_joint_feedback()
                        ticks = np.trunc(np.asarray(command, dtype=float) / RAD_PER_TICK)
                        target = (ticks * RAD_PER_TICK - 3.14159)[self.real_to_sim_indices]
                        # The held fingers may still lag their previous goal;
                        # check their measured-to-commanded movement too.
                        if not planner.segment_clear(current, target, (), 1, extra):
                            raise ThumbReturnReplan("实测位置到下一返回目标未通过避碰检查")

                    self._middle_thumb_move(stage["q"], stage_raw, returning=stage["returning"],
                                            held_sim=held_sim, held_motors=held_motors,
                                            validate_start=validate, command_guard=check_command)
                self._record("middle_return", decision="completed", detail="thumb_cube_margin_mm=-6")
                return
            except ThumbReturnReplan as exc:
                self._hold_middle_return()
                self._record("middle_return", decision="replan", detail=str(exc))
                self._log_action("拇指返回条件变化，使用最新反馈重新规划：%s", exc)
        raise ResetCandidatesExhausted("拇指返回多次重新规划后仍无法确认安全路径")

    def _full_flow_validate_middle_after(self, cached, cube, raw, sim, limits):
        self._full_flow_validate_cube_unchanged(cached["cube"], cube)
        plan = cached["plan"]
        avoidance = self._cube_avoidance_planner(cube, raw, limits)
        held = HELD_MOTORS
        self._validate_cached_approach(avoidance, sim, plan["approach_path"], held)

        model_cube = np.asarray(cube, dtype=float).copy()
        model_cube[2] = self.reset_cube_z
        self.grasp_commander.set_fake_cube_transform_from_pos_quat(model_cube[:3], model_cube[3:])
        transform = self.grasp_commander._cube_transform.copy()
        if plan.get("horizontal"):
            transform[:3, :3] = horizontal_rotation(transform[:3, :3])
        start = transform[:3, 3].copy()
        end = np.array([*cached["goal_xy"], start[2]])
        normal = np.asarray(plan["normal"], dtype=float)
        if plan.get("explicit_yaw_target"):
            movement = continuous.edge_pose_deltas(cached["cube"], cube)[3]
            yaw_delta = math.radians(plan["yaw_adjust_deg"] - movement)
        elif plan.get("horizontal"):
            yaw = math.atan2(transform[1, 0], transform[0, 0])
            yaw_delta = -((yaw + math.pi / 4.) % (math.pi / 2.) - math.pi / 4.)
        else:
            yaw_delta = -math.radians(cube_edge_yaw_deg(model_cube[3:]))
        clockwise_over_five = plan["clockwise_over_five"]
        progress_values = (0., 0., .25, .5, .75, 1., 1.)
        if len(plan["q"]) != len(progress_values):
            raise CenteredPlanUnreachable("缓存的中指复位路径点数无效")
        worst = 0.
        for index, (q, progress) in enumerate(zip(plan["q"], progress_values)):
            self._check_reset_interrupt(True)
            checked = avoidance.quantize(q, held)
            if checked is None:
                raise CubeAvoidanceUnavailable("缓存中指复位目标超出关节范围")
            position = start * (1. - progress) + end * progress
            angle = yaw_delta * progress
            c, s = math.cos(angle), math.sin(angle)
            rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]]) @ transform[:3, :3]
            grasping = 0 < index < len(progress_values) - 1
            radius = CENTER_TIP_OFFSET + (.004 if index in (0, 6) else 0.)
            for name, sign, margin in (("thumb", 1., 0.), ("finger1", -1., MIDDLE_CONTACT_MARGIN_M)):
                if name == "thumb" and index == 0:
                    face_center = position + rotation @ (normal * .025 + [0., 0., CENTER_HEIGHT])
                    if clockwise_over_five and plan["thumb_side_world"] == "-X":
                        target = face_center + np.array([-.027, 0., 0.])
                    else:
                        target = face_center + rotation @ (normal * (self.thumb_precontact_gap_mm / 1000.))
                else:
                    contact_radius = radius - margin if grasping else radius
                    target = position + rotation @ (
                        sign * normal * (.025 + contact_radius) + np.array([0., 0., CENTER_HEIGHT]))
                indices = self.grasp_commander.leap_kin.part_joints_id[name]
                actual = self.grasp_commander.leap_kin.getTcpGlobalPose(name, checked[indices])[0]
                error = float(np.linalg.norm(actual - target)) * 1000.
                if not math.isfinite(error):
                    raise CenteredPlanUnreachable("中指复位的指尖复核结果无效")
                worst = max(worst, error)
        self._check_reused_error(cached, worst)
        if plan.get("passive_reset_hand"):
            observed_plan = dict(plan)
            for key in ("q", "approach_path"):
                observed_plan[key] = [np.asarray(q, dtype=float).copy() for q in plan[key]]
                for point in observed_plan[key]:
                    point[HELD_SIM] = sim[HELD_SIM]
            if not self._four_finger_collision.trajectory_clear(
                    avoidance, sim, observed_plan, interrupt=lambda: self._check_reset_interrupt(True)):
                raise CubeAvoidanceUnavailable("reset_hand 准备后的三对手指间距不足 0.5 mm")
        plan["max_ik_error_mm"] = worst
        return_cube = predicted_return_cube(cube, cached["goal_xy"], self.reset_cube_z, plan)
        release = np.asarray(plan["q"][-1], dtype=float).copy()
        release[HELD_SIM] = sim[HELD_SIM]
        planner = self._thumb_return_planner(return_cube, raw, limits)
        if self._plan_thumb_return(planner, release, sim, plan.get("passive_reset_hand", False)) is None:
            raise CubeAvoidanceUnavailable("准备后的预测拇指返回路径未通过 −6 mm 方块避碰检查")

    def _full_flow_validate_ring_after(self, cached, cube, raw, sim, limits):
        self._full_flow_validate_cube_unchanged(cached["cube"], cube)
        plan = cached["plan"]
        start = np.array([cube[0], cube[1], PLAN_HEIGHT_M])
        end = np.array([*cached["goal_xy"], PLAN_HEIGHT_M])
        yaw = math.radians(cube_yaw_offset_deg(cube[3:]))
        if plan.get("explicit_yaw_target"):
            reference = math.radians(plan["yaw_start_deg"])
            yaw += round((reference - yaw) / (math.pi / 2.)) * (math.pi / 2.)
            yaw_delta = math.radians(plan["yaw_target_deg"]) - yaw
        else:
            yaw_delta = -yaw
        normal = np.asarray(plan["normal"], dtype=float)
        open_gap = CONTACT_OFFSET_M + .004
        stages = ((0., (THUMB_PRECONTACT_GAP_M, open_gap)), (0., (CONTACT_OFFSET_M, CONTACT_OFFSET_M)),
                  (.25, (CONTACT_OFFSET_M, CONTACT_OFFSET_M)), (.5, (CONTACT_OFFSET_M, CONTACT_OFFSET_M)),
                  (.75, (CONTACT_OFFSET_M, CONTACT_OFFSET_M)), (1., (CONTACT_OFFSET_M, CONTACT_OFFSET_M)),
                  (1., (open_gap, open_gap)))
        if len(plan["q"]) != len(stages):
            raise CenteredPlanUnreachable("缓存的无名指复位路径点数无效")
        worst = 0.
        kin = self.grasp_commander.leap_kin
        lower, upper = np.asarray([limits[i] for i in range(16)], dtype=float).T
        for q, (progress, gaps) in zip(plan["q"], stages):
            self._check_reset_interrupt(True)
            target_raw = middle_thumb_raw_target(q, self.leap_hw, raw, RING_HELD_MOTORS)
            ticks = np.trunc(target_raw / RAD_PER_TICK)
            degrees = (ticks - 2048.) * 360. / 4096.
            if (not np.isfinite(ticks).all() or np.any(ticks < 0) or np.any(ticks > 4095) or
                    np.any(degrees < lower) or np.any(degrees > upper)):
                raise CubeAvoidanceUnavailable("缓存无名指复位目标超出关节范围")
            actual_q = (ticks * RAD_PER_TICK - 3.14159)[self.real_to_sim_indices]
            angle = yaw + progress * yaw_delta
            c, s = math.cos(angle), math.sin(angle)
            outward = np.array([c * normal[0] - s * normal[1], s * normal[0] + c * normal[1], 0.])
            center = (1. - progress) * start + progress * end + [0., 0., CENTER_HEIGHT]
            for (name, sign), gap in zip(FINGERS, gaps):
                target = center + sign * (.025 + gap) * outward
                indices = kin.part_joints_id[name]
                actual = kin.getTcpGlobalPose(name, actual_q[indices])[0]
                error = float(np.linalg.norm(actual - target)) * 1000.
                if not math.isfinite(error):
                    raise CenteredPlanUnreachable("无名指复位的指尖复核结果无效")
                worst = max(worst, error)
        self._check_reused_error(cached, worst)
        plan["max_ik_error_mm"] = worst

    def _probe_reset_candidates(self, cube):
        if self._middle_thumb_command_pub.get_num_connections() < 1:
            raise ResetTrackingError("电机命令话题未连接守护节点")
        observed, _ = self.read_supported_pose()
        self._full_flow_validate_cube_unchanged(cube, observed)
        if not self._reset_pose_allowed(observed):
            raise continuous.ResetStartChanged()
        raw, _ = self._middle_thumb_joint_feedback()
        goal_xy = np.asarray(self._centered_goal_xy(), dtype=float)
        if not np.allclose(goal_xy, self.trial_target_xy, atol=1e-9, rtol=0.):
            raise ResetTrackingError("中指和无名指复位的目标不一致")
        hand = self.leap_hw
        snapshot = {
            "cube": np.asarray(observed, dtype=float).copy(), "raw": raw.copy(),
            "goal_xy": goal_xy.copy(), "limits": load_limits(rospy.get_param("/leaphand_node/joint_limits_file")),
            "init_pose": np.asarray(self.init_pose, dtype=float).copy(),
            "lower": np.asarray(hand.leap_dof_lower, dtype=float).copy(),
            "upper": np.asarray(hand.leap_dof_upper, dtype=float).copy(),
            "real_to_sim_indices": list(hand.real_to_sim_indices),
            "sim_to_real_indices": list(hand.sim_to_real_indices),
            "retaining_middle_avoidance": self._centered_return_raw is not None,
            "retaining_home_pose": getattr(self, "_full_flow_prepared_kind", None) == "four",
            "ring_avoidance_ticks": self.full_flow_ring_avoidance_ticks,
            "cube_margin": self.full_flow_cube_margin, "reset_cube_z": self.reset_cube_z,
            "thumb_precontact_gap": self.thumb_precontact_gap_mm / 1000.,
            "middle_enabled": "middle" not in self._full_flow_excluded_methods,
            "four_enabled": "four" not in self._full_flow_excluded_methods,
            # Both reset planners target the nearest upright orientation.
            "yaw_adjust_rad": None,
        }
        kinds = tuple(kind for kind in ("middle", "ring")
                      if (kind == "middle" and
                          ("middle" not in self._full_flow_excluded_methods or
                           "four" not in self._full_flow_excluded_methods)) or
                      (kind == "ring" and "ring" not in self._full_flow_excluded_methods))
        self._log_action("并行规划中指和无名指复位，等待两种可用结果")
        try:
            results = self._parallel_reset_planners.solve(snapshot, kinds,
                                                          lambda: self._check_reset_interrupt(True))
        except (EOFError, OSError) as exc:
            raise ResetCandidatesExhausted("并行复位规划进程异常：{}".format(exc)) from exc
        candidates = []
        for kind in kinds:
            status, plan = results[kind]
            if status == "error":
                rospy.logerr("%s 复位规划进程异常：%s", kind, plan)
                raise ResetCandidatesExhausted("{} 复位规划进程异常".format(kind))
            if status == "unreachable" or plan is None:
                detail = str(plan) if plan is not None else "未找到合格的夹持路径"
                self._record("reset_candidate", decision=kind + "_rejected", detail=detail)
                self._log_action("%s复位没有可用路径：%s", "中指" if kind == "middle" else "无名指", detail)
                continue
            if status != "ok":
                raise ResetCandidatesExhausted("{} 复位规划返回未知状态".format(kind))
            variants = plan.items() if kind == "middle" else ((kind, plan),)
            for candidate_kind, candidate_plan in variants:
                if candidate_plan is None or candidate_kind in self._full_flow_excluded_methods:
                    continue
                error = float(candidate_plan["max_ik_error_mm"])
                if not math.isfinite(error) or error < 0.:
                    raise ResetCandidatesExhausted("复位候选路径的误差无效")
                candidate = {"kind": candidate_kind, "plan": candidate_plan,
                             "cube": snapshot["cube"].copy(), "raw": raw.copy(),
                             "goal_xy": goal_xy.copy()}
                if candidate_kind == "four" and snapshot["retaining_home_pose"]:
                    candidate["retain_prepared_fingers"] = True
                self._record("reset_candidate", measure_pose(observed), candidate_kind,
                             "max_ik_error_mm={:.3f}".format(error))
                label = {"middle": "中指（避让姿态）", "ring": "无名指",
                         "four": "中指（保持 reset_hand）"}[candidate_kind]
                self._log_action("%s复位候选：拇指 %s 侧，最大模型误差 %.3f mm", label,
                                 candidate_plan.get("thumb_side_world", "未知"), error)
                candidates.append(candidate)
        return candidates

    def _choose_reset_candidate(self, candidates):
        middle = [item for item in candidates if item["kind"] in ("middle", "four")]
        prepared_kind = getattr(self, "_full_flow_prepared_kind", None)
        preferred = next((item for item in middle if item["kind"] == prepared_kind), None)
        if preferred is None:
            preferred = next((item for item in middle if item["kind"] == "four"), None)
        if preferred is None:
            preferred = next((item for item in middle if item["kind"] == "middle"), None)
        ring = next((item for item in candidates if item["kind"] == "ring"), None)
        if preferred is None:
            return ring
        if ring is not None:
            difference = preferred["plan"]["max_ik_error_mm"] - ring["plan"]["max_ik_error_mm"]
            if difference > MIDDLE_PREFERENCE_MARGIN_MM + 1e-9:
                return ring
            if difference > 0.:
                self._log_action("中指和无名指误差相差 %.3f mm，优先选择中指方案", difference)
        return preferred

    def _execute_reset_candidate(self, candidate, allowed_error_mm):
        kind = candidate["kind"]
        if getattr(self, "_full_flow_prepared_kind", None) != kind:
            self._full_flow_prepared_kind = None
        candidate["allowed_error_mm"] = allowed_error_mm
        label = {"middle": "中指＋拇指（避让姿态）", "ring": "无名指＋拇指",
                 "four": "中指＋拇指（食指和无名指保持 reset_hand）"}[kind]
        self._log_action("选择%s复位：路径最大模型误差 %.3f mm，本次上限 %.1f mm", label,
                         candidate["plan"]["max_ik_error_mm"], allowed_error_mm)
        self._record("reset_selected", decision=kind,
                     detail="max_ik_error_mm={:.3f}, limit_mm={:.1f}".format(
                         candidate["plan"]["max_ik_error_mm"], allowed_error_mm))
        try:
            if kind in ("middle", "four"):
                self._full_flow_cached_middle = candidate
                self._confirm_reset_start = True
                self.reset_object_centered_test(keep_avoidance=True, recover_edge=False)
            else:
                self._full_flow_cached_ring = candidate
                self._ring_thumb_reset()
        finally:
            self._full_flow_cached_middle = None
            self._full_flow_cached_ring = None
            self._confirm_reset_start = False

    def _reject_reset_candidate(self, candidate, exc):
        kind = candidate["kind"]
        if (kind in ("middle", "four") and candidate.get("preparation_complete") and
                getattr(self, "_full_flow_prepared_kind", None) != kind):
            self._full_flow_prepared_kind = kind
            self._log_action("准备姿态已到位，保持食指和无名指并用最新方块位姿重新规划")
        else:
            self._full_flow_excluded_methods.add(kind)
        self._record("reset_execution", decision=kind + "_rejected", detail=str(exc))
        self._log_action("%s复位准备后的复核未通过，重新判断：%s", kind, exc)

    def _one_rotation_reset(self):
        """Check both reset candidates before edge or relaxed-error fallback."""
        self._check_reset_interrupt(True)
        self._check_command_conflicts()
        cube = self._observe_cube("reset_check")
        best = None
        try:
            self._reset_bypass_cube = cube
            self._reset_bypass_reason = "full_flow_comparison"
            candidates = self._probe_reset_candidates(cube)
            current = self._observe_cube("reset_candidates_checked")
            self._full_flow_validate_cube_unchanged(cube, current)
            for candidate in candidates:
                self._full_flow_validate_cube_unchanged(candidate["cube"], current)
            strict = [item for item in candidates if item["plan"]["max_ik_error_mm"] <= 2.]
            if strict:
                best = self._choose_reset_candidate(strict)
                try:
                    self._execute_reset_candidate(best, 2.)
                    self._full_flow_precontact_replan = False
                    self._full_flow_prepared_kind = None
                    return True
                except ResetCandidatesExhausted:
                    raise
                except CenteredPlanUnreachable as exc:
                    self._reject_reset_candidate(best, exc)
                    return False
            pose = measure_pose(current)
            no_contact = continuous.inside_no_contact_region(pose, self.no_contact_slices)
            edge_still = (self._ineffective_edge_cube is not None and
                          continuous.edge_pose_unchanged(self._ineffective_edge_cube, current))
            if not no_contact and not edge_still:
                self._record("edge_recovery", pose, "attempt")
                self._log_action("两种 2 mm 复位都无解，尝试一次边缘恢复")
                self._full_flow_prepared_kind = None
                self._edge_recovery()
                after = self._observe_cube("edge_recovery_after")
                moved = not continuous.edge_pose_unchanged(current, after)
                self._record("edge_recovery", measure_pose(after), "moved" if moved else "unchanged")
                # One edge action is enough for this observed pose.  Replan
                # from the new hand/cube state, then use the best remaining
                # candidate rather than repeating edge recovery indefinitely.
                self._ineffective_edge_cube = after
                self._full_flow_excluded_methods.clear()
                # Even when the cube did not move, the hand completed an edge
                # action; candidates must be made for its new measured state.
                return False

            reason = "no_contact_model" if no_contact else "already_attempted_for_pose"
            self._record("edge_recovery", pose, "skipped", reason)
            acceptable = [item for item in candidates if item["plan"]["max_ik_error_mm"] < 4.]
            if not acceptable:
                raise ResetCandidatesExhausted("两种复位没有通过检查的 4 mm 内路径")
            best = self._choose_reset_candidate(acceptable)
            try:
                self._execute_reset_candidate(best, 4.)
                self._full_flow_precontact_replan = False
                self._full_flow_prepared_kind = None
                return True
            except ResetCandidatesExhausted:
                raise
            except CenteredPlanUnreachable as exc:
                self._reject_reset_candidate(best, exc)
                return False
        except continuous.ResetStartChanged:
            if best is not None and best.get("preparation_complete") and best["kind"] in ("middle", "four"):
                self._full_flow_prepared_kind = best["kind"]
            self._full_flow_excluded_methods.clear()
            self._log_action("复位规划期间方块或手部变化，重新判断")
            return False
        finally:
            self._reset_bypass_cube = None
            self._reset_bypass_reason = None
            self._confirm_reset_start = False

    def _run_sequence(self):
        while not rospy.is_shutdown():
            if not self._one_rotation_reset():
                continue
            self._check_command_conflicts()
            try:
                # The post-reset observation checks the actual target quadrant
                # and the XYθ region once, immediately before the fixed flip.
                self._flip()
            except RecheckFlip:
                continue
            self._record("flip", decision="trajectory_completed")
            return
        raise ResetTrackingError("ROS 已关闭，复位翻转未完成")

    def _run_rotation_reset(self):
        self._log_action("旋转复位目标: world X=%.2f mm，Y=%.2f mm，θ=0°", *self.rotation_target[:2])
        while not rospy.is_shutdown():
            pose = self._observe("rotation_reset_check")
            force_replan = getattr(self, "_full_flow_precontact_replan", False)
            if inside_rotation_region(pose, self.rotation_faces) and not force_replan:
                self._record("rotation_reset_check", pose, "inside")
                return
            self._record("rotation_reset_check", pose, "replan" if force_replan else "outside")
            if not self._one_rotation_reset():
                continue
        raise ResetTrackingError("ROS 已关闭，旋转复位未完成")


class FullFlowCoordinator:
    def __init__(self, player, vision, client, view, yaw_tolerance, tilt_limit):
        self.player, self.vision, self.client, self.view = player, vision, client, view
        self.yaw_tolerance, self.tilt_limit = yaw_tolerance, tilt_limit
        self.active = False

    def _send(self, name):
        if rospy.is_shutdown() or self.view.poll() is not None:
            raise RuntimeError("ROS 或 RViz 已退出，未发送动作")
        self.player._check_command_conflicts()
        self.active = True
        try:
            self.client.send_goal(RunPolicyGoal(policy_name=name))
        except Exception:
            self.active = False
            raise

    def _wait_result(self):
        while not self.client.wait_for_result(rospy.Duration(.2)):
            if rospy.is_shutdown() or self.view.poll() is not None:
                raise RuntimeError("ROS 或 RViz 已退出")
        self.active = False
        return self.client.get_state(), self.client.get_goal_status_text()

    def _run_action(self, name):
        self._send(name)
        return self._wait_result()

    def _cancel_automatic_rotation(self, *, hold_position=False):
        flag = self.player.rotation_y_guard_holding if hold_position else self.player.normal_rotation_stop
        flag.set()
        try:
            self.client.cancel_goal()
            deadline = time.monotonic() + 30.
            while not self.client.wait_for_result(rospy.Duration(.2)):
                if rospy.is_shutdown() or self.view.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError("旋转停止后未能确认动作结束")
            self.active = False
            state, detail = self.client.get_state(), self.client.get_goal_status_text()
            if state != GoalStatus.PREEMPTED:
                raise RuntimeError("停止旋转失败：{}".format(detail))
            self.player.rotation_grasp_pause.clear()
        finally:
            flag.clear()

    def _stop_for_rotation_y(self, cube, *, already_stopped=False):
        exceeds = cube is not None and cube[1] > ROTATION_Y_LIMIT_M
        triggered = self.player.rotation_y_guard_triggered.is_set()
        if not exceeds and not triggered:
            return False
        observed = self.player.rotation_y_guard_pose if triggered else cube
        self.player.rotation_vision_ready.clear()
        pose = measure_pose(observed) if observed is not None else None
        detail = "world_y_mm={:.2f}, limit_mm={:.1f}".format(
            observed[1] * 1000., ROTATION_Y_LIMIT_M * 1000.) if observed is not None else "latched"
        self.player._record("rotation_y_guard", pose, "stop", detail)
        self.player._log_action("旋转 Y 保护：方块 Y 超过 %.1f mm，停止旋转并保持手势", ROTATION_Y_LIMIT_M * 1000.)
        if not already_stopped:
            self._cancel_automatic_rotation(hold_position=True)
        return True

    def abort_active(self):
        if not self.active:
            return
        self.player.normal_rotation_stop.clear()
        try:
            self.client.cancel_goal()
            completed = self.client.wait_for_result(rospy.Duration(5.))
        except (Exception, KeyboardInterrupt):
            completed = False
        if completed:
            print("动作取消结果：{}".format(self.client.get_goal_status_text()), flush=True)
        else:
            _, detail = self.player._request_guard_release()
            print("动作取消未确认；{}".format(detail), file=sys.stderr, flush=True)
        self.active = False

    def _rotate(self, current, desired, tolerance):
        self.vision.clear_control_fail()
        self.player.rotation_deployed.clear()
        self.player.rotation_vision_ready.clear()
        self.player.rotation_grasp_pause.clear()
        self.player.rotation_y_guard_holding.clear()
        self.player._clear_rotation_y_guard()
        rospy.loginfo("顺时针旋转：当前面 %s，目标角 %.1f°，容差 %.1f°",
                      current, math.degrees(desired), math.degrees(tolerance))
        self._send(ROTATE)
        waiting = False
        unstable_since = None
        running_since = None
        running_time = 0.

        def check_face_wait():
            if rospy.is_shutdown() or self.view.poll() is not None:
                raise RuntimeError("ROS 或 RViz 已退出")
            try:
                current_cube = self.vision.latest_cube()
            except VisionUnavailable:
                current_cube = None
            if self._stop_for_rotation_y(current_cube):
                raise RotationFaceWaitInterrupted()
            if current_cube is None:
                raise RotationFaceWaitInterrupted()

        while True:
            if self._stop_for_rotation_y(None):
                return False
            if self.client.wait_for_result(rospy.Duration(.05)):
                self.active = False
                state, detail = self.client.get_state(), self.client.get_goal_status_text()
                if state == GoalStatus.PREEMPTED and self._stop_for_rotation_y(None, already_stopped=True):
                    return False
                if state == GoalStatus.ABORTED and detail.startswith(REGION_CHANGED):
                    return False
                raise RuntimeError("顺时针旋转未完成：{}".format(detail))
            if rospy.is_shutdown() or self.view.poll() is not None:
                raise RuntimeError("ROS 或 RViz 已退出")
            now = time.monotonic()
            if running_since is not None:
                running_time += min(now - running_since, ROTATION_VISION_MAX_AGE_S)
                running_since = None
            deployed = self.player.rotation_deployed.is_set()
            if running_time > ROTATION_TIMEOUT_S:
                raise RuntimeError("顺时针旋转超过 {:.0f} 秒，停止自动流程".format(ROTATION_TIMEOUT_S))
            try:
                cube = self.vision.latest_cube()
            except VisionUnavailable:
                cube = None
            if self._stop_for_rotation_y(cube):
                return False
            face = None
            if cube is not None:
                try:
                    if unstable_since is None:
                        face = self.vision.face(current)
                    else:
                        remaining = ROTATION_FACE_WAIT_S - (time.monotonic() - unstable_since)
                        if remaining > 0.:
                            face = self.vision.face(current, timeout=min(FACE_SERVICE_TIMEOUT_S, remaining),
                                                    interrupt=check_face_wait)
                except VisionUnavailable:
                    pass
                except RotationFaceWaitInterrupted:
                    if not self.active:
                        return False
                    unstable_since = None
                    continue
                # Do not authorize a command if the cube went stale while
                # waiting for the face service.
                try:
                    cube = self.vision.latest_cube()
                except VisionUnavailable:
                    cube = None
            if self._stop_for_rotation_y(cube):
                return False
            if cube is None or face is None or face[1] < math.cos(self.tilt_limit):
                self.player.rotation_vision_ready.clear()
                self.player.rotation_grasp_pause.set()
                if not waiting:
                    self.player._record("rotation_vision", decision="waiting")
                    rospy.logwarn("旋转暂停：等待有效方块位姿和朝向，保持当前电机目标")
                    waiting = True
                if cube is None:
                    unstable_since = None
                    continue
                if unstable_since is None:
                    unstable_since = time.monotonic()
                remaining = ROTATION_FACE_WAIT_S - (time.monotonic() - unstable_since)
                observed = None
                if remaining > 0.:
                    try:
                        observed = self.vision.initial_face(timeout=remaining, interrupt=check_face_wait)
                    except RotationFaceWaitTimeout:
                        pass
                    except RotationFaceWaitInterrupted:
                        if not self.active:
                            return False
                        unstable_since = None
                        continue
                if observed is not None and observed != current:
                    self.player._record("rotation_face_changed", measure_pose(cube), observed,
                                        "previous_face={}".format(current))
                    rospy.loginfo("旋转时朝上面由 %s 变为 %s，结束旋转并重新识别", current, observed)
                    self._cancel_automatic_rotation()
                    raise UpwardFaceChanged(self.vision.initial_face())
                if time.monotonic() - unstable_since >= ROTATION_FACE_WAIT_S:
                    try:
                        latest = self.vision.latest_cube()
                    except VisionUnavailable:
                        latest = None
                    if self._stop_for_rotation_y(latest):
                        return False
                    if latest is None:
                        unstable_since = None
                        continue
                    self.player._record("rotation_vision", measure_pose(latest), "unstable_face_reset")
                    rospy.logwarn("旋转暂停超过 %.1f 秒仍无稳定朝上面，停止旋转并回到 reset_hand",
                                  ROTATION_FACE_WAIT_S)
                    self._cancel_automatic_rotation()
                    return False
                continue
            if waiting:
                self.vision.clear_control_fail()
                self.player._record("rotation_vision", measure_pose(cube), "restored")
                rospy.loginfo("旋转视觉已恢复，重新检查当前角度")
                waiting = False
            unstable_since = None
            self.player.rotation_grasp_pause.clear()
            yaw, _ = face
            if deployed and angle_distance(yaw, desired) < tolerance:
                self.player.rotation_vision_ready.clear()
                self.player._record("rotation_target", measure_pose(cube), "reached",
                                    "face={}, yaw_deg={:.2f}, target_deg={:.2f}".format(
                                        current, math.degrees(yaw), math.degrees(desired)))
                self._cancel_automatic_rotation()
                # Returning the hand can itself move the cube.  Recheck the
                # upward face before handing control to the flip reset.
                self.vision.wait_face(current, detect_change=True)
                return True
            if deployed and self.vision.control_failed():
                raise RuntimeError("策略报告指尖位置异常，停止自动流程")
            self.player.rotation_vision_stamp = time.monotonic()
            self.player.rotation_vision_ready.set()
            if deployed:
                running_since = self.player.rotation_vision_stamp

    def execute_target(self, current, target):
        desired = DESIRED_YAW_DICT[current][target]
        if desired is None:
            raise RuntimeError("无法从 {} 面转到 {} 面".format(current, target))
        self.player.expected_face, self.player.expected_yaw = current, desired
        self.player.yaw_tolerance = self.yaw_tolerance
        self.player._record("target_face", decision="begin", detail="{}->{}, yaw_deg={:.1f}".format(
            current, target, math.degrees(desired)))
        state, detail = self._run_action("RESET_HAND")
        if state != GoalStatus.SUCCEEDED:
            raise RuntimeError("手部准备未完成：{}".format(detail))
        while not rospy.is_shutdown():
            cube = self.vision.wait_cube()
            try:
                yaw, vertical = self.vision.wait_face(current, detect_change=True)
            except UpwardFaceChanged as exc:
                self.player._record("face_changed", decision=exc.face,
                                    detail="previous_face={}".format(current))
                return exc.face
            if vertical <= UPWARD_FACE_MIN_Z:
                rospy.logwarn_throttle(5., "等待当前面 %s 重新朝上", current)
                time.sleep(.2)
                continue
            tolerance = self.yaw_tolerance
            if angle_distance(yaw, desired) >= tolerance:
                pose = measure_pose(cube)
                if not inside_rotation_region(pose, self.player.rotation_faces):
                    rospy.loginfo("旋转起点不在圆柱范围，先复位到中心")
                    state, detail = self._run_action(ROTATION_RESET)
                    if state == GoalStatus.ABORTED and detail.startswith(WAIT_FOR_ADJUSTMENT):
                        raise ManualResetNeeded(detail)
                    if state != GoalStatus.SUCCEEDED:
                        raise RuntimeError("旋转复位未完成：{}".format(detail))
                    continue  # Re-read both pose and face after reset.
                try:
                    if not self._rotate(current, desired, tolerance):
                        continue  # Pose changed before the grasp; re-evaluate it.
                except UpwardFaceChanged as exc:
                    self.player._record("face_changed", decision=exc.face,
                                        detail="previous_face={}".format(current))
                    return exc.face
            state, detail = self._run_action(FLIP)
            if state == GoalStatus.ABORTED and detail.startswith(WAIT_FOR_ADJUSTMENT):
                raise ManualResetNeeded(detail)
            if state == GoalStatus.ABORTED and detail.startswith(RECHECK_FLIP):
                rospy.loginfo("%s", detail)
                continue
            if state == GoalStatus.ABORTED and detail.startswith(NEED_ROTATION):
                rospy.loginfo("%s", detail)
                continue
            if state != GoalStatus.SUCCEEDED:
                raise RuntimeError("连续复位或固定翻转未完成：{}".format(detail))
            observed = self.vision.face_after_flip(current, target)
            self.player._record("face_after_flip", decision=observed, detail="{}->{}".format(current, target))
            if observed == target:
                return target
            rospy.loginfo("翻转后原面仍朝上，按原全流程重新准备")
        raise RuntimeError("ROS 已关闭")

    def run(self):
        current = self.vision.initial_face()
        rospy.loginfo("初始朝上面：%s", current)
        index = CYCLE.index(current)
        for _ in range(1, len(CYCLE) * 10):
            target = CYCLE[(index + 1) % len(CYCLE)]
            rospy.loginfo("目标面：%s → %s", current, target)
            observed = self.execute_target(current, target)
            if observed == target:
                index = (index + 1) % len(CYCLE)
            elif observed != current:
                index = next((index + offset) % len(CYCLE) for offset in range(1, len(CYCLE) + 1)
                             if CYCLE[(index + offset) % len(CYCLE)] == observed)
                rospy.loginfo("方块意外翻面，按实际朝上面 %s 继续原面序", observed)
            current = observed
        rospy.loginfo("原全流程面序列已完成")


def run_with_manual_retry(coordinator, player):
    while not rospy.is_shutdown():
        try:
            coordinator.run()
            return
        except ManualResetNeeded as exc:
            player._record("manual_wait", decision="holding", detail=str(exc))
            print("\n{}。保持当前电机目标，请调整方块。".format(exc), flush=True)
            while not rospy.is_shutdown():
                answer = input("调整后按回车重新识别并开始，输入 q 退出：").strip().lower()
                if answer in ("", "q"):
                    break
            if rospy.is_shutdown() or answer == "q":
                return
            player._full_flow_excluded_methods.clear()
            player._ineffective_edge_cube = None
            player._record("manual_wait", decision="restart")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(rospy.myargv()[1:])
    rotation_target, rotation_faces = load_rotation_region(ROTATION_REGION)
    reset_faces = continuous.load_reset_region(continuous.RESET_REGION, continuous.FLIP_REGION)
    no_contact = continuous.load_no_contact_region(continuous.NO_CONTACT_REGION)
    flip_target, flip_faces = continuous.load_tolerance(continuous.FLIP_REGION)
    check_trial_conflicts()
    conflicts = set(rosnode.get_node_names()).intersection({
        "/continuous_reset_flip_trial_agent", "/clockwise_z_offset_trial_agent", "/full_reorientation_flow_agent"})
    if conflicts:
        raise RuntimeError("请先退出其他手部控制程序：{}".format(", ".join(sorted(conflicts))))
    directory_name = rospy.get_param("/leaphand_node/motor_session_dir", "")
    if not directory_name or not Path(directory_name).is_dir():
        raise RuntimeError("守护节点未启用电机日志记录，请检查 guarded_hand_trial.launch")
    directory = Path(directory_name)
    continuous.agent_hw.centered_plan = continuous.recent_centered_plan
    path = directory / "full_reorientation_flow_{:%Y%m%d_%H%M%S_%f}.csv".format(datetime.now())
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("timestamp", "stage", "x_mm", "y_mm", "theta_deg", "decision", "detail"))
        stream.flush()
        player = FullFlowPlayer(rotation_target, rotation_faces, flip_target, flip_faces,
                                reset_faces, no_contact, writer, stream, directory)
        vision = FaceAndCubeObserver()
        player.vision = vision
        client = actionlib.SimpleActionClient(ACTION, RunPolicyAction)
        if not client.wait_for_server(rospy.Duration(5.)):
            raise RuntimeError("全流程动作服务未就绪")
        # Use the same configured angular tolerances as Task B.
        config_path = Path(rospkg.RosPack().get_path("leap_task_B")) / "config/taskB_XL.yaml"
        with config_path.open(encoding="utf-8") as config_stream:
            config = yaml.safe_load(config_stream)
        yaw_tolerance = float(config["tolerance"]["yaw"])
        tilt_limit = float(config["anomaly_detection"]["rot_tilt_angle_thresh"])
        if not 0. < yaw_tolerance < math.pi or not 0. < tilt_limit < math.pi / 2.:
            raise ValueError("全流程角度容差无效")
        view = continuous.start_view(show_cube_xy=True, namespace="full_reorientation_flow_view",
                                     target_topic=TARGET_TOPIC)
        coordinator = FullFlowCoordinator(player, vision, client, view, yaw_tolerance, tilt_limit)
        previous_sigint = signal.signal(signal.SIGINT, signal.default_int_handler)
        try:
            print("\n全流程就绪，结果记录：{}".format(path), flush=True)
            print("旋转起点使用圆柱范围；复位目标 X={:.2f} mm，Y={:.2f} mm，θ=0°。".format(*rotation_target[:2]), flush=True)
            print("沿用原全流程目标面序列；视觉异常时保持电机目标并等待恢复。", flush=True)
            print("旋转有效运行超过 30 秒会停止；等待视觉期间不计入超时。", flush=True)
            answer = input("按回车开始全流程，输入 q 退出：").strip().lower()
            if answer == "":
                player.workflow_ready = True
                run_with_manual_retry(coordinator, player)
        except (KeyboardInterrupt, EOFError):
            print("正在停止全流程并请求取消当前动作。", flush=True)
            coordinator.abort_active()
        except Exception:
            coordinator.abort_active()
            raise
        finally:
            signal.signal(signal.SIGINT, previous_sigint)
            view.terminate()
            try:
                view.wait(timeout=5.)
            except subprocess.TimeoutExpired:
                view.kill()
                view.wait()
            rospy.signal_shutdown("full reorientation flow finished")
    return player


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, rospy.ROSException) as exc:
        print("无法运行全流程：{}".format(exc), file=sys.stderr, flush=True)
        sys.exit(1)
