"""
    This script contains the high level
    decision maker for taskB
"""

import os

from copy import deepcopy
import numpy as np
import yaml
import time

import rospy
import rospkg
import actionlib
from actionlib_msgs.msg import GoalStatus
from geometry_msgs.msg import TransformStamped
from std_msgs.msg import String, Bool
from std_srvs.srv import Trigger

from leap_task_B.taskB_utils import TaskBInfo, TaskBState, TaskBOfflineMode, DESIRED_YAW_DICT
from leap_task_B.taskB_utils import (
    compute_angle_distance,
    get_z_axis_from_pos_quat,
    compute_angle_between_two_axis
)
# from leap_task_B.taskB_recorder import TaskBTimer
from leap_hardware.srv import face_pose, face_poseRequest, object_state
from leap_task_B.msg import RunPolicyAction, RunPolicyGoal


STATE_DESCRIPTIONS = {
    TaskBState.BEFORE_WAIT: "手部复位准备",
    TaskBState.WAIT: "等待当前面识别并朝上",
    TaskBState.BEFORE_ROTATE: "检查旋转条件或调整方块位置",
    TaskBState.ROTATE_CW: "顺时针旋转，等待达到目标方向",
    TaskBState.ROTATE_CCW: "逆时针旋转，等待达到目标方向",
    TaskBState.BEFORE_FLIP: "检查翻转条件或调整方块位置",
    TaskBState.FLIP_OUT: "向外翻转，等待目标面朝上",
    TaskBState.FLIP_IN: "向内翻转，等待目标面朝上",
    TaskBState.DONE: "目标面已朝上",
    TaskBState.TIMEOUT: "任务超时",
    TaskBState.ERROR: "任务错误",
}

class TaskBHighLevel(object):
    def __init__(self, online=False) -> None:
        self.config = yaml.safe_load(open(os.path.join(rospkg.RosPack().get_path("leap_task_B"), "config/taskB_XL.yaml")))
        self._set_default(online)
        self._initialize_service_and_actions()
        self._initialize_anomaly_detection()

        # self.timer = TaskBTimer()

    def _set_default(self, online=False):
        self.info = TaskBInfo()
        # _config = yaml.safe_load(open(os.path.join(rospkg.RosPack().get_path("leap_task_B"), "config/taskB_XL.yaml")))
        self.info.load(self.config)

        self.fsm_hz = rospy.get_param("fsm_hz", 30)
        self.fsm_rate = rospy.Rate(self.fsm_hz)
        self.object_center_pos = self.info.object_center_pos
        self.info.current_face = "A"

        self.online_mode = online
        self.allow_reset = self.config["reset_options"]["allow_reset"]
        self.forced_reset = self.config["reset_options"]["forced_reset"]
        self._flip_forced_reset_done = False
        self._rotation_forced_reset_done = False
        self._reorient_for_flip = False
        self._flip_policy_running = False
        rospy.loginfo("正在初始化，等待相机和执行器")

    def _initialize_service_and_actions(self):
        self.action_name = rospy.get_param("action_name", "run_policy")
        rospy.wait_for_service("/object_state")
        rospy.wait_for_service("/face_pose")
        self.object_state_client = rospy.ServiceProxy("/object_state", object_state)
        self.face_pose_client = rospy.ServiceProxy("/face_pose", face_pose)
        self._action_client = actionlib.SimpleActionClient(self.action_name, RunPolicyAction)
        self._action_client.wait_for_server()
        rospy.loginfo("相机和执行器已连接")
        self._failure_detail_sub = rospy.Subscriber(
            "/hand_control_fail_detail", String, self._on_control_failure_detail, queue_size=1
        )
        self._action_detail_sub = rospy.Subscriber(
            "/hand_action_detail", String, self._on_action_detail, queue_size=10
        )

        if self.online_mode:
            self._rgmc_client = {}
            for _action in ["start", "record", "stop"]:
                service_name = f"/rgcm_eval/{_action}"
                rospy.wait_for_service(service_name)
                self._rgmc_client[_action] = rospy.ServiceProxy(service_name, Trigger)

    @staticmethod
    def _on_control_failure_detail(message):
        fingers = {
            "finger1_tip_center": "食指",
            "finger2_tip_center": "中指",
            "finger3_tip_center": "第4指",
            "thumb_tip_center": "拇指",
        }
        affected = [name for key, name in fingers.items() if key in message.data]
        suffix = "：" + "、".join(affected) if affected else ""
        rospy.logwarn_throttle(5.0, "执行器报告指尖位置异常%s，详情见执行器终端", suffix)

    def _on_action_detail(self, message):
        detail = message.data
        if (self.info.current_state in (TaskBState.FLIP_IN, TaskBState.FLIP_OUT)
                and not self._flip_policy_running):
            # Preparation can include a previous action's recovery and a
            # wait for grasp feedback. Measure the timeout from motion start.
            if detail.startswith(("手部复位:", "复位跟踪:", "关节过渡:",
                                  "抓取准备(FLIP_", "策略运行: FLIP_",
                                  "固定翻转:", "策略运行: FIXED_FLIP")):
                self.info.time_current_flip_start = rospy.get_time()
            if detail.startswith(("策略运行: FLIP_", "策略运行: FIXED_FLIP")):
                self._flip_policy_running = True
        if detail.startswith(("复位跟踪异常:", "复位扭矩释放:")):
            rospy.logerr("%s", detail)
        elif detail.startswith("复位跟踪:"):
            rospy.loginfo("%s", detail)
        elif detail.startswith(("跟踪提醒:", "跟踪记录失败:", "跟踪记录仍在写入")):
            rospy.logwarn("%s", detail)
        elif detail.startswith("方块复位(") and "，" in detail:
            # Show the operation, without step numbers or finger parameters.
            rospy.loginfo("方块复位：%s", detail.split("，", 1)[1].split("；", 1)[0])
        elif detail.startswith(("方块复位:", "边缘恢复:", "手部复位:", "固定翻转:")):
            rospy.loginfo("%s", detail)
        elif detail.startswith("抓取准备("):
            if "正在计算指尖姿态" in detail:
                rospy.loginfo("抓取准备：正在计算指尖姿态")
            elif "正在发送抓取姿态" in detail:
                rospy.loginfo("抓取准备：正在发送抓取姿态")
            elif "等待手指到位" in detail:
                rospy.loginfo_throttle(5.0, "抓取准备：等待手指到位")
            elif "手指已到位" in detail:
                rospy.loginfo("抓取准备：手指已到位")
        elif detail.startswith("策略运行:"):
            if "ROT_CW" in detail:
                rospy.loginfo("正在执行顺时针旋转策略")
            elif "ROT_CCW" in detail:
                rospy.loginfo("正在执行逆时针旋转策略")
            elif "FLIP_OUT" in detail:
                rospy.loginfo("正在执行向外翻转策略")
            elif "FLIP_IN" in detail:
                rospy.loginfo("正在执行向内翻转策略")
            elif "FIXED_FLIP" in detail:
                rospy.loginfo("正在执行固定翻转动作")

    def _initialize_anomaly_detection(self):
        """Initialize anomaly detection as a timer"""
        anomaly_config = self.config["anomaly_detection"]
        self._anomaly_detector = rospy.Timer(
            period=rospy.Duration(anomaly_config["period"]),
            callback=self._check_anomaly
        )
        self.anomaly_config = anomaly_config

    def _check_anomaly(self, event=None):
        """Check if anomaly occurs in the manipulation"""
        if not self.allow_reset:
            rospy.logwarn_throttle(15.0, "复位功能已关闭，异常检测未启用")
            return
        
        anomaly_detected = False

        # for waiting, check if timeout
        if self.info.current_state == TaskBState.WAIT:
            if rospy.get_time() - self.info.time_current_wait_start > self.anomaly_config["max_wait_time"]:
                rospy.logerr("异常：等待方块识别超时")
                anomaly_detected = True

        # for rotation, check if the object is tilt too much
        if self.info.current_state in [TaskBState.ROTATE_CW, TaskBState.ROTATE_CCW]:
            current_z_axis = self.info.object_local_pose.z_axis()
            try:
                control_fail = bool(rospy.wait_for_message("/hand_control_fail", Bool, timeout=0.2).data)
            except rospy.ROSException:
                control_fail = False
            # anomaly cond1: object's face is not roughly upwards
            if compute_angle_between_two_axis(current_z_axis, [0., 0., 1.]) > self.anomaly_config["rot_tilt_angle_thresh"]:
                rospy.logerr("异常：方块倾斜过大，无法继续旋转")
                anomaly_detected = True
            # anomaly cond2: rotation timeout
            # elif rospy.get_time() - self.info.time_current_rot_start > self.anomaly_config["max_rot_time"]:
            #     rospy.logerr("Anomaly: timeout for rotation!")
            #     anomaly_detected = True
            # anomaly cond3: hand control failure
            elif control_fail:
                rospy.logerr("异常：指尖计算位置异常，详情见执行器终端")
                anomaly_detected = True

        # TODO(yongpeng): debug this flipping anomaly detection
        # for flipping, check if the object is far from center
        if self.info.current_state in [TaskBState.FLIP_IN, TaskBState.FLIP_OUT]:
            current_z_axis = self.info.object_local_pose.z_axis()
            current_xy = self.info.object_local_pose.xy()
            current_yaw = self.info.object_local_pose.yaw()
            try:
                control_fail = bool(rospy.wait_for_message("/hand_control_fail", Bool, timeout=0.2).data)
            except rospy.ROSException:
                control_fail = False
            # anomaly cond1: object's center is too far from the palm center
            if current_xy[0] <= self.anomaly_config["flip_x_lower_bound"] and \
                current_xy[1] >= self.anomaly_config["flip_y_upper_bound"]:
                rospy.logerr("异常：方块移出翻转范围")
                anomaly_detected = True
            # # anomaly cond2: object's face (roughly) points upwards, but rotates around z too much
            # elif compute_angle_between_two_axis(current_z_axis, [0., 0., 1.]) < np.deg2rad(10*1.5) and \
            #     compute_angle_distance(current_yaw, self.info.desired_yaw) > np.deg2rad(15*1.5):
            #     anomaly_detected = True
            # anomaly cond3: flipping timeout
            elif rospy.get_time() - self.info.time_current_flip_start > self.anomaly_config["max_flip_time"]:
                rospy.logerr("异常：翻转超时")
                anomaly_detected = True
            # anomaly cond4: hand control failure
            elif control_fail:
                rospy.logerr("异常：指尖计算位置异常，详情见执行器终端")
                anomaly_detected = True

        # execute reset hand if anomaly detected
        if anomaly_detected:
            rospy.logerr("正在取消当前动作并请求手部复位")
            self._action_client.cancel_goal()
            self.call_reset_hand()
            if self.info.current_state == TaskBState.WAIT:
                self.info.current_state = TaskBState.BEFORE_ROTATE
            elif self.info.current_state in [TaskBState.ROTATE_CW, TaskBState.ROTATE_CCW]:
                self.info.current_state = TaskBState.BEFORE_ROTATE
            elif self.info.current_state in [TaskBState.FLIP_IN, TaskBState.FLIP_OUT]:
                self.info.current_state = TaskBState.BEFORE_FLIP


    def _check_timeout(self):
        self.info.time_spent = rospy.get_time() - self.info.time_current_start
        return self.info.time_spent >= self.info.time_budget
    
    def _check_current_visible(self):
        """Check if the current face is visible"""
        _request = face_poseRequest()
        _request.face = self.info.current_face
        face_pose = self.face_pose_client(_request)
        if face_pose.visible:
            _pose = np.array(face_pose.pose)
            self.info.object_local_pose.set_from_pos_quat(_pose[0:3], _pose[3:7])
            return True
        else:
            rospy.logwarn_throttle(10.0, "相机暂未识别到 %s 面", self.info.current_face)
            return False

    def _check_face_upwards(self, face="A"):
        """Ckeck if the target face is upwards"""
        _request = face_poseRequest()
        _request.face = face
        face_pose = self.face_pose_client(_request)
        if not face_pose.visible:
            return False
        _pose = face_pose.pose
        z_axis = get_z_axis_from_pos_quat(_pose[0:3], _pose[3:7])
        # check alignment
        # (cos>0.985, deg<10) | (cos>0.965, deg<15)
        # if np.dot(z_axis, np.array([0, 0, 1])) > 0.985:
        if np.dot(z_axis, np.array([0, 0, 1])) > 0.965:
            self.info._debug_face_pose = _pose
            return True
        else:
            return False

    def _wait_for_initial_face(self):
        """Identify a stable, visible upward face before starting the task."""
        rate = rospy.Rate(5)
        candidate = None
        consecutive = 0
        rospy.loginfo("正在识别方块朝上的起始面")
        while not rospy.is_shutdown():
            try:
                upward = [face for face in "ABCDEF" if self._check_face_upwards(face)]
            except (rospy.ServiceException, ValueError, TypeError) as exc:
                rospy.logwarn_throttle(5.0, "起始面识别暂不可用：%s", exc)
                upward = []
            face = upward[0] if len(upward) == 1 else None
            if face is not None and face == candidate:
                consecutive += 1
            else:
                candidate, consecutive = face, 1 if face else 0
            if consecutive >= 3:
                rospy.loginfo("已识别起始面：%s", candidate)
                return candidate
            rospy.loginfo_throttle(5.0, "等待相机稳定识别朝上的方块面")
            rate.sleep()
        return None
        
    def _check_target_reachable(self):
        """Get and check if the target face is reachable"""
        _desired_yaw = DESIRED_YAW_DICT[self.info.current_face][self.info.target_face]
        if _desired_yaw is not None:
            self.info.desired_yaw = _desired_yaw
            return True
        else:
            rospy.logerr_throttle(1.0, "无法从 %s 面转到 %s 面", self.info.current_face, self.info.target_face)
            return False
        
    def _check_rotate_terminate_condition(self):
        """Check if the desired yaw is reached"""
        if self._check_current_visible() == False:
            return False
        _current_yaw = self.info.object_local_pose.yaw()
        _angle_diff = compute_angle_distance(angle1=_current_yaw, angle2=self.info.desired_yaw)
        tolerance = self.info.tolerance_yaw / 2 if self._reorient_for_flip else self.info.tolerance_yaw
        if _angle_diff < tolerance:
            rospy.loginfo("方块已转到目标方向")
            return True
        else:
            return False
        
    def _check_flip_start_condition(self):
        """Check if the object is centered for flipping"""
        if self._check_current_visible() == False:
            return None
        position_error = np.linalg.norm(self.info.object_local_pose.xy() - self.object_center_pos[:2])
        yaw_error = compute_angle_distance(self.info.object_local_pose.yaw(), self.info.desired_yaw)
        object_at_palm_center = position_error <= self.info.tolerance_xy
        object_no_rot = yaw_error < self.info.tolerance_yaw/2
        if object_at_palm_center and object_no_rot:
            rospy.loginfo("翻转准备: 方块位置和方向已达到设定要求")
            return True
        else:
            return False
        
    def _check_rotate_start_condition(self):
        """Check if the object is centered for rotation"""
        if self._check_current_visible() == False:
            return None
        position_error = np.linalg.norm(self.info.object_local_pose.xy() - self.object_center_pos[:2])
        if position_error <= self.info.tolerance_xy:
            rospy.loginfo("旋转准备: 方块位置已达到设定要求")
            return True
        else:
            return False
        
    def call_reset_hand(self):
        """Reset the hand to home position"""
        self.info.running_policy = "RESET_HAND"
        rospy.loginfo("请求手部复位: 等待执行器发送抓取准备姿态")
        goal = RunPolicyGoal(policy_name="RESET_HAND")
        self._action_client.send_goal(goal)
        self._action_client.wait_for_result()
        if self._action_client.get_state() != GoalStatus.SUCCEEDED:
            self.info.current_state = TaskBState.ERROR
            rospy.logerr("手部复位失败，停止自动任务；请查看扭矩释放结果")
            rospy.signal_shutdown("hand reset failed")
            raise RuntimeError("Hand reset action did not succeed; stopping task")
        rospy.loginfo("手部复位完成：电机已进入到位范围")
        
    def call_reset_object(self, current_policy="ROT"):
        """Reset the object to the center"""
        if not self.allow_reset:
            rospy.logwarn("方块复位功能已关闭")
            return
        
        self.info.running_policy = f"RESET_OBJECT_{current_policy}"
        rospy.loginfo("请求方块复位: 用于%s准备，等待执行器完成各步骤",
                      "旋转" if current_policy == "ROT" else "翻转")
        goal = RunPolicyGoal(policy_name=f"RESET_OBJECT_{current_policy}")
        self._action_client.send_goal(goal)
        self._action_client.wait_for_result()
        if self._action_client.get_state() != GoalStatus.SUCCEEDED:
            self.info.current_state = TaskBState.ERROR
            reason = self._action_client.get_goal_status_text() or "执行器未提供原因"
            rospy.logerr("方块复位失败：%s；停止自动任务", reason)
            rospy.signal_shutdown("object reset failed")
            raise RuntimeError("Object reset action did not succeed: {}".format(reason))

        rospy.loginfo("方块复位请求完成")

    def get_object_pose(self):
        """ Return x, y, z, w, x, y, z """
        transform = rospy.wait_for_message("/object_transform", TransformStamped).transform
        pose = [
            transform.translation.x,
            transform.translation.y,
            transform.translation.z,
            transform.rotation.w,
            transform.rotation.x,
            transform.rotation.y,
            transform.rotation.z
        ]
        return pose

    def _prepare_rotation(self):
        """Retry object adjustment until rotation preparation is satisfied."""
        ready = self._check_rotate_start_condition()
        if ready is None:
            return False
        reset_performed = False
        if ready and self.forced_reset and self.allow_reset and not self._rotation_forced_reset_done:
            self.call_reset_object(current_policy="ROT")
            reset_performed = True
            self._rotation_forced_reset_done = True
            ready = self._check_rotate_start_condition()
            if ready is None:
                return False
        if ready:
            self._rotation_forced_reset_done = False
            return True
        if not self.allow_reset:
            rospy.logerr("方块未满足旋转准备条件，且方块复位已关闭，停止自动任务")
            self.info.current_state = TaskBState.ERROR
            return False
        if not reset_performed:
            self.call_reset_object(current_policy="ROT")
        return False

    def _prepare_flip(self):
        """Only permit a flip after checking the current preparation conditions."""
        ready = self._check_flip_start_condition()
        if ready is None:
            return False  # Wait for vision before attempting another adjustment.
        reset_performed = False
        if ready and self.forced_reset and self.allow_reset and not self._flip_forced_reset_done:
            self.call_reset_object(current_policy="FLIP")
            reset_performed = True
            self._flip_forced_reset_done = True
            # A forced reset can move the cube away from the acceptable pose.
            ready = self._check_flip_start_condition()
            if ready is None:
                return False
        if ready:
            self._flip_forced_reset_done = False
            return True
        yaw_error = compute_angle_distance(self.info.object_local_pose.yaw(), self.info.desired_yaw)
        if yaw_error >= self.info.tolerance_yaw / 2:
            # A positional reset snaps to the nearest right angle, which may
            # differ from the desired flip orientation. Rotate toward it first.
            rospy.loginfo("方块方向未达到翻转条件，先继续旋转调整")
            self._reorient_for_flip = True
            self.info.current_state = TaskBState.BEFORE_ROTATE
            return False
        if not self.allow_reset:
            rospy.logerr("方块未满足翻转准备条件，且方块复位已关闭，停止自动任务")
            self.info.current_state = TaskBState.ERROR
            return False
        if not reset_performed:
            self.call_reset_object(current_policy="FLIP")
        return False

    def _update_fixed_flip(self):
        """Let the fixed trajectory and hand reset finish before checking the face."""
        status = self._action_client.get_state()
        if status in (GoalStatus.PENDING, GoalStatus.ACTIVE, GoalStatus.PREEMPTING, GoalStatus.RECALLING):
            return
        if status != GoalStatus.SUCCEEDED:
            rospy.logerr("固定翻转未完成：%s", self._action_client.get_goal_status_text())
            self.info.current_state = TaskBState.ERROR
            return
        target_up = self._check_face_upwards(face=self.info.target_face)
        current_up = self._check_face_upwards(face=self.info.current_face)
        if target_up and not current_up:
            rospy.loginfo("固定翻转完成，目标面已朝上")
            self.info.current_state = TaskBState.DONE
        elif current_up:
            rospy.loginfo("固定翻转后目标面尚未朝上，重新准备下一次翻转")
            self.info.current_state = TaskBState.BEFORE_ROTATE

    def execute_current_face(self):
        # self.timer.reset()
        self._flip_forced_reset_done = False
        self._rotation_forced_reset_done = False
        self._reorient_for_flip = False
        self.info.current_state = TaskBState.BEFORE_WAIT
        self.info.time_current_start = rospy.get_time()
        rospy.loginfo("开始目标: 当前面 %s，目标面 %s", self.info.current_face, self.info.target_face)

        # reset hand
        self.call_reset_hand()
        self.info.current_state = TaskBState.WAIT
        self.info.time_current_wait_start = rospy.get_time()
        last_reported_state = None
        last_status_time = 0.0
        while not self._check_timeout():

            state = self.info.current_state
            now = rospy.get_time()
            if state != last_reported_state or now - last_status_time >= 15.0:
                rospy.loginfo("任务阶段：%s", STATE_DESCRIPTIONS.get(state, str(state)))
                last_reported_state = state
                last_status_time = now

            rospy.logdebug_throttle(1, f"Current state: {self.info.current_state}")

            if not self._check_target_reachable():
                self.info.current_state = TaskBState.ERROR
                break
            
            if self.info.current_state == TaskBState.WAIT:
                if self._check_current_visible() and \
                    self._check_face_upwards(face=self.info.current_face):
                    self.info.current_state = TaskBState.BEFORE_ROTATE
            
            elif self.info.current_state == TaskBState.BEFORE_ROTATE:
                if self._check_rotate_terminate_condition():
                    """Just skip rotating the object"""
                    self._reorient_for_flip = False
                    self.info.current_state = TaskBState.BEFORE_FLIP
                elif self._prepare_rotation():
                    self.info.time_current_rot_start = rospy.get_time()
                    self.info.running_policy = "ROT_CW"
                    goal = RunPolicyGoal(policy_name="ROT_CW")
                    self._action_client.send_goal(goal)
                    self.info.current_state = TaskBState.ROTATE_CW
                elif self.info.current_state == TaskBState.ERROR:
                    break

            elif self.info.current_state == TaskBState.ROTATE_CW or \
                self.info.current_state == TaskBState.ROTATE_CCW:
                """Continue rotating the object"""
                if self._check_rotate_terminate_condition():
                    """Stop rotating the object"""
                    self._action_client.cancel_goal()
                    self._reorient_for_flip = False
                    self.info.current_state = TaskBState.BEFORE_FLIP

            elif self.info.current_state == TaskBState.BEFORE_FLIP:
                if self._prepare_flip():
                    """Configure the flipping policy here"""
                    self._flip_policy_running = False
                    self.info.time_current_flip_start = rospy.get_time()
                    self.info.running_policy = "FLIP_OUT"
                    goal = RunPolicyGoal(policy_name="FLIP_OUT")
                    t_flip_start = time.time()
                    self.info.current_state = TaskBState.FLIP_OUT
                    self._action_client.send_goal(goal)
                elif self.info.current_state == TaskBState.ERROR:
                    break

            elif self.info.current_state == TaskBState.FLIP_IN or \
                self.info.current_state == TaskBState.FLIP_OUT:
                """Continue flipping the object"""
                if self.info.running_policy == "FLIP_OUT":
                    self._update_fixed_flip()
                    if self.info.current_state in (TaskBState.DONE, TaskBState.ERROR):
                        break
                    self.fsm_rate.sleep()
                    continue
                target_face_upwards = self._check_face_upwards(face=self.info.target_face)
                current_face_upwards = self._check_face_upwards(face=self.info.current_face)
                if target_face_upwards and not current_face_upwards:
                    """Stop flipping the object"""
                    t_flip_end = time.time()
                    # self.timer.add_time_flip(t_flip_end - t_flip_start)
                    # self.timer.add_object_pose(self.get_object_pose())
                    self.info.current_state = TaskBState.DONE
                    break

            else:
                raise ValueError(f"Invalid FSM state: {self.info.current_state}")

            self.fsm_rate.sleep()

        if self.info.current_state not in [TaskBState.DONE, TaskBState.ERROR]:
            self.info.current_state = TaskBState.TIMEOUT

        rospy.loginfo("目标执行结束: %s → %s，%s",
                      self.info.current_face, self.info.target_face,
                      STATE_DESCRIPTIONS.get(self.info.current_state, str(self.info.current_state)))

    def execute_new_face(self, face):
        assert face in ["A", "B", "C", "D", "E", "F"]
        self.info.target_face = face
        self.execute_current_face()
        return self.info.current_state != TaskBState.ERROR

    def get_random_next_face(self, curr_face):
        """
        get the next face reachable from current one (randomly)
        """
        candidate_face_list = []
        for next_face in ["A", "B", "C", "D", "E", "F"]:
            if DESIRED_YAW_DICT[curr_face][next_face] is not None:
                candidate_face_list.append(next_face)
        return np.random.choice(candidate_face_list)

    def main_offline_test(self, mode=None):
        """
        test offline without a judge machine
        """
        if mode == TaskBOfflineMode.USER:
            while True:
                new_face = input("Enter next face [A~F], or Q to quit: ")
                if not self.execute_new_face(new_face):
                    break
                if self.info.current_state == TaskBState.DONE:
                    self.info.current_face = new_face
        elif mode == TaskBOfflineMode.FIXED:
            initial_face = self._wait_for_initial_face()
            if initial_face is None:
                return
            self.info.current_face = initial_face
            cycle = ["A", "B", "C", "D", "E", "F", "E", "D", "C", "B"]
            start = cycle.index(initial_face)
            for step in range(1, len(cycle) * 10):
                new_face = cycle[(start + step) % len(cycle)]
                if not self.execute_new_face(new_face):
                    break
                if self.info.current_state == TaskBState.DONE:
                    self.info.current_face = new_face
        elif mode == TaskBOfflineMode.RANDOM:
            self.info.current_face = "A"
            num_executed_faces = 0
            while True:
                new_face = self.get_random_next_face(self.info.current_face)
                rospy.loginfo("下一个目标面：%s", new_face)
                if not self.execute_new_face(new_face):
                    break
                if self.info.current_state == TaskBState.DONE:
                    self.info.current_face = new_face
                    num_executed_faces += 1
                if num_executed_faces >= self.info.face_seq_length:
                    break
        elif mode == TaskBOfflineMode.RANDOM_FROM_FILE:
            self.info.current_face = "A"
            sequence_from_file = yaml.safe_load(open(os.path.join(rospkg.RosPack().get_path("leap_task_B"), "config/taskB_face_sequence_100.yaml")))
            for new_face in sequence_from_file[1:]:
                t_exec_start = time.time()
                if not self.execute_new_face(new_face):
                    break
                t_exec_end = time.time()
                exec_time = t_exec_end - t_exec_start
                # self.timer.save_data(new_face, exec_time)
                if self.info.current_state == TaskBState.DONE:
                    self.info.current_face = new_face
        else:
            raise NotImplementedError

    def start_task(self):
        self._rgmc_client["start"]()

    def stop_task(self):
        self._rgmc_client["stop"]()

    def record_finish(self):
        self._rgmc_client["record"]()

    def main_online_test(self):
        """
        test online with a judge machine
        """
        self.start_task()

        num_executed_faces = 0
        while num_executed_faces < self.info.face_seq_length:
            new_face = deepcopy(rospy.wait_for_message("/rgcm_eval/task2/goal", String).data)
            rospy.loginfo("收到目标面：%s", new_face)
            if new_face == self.info.current_face:
                self.info.current_state == TaskBState.DONE
                # print(f"Current state: {self.info.current_state}")
                rospy.loginfo("当前面已是目标面，跳过本次动作")
                self.record_finish()
            else:
                if not self.execute_new_face(new_face):
                    break
                if self.info.current_state == TaskBState.DONE:
                    self.info.current_face = new_face
                    self.record_finish()
            num_executed_faces += 1

        self.stop_task()
        

if __name__ == "__main__":
    rospy.init_node("taskB_highlevel", log_level=rospy.INFO)
    # MODIFY THIS TWO LINES TO RUN ONLINE
    taskB = TaskBHighLevel(online=False)
    # taskB.main_offline_test(mode=TaskBOfflineMode.FIXED)
    taskB.main_offline_test(mode=TaskBOfflineMode.FIXED)
    # taskB.main_online_test()
