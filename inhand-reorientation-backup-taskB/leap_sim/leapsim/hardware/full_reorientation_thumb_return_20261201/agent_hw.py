"""
    This script is modified from deploy.py, with the
    removal of all Hydra related stuff.
    This script is a ROS node file.
    This script runs all agents used in leap_task_B.
"""


import pdb
from copy import deepcopy
import math
import os
import threading
import time
import xml.etree.ElementTree as ET

import yaml
import rospy
import rospkg
import rosgraph
import actionlib
from typing import Dict
from std_msgs.msg import Bool, String
from geometry_msgs.msg import TransformStamped
from sensor_msgs.msg import JointState
from std_srvs.srv import SetBool, Trigger

import numpy as np
from isaacgym.torch_utils import quat_from_euler_xyz
import torch
from gym import spaces
from rl_games.algos_torch import model_builder
from rl_games.torch_runner import Runner, _override_sigma, _restore

from leapsim.learning import amp_continuous, amp_models, amp_network_builder, amp_players
from leapsim.utils.rlgames_utils import RLGPUAlgoObserver

from leap_hardware.srv import object_state
from leap_task_B.leap_grasp_cube import LeapGraspCommander
from leap_task_B.flip_stop_detection import FlipStopDetector
# from leapsim.hardware_controller import LeapHand
from leap_hardware.hardware_controller import LeapHand
from leap_hardware.cartesian_lift import CartesianTipLift
# ROT_CW_TRANSFER_v1
from leap_hardware import leap_hand_utils as lhu
from leap_hardware.guarded_ft import load_limits
from flip_tracking_recorder import FlipTrackingRecorder, motor_target_degrees, motor_tracking_degrees
from reset_feedback_guard import ResetFeedbackGuard, ResetTrackingError, ResetActionPreempted
from middle_thumb_trial import (HELD_SIM, HELD_MOTORS, ACTIVE_SIM, ACTIVE_MOTORS, RAD_PER_TICK,
                                CENTER_TIP_OFFSET, CENTER_THUMB_APPROACH_MARGIN,
                                CenteredPlanUnreachable, centered_plan, fixed_avoidance_pose,
                                middle_thumb_plan, middle_thumb_raw_target)
from cube_avoidance import CubeAvoidancePlanner, CubeAvoidanceUnavailable
from fixed_flip_trajectory import DEFAULT_TRAJECTORY, load_fixed_flip

from leap_task_B.msg import RunPolicyAction, RunPolicyActionFeedback, RunPolicyActionResult
from leap_task_B.taskB_utils import compute_angle_distance, get_euler_from_quat, \
    get_quat_from_euler, get_z_up_quat


POLICY_DESCRIPTIONS = {
    "RESET_HAND": "手部回到抓取准备姿态",
    "RESET_OBJECT_TEST": "调整方块位置",
    "RESET_OBJECT": "调整方块位置",
    "RESET_OBJECT_ROT": "为旋转调整方块位置",
    "RESET_OBJECT_FLIP": "为翻转调整方块位置",
    "RESET_OBJECT_AGGRESSIVE": "执行方块边缘位置恢复",
    "RESET_OBJECT_MIDDLE_THUMB_TEST": "中指和拇指复位测试",
    "RESET_OBJECT_CENTERED_TEST": "中指和拇指面中心复位测试",
    "RESET_OBJECT_CENTERED_FIXED_FLIP": "双指复位后执行固定翻转",
    "ROT_CW": "顺时针旋转方块",
    "ROT_CCW": "逆时针旋转方块",
    "FLIP_IN": "向内翻转方块",
    "FLIP_OUT": "向外翻转方块",
}

CENTERED_TRIAL_POLICIES = ("RESET_OBJECT_MIDDLE_THUMB_TEST", "RESET_OBJECT_CENTERED_TEST",
                           "RESET_OBJECT_CENTERED_FIXED_FLIP")
CENTERED_FLIP_TOLERANCE_M = .0075


class CubeReachedResetEdge(Exception):
    """The cube entered the existing edge-recovery region during a reset."""


def cube_in_reset_edge(x, y):
    return x <= -.07 or (x < -.035 and y > .05)


def unscale(x, lower, upper):
    return (2.0 * x - upper - lower) / (upper - lower)

def fill_config(config):
    """Set config default"""
    if "include_history" not in config["task"]["env"]:
        config["task"]["env"]["include_history"] = True

    if "include_targets" not in config["task"]["env"]:
        config["task"]["env"]["include_targets"] = True

    if "history_length" not in config["task"]["env"]:
        config["task"]["env"]["history_length"] = 3

    if "include_obj_target" not in config["task"]["env"]:
        config["task"]["env"]["include_obj_target"] = False

    return config

def restore(policy_config, leap_sim_path):
    """Restore the RL network from config"""
    # set default
    policy_config = fill_config(policy_config)

    rlg_config_dict = policy_config["train"]
    rlg_config_dict["params"]["config"]["env_info"] = {}
    
    # adjust number of observations
    if policy_config["task"]["env"]["include_obj_target"]:
        policy_config["task"]["env"]["numObservations"] += \
            4 * policy_config["task"]["env"]["history_length"]
    _num_obs = policy_config["task"]["env"]["numObservations"]

    _num_actions = 16
    observation_space = spaces.Box(np.ones(_num_obs) * -np.Inf, np.ones(_num_obs) * np.Inf)
    rlg_config_dict["params"]["config"]["env_info"]["observation_space"] = observation_space
    action_space = spaces.Box(np.ones(_num_actions) * -1.0, np.ones(_num_actions) * 1.0)
    rlg_config_dict["params"]["config"]["env_info"]["action_space"] = action_space
    rlg_config_dict["params"]["config"]["env_info"]["agents"] = 1

    def build_runner(algo_observer):
        runner = Runner(algo_observer)
        runner.algo_factory.register_builder("amp_continuous", lambda **kwargs: amp_continuous.AMPAgent(**kwargs))
        runner.player_factory.register_builder(
            "amp_continuous", lambda **kwargs: amp_players.AMPPlayerContinuous(**kwargs)
        )
        model_builder.register_model(
            "continuous_amp", lambda network, **kwargs: amp_models.ModelAMPContinuous(network)
        )
        model_builder.register_network("amp", lambda **kwargs: amp_network_builder.AMPBuilder())

        return runner

    runner = build_runner(RLGPUAlgoObserver())
    runner.load(rlg_config_dict)
    runner.reset()

    overide_ckpt_path = os.path.join(leap_sim_path, 'leapsim/runs', policy_config["checkpoint"])
    args = {"train": False, "play": True, "checkpoint": overide_ckpt_path, "sigma": None}

    _player = runner.create_player()
    _restore(_player, args)
    _override_sigma(_player, args)

    extra_args = {"num_obs": _num_obs, "num_actions": _num_actions}
    return _player, extra_args

def get_nearest_yaw_pi2(yaw):
    """Get the nearest yaw in [-pi/2, 0.0, pi/2, pi]"""
    _candidate_yaws = [-np.pi/2, 0.0, np.pi/2, np.pi]
    _distance = np.inf * np.ones(4,)
    for i in range(4):
        _distance[i] = compute_angle_distance(yaw, _candidate_yaws[i])
    return _candidate_yaws[np.argmin(_distance)]
    

class MultiHardwarePlayer(object):
    """Restores multiple agent networks, and provides leaphand control"""
    node_name = "hardware_agent_node"
    centered_trial_policies = CENTERED_TRIAL_POLICIES
    plan_rejection_status_prefix = ""
    load_policy_checkpoints = True

    def __init__(self) -> None:
        rospy.init_node(self.node_name)
        self.rot_cw_tcp_lift_mm = float(rospy.get_param("~rot_cw_tcp_lift_mm", 5.0))
        if not np.isfinite(self.rot_cw_tcp_lift_mm) or self.rot_cw_tcp_lift_mm < 0:
            raise ValueError("rot_cw_tcp_lift_mm must be finite and nonnegative")
        self._centered_return_raw = None
        self._fast_reset_target_raw = None
        self._monitor_reset_edge = False
        self._reset_edge_event = None
        self._reset_cube_sample = None
        self.device = rospy.get_param("policy_device", "cuda:0")
        self.control_hz = rospy.get_param("control_hz", 20)
        self.action_name = rospy.get_param("action_name", "run_policy")
        self.control_rate = rospy.Rate(self.control_hz)

        rospack = rospkg.RosPack()
        self.package_paths = {
            "leap_sim": rospack.get_path("leap_sim")
        }

        self.load_and_initialize_agent_config()
        self.initialize_software()
        self.initialize_hardware()
        if rospy.get_param("~require_guarded_hand", False):
            self._guard_master = rosgraph.Master(rospy.get_name())
            self._guard_uri = self._guard_master.lookupService("/leap_position")
            self._guard_timer = rospy.Timer(rospy.Duration(0.5), self._check_guard_service)
        if rospy.is_shutdown():
            raise rospy.ROSInterruptException("shutdown before policy server startup")
        # Expose the action server only when the hand and object services are
        # ready, so a task cannot race with initialization of self.leap_hw.
        self.start_action_server()
        rospy.loginfo("Policy action server is ready!")

    def _check_guard_service(self, _event):
        try:
            if self._guard_master.lookupService("/leap_position") != self._guard_uri:
                raise RuntimeError("hand service provider changed")
        except Exception as exc:
            rospy.logerr("Guarded hand service lost; stopping agent: %s", exc)
            rospy.signal_shutdown("guarded hand service lost")

    ## Setup APIs
    # ----------------------------------------

    def load_reset_via_points(self, cfg):
        """Load hand pos via points when reset"""
        # only thumb and finger3 are allowed to move for these via points
        self.reset_finger_up_pos = cfg["finger_up_pos"]
        self.reset_finger_reach_out_pos = cfg["finger_reach_out_pos"]
        self.reset_finger_back_pos = cfg["finger_back_pos"]
        self.reset_finger_up_pos[0:4] = self.init_pose[0:4].copy()
        self.reset_finger_up_pos[8:12] = self.init_pose[8:12].copy()
        self.reset_finger_reach_out_pos[0:4] = self.init_pose[0:4].copy()
        self.reset_finger_reach_out_pos[8:12] = self.init_pose[8:12].copy()
        self.reset_finger_back_pos[0:4] = self.init_pose[0:4].copy()
        self.reset_finger_back_pos[8:12] = self.init_pose[8:12].copy()

    def load_and_initialize_agent_config(self):
        """Load RL agent config and restore the networks"""
        self.policy_name_to_config_map = {}
        self.policy_name_to_player_map = {}
        self.policy_name_to_extra_args_map = {}
        self.hand_asset_name = ""
        self.sim_to_real_indices = list(range(16))
        self.real_to_sim_indices = list(range(16))

        # load all plain-text configs
        self.rl_agent_index = yaml.safe_load(
            open(os.path.join(self.package_paths["leap_sim"], "leapsim/cfg/dict", "task_B_config.yaml"))
        )
        for task in self.rl_agent_index:
            for sub_task in self.rl_agent_index[task]:
                policy_name = f"{task.upper()}_{sub_task.upper()}"
                if self.rl_agent_index[task][sub_task] == "None":
                    self.policy_name_to_config_map[policy_name] = None
                    continue

                checkpoint_name = self.rl_agent_index[task][sub_task]
                config_yaml_path = os.path.join(self.package_paths["leap_sim"], "leapsim/cfg/dict", \
                                               f"leap-{task}-{checkpoint_name}.yaml") 
                policy_config = yaml.safe_load(open(config_yaml_path))
                self.policy_name_to_config_map[policy_name] = policy_config

                rospy.loginfo(f"Load {policy_name} from {config_yaml_path}!")

                # use information from the very first config
                if self.hand_asset_name == "":
                    self.hand_asset_name = policy_config["task"]["env"]["asset"]["handAsset"]
                    self.sim_to_real_indices = policy_config["task"]["env"]["sim_to_real_indices"]
                    self.real_to_sim_indices = policy_config["task"]["env"]["real_to_sim_indices"]

        # get dof limits
        self.get_dof_limits()

        # restore all networks
        for name, policy_config in self.policy_name_to_config_map.items():
            if not self.load_policy_checkpoints:
                player, extra_args = None, {}
            elif name == "FLIP_OUT":
                rospy.loginfo("FLIP_OUT 使用固定翻转轨迹，跳过翻转网络加载")
                player, extra_args = None, {}
            elif name == "ROT_CCW":
                rospy.loginfo("ROT_CCW 已禁用，旋转统一使用 ROT_CW")
                player, extra_args = None, {}
            elif policy_config is None:
                player, extra_args = None, {}
            else:
                player, extra_args = restore(policy_config, self.package_paths['leap_sim'])
            self.policy_name_to_player_map[name] = player
            self.policy_name_to_extra_args_map[name] = extra_args

        if self.load_policy_checkpoints:
            rospy.loginfo("All agents are restored successfully!")

        # others
        _taskB_config_path = os.path.join(rospkg.RosPack().get_path("leap_task_B"), "config/taskB_XL.yaml")
        _taskB_config = yaml.safe_load(
            open(_taskB_config_path)
        )
        self.action_scale = _taskB_config["control"]["action_scale"]
        # A supervised low-speed hardware trial may request slower transitions
        # without changing the original task configuration or trained policies.
        self.smooth_move_time = float(rospy.get_param(
            "~smooth_move_time", _taskB_config["control"]["smooth_move_time"]))
        if not np.isfinite(self.smooth_move_time) or self.smooth_move_time <= 0:
            raise ValueError("~smooth_move_time must be a positive finite number")
        self.thumb_precontact_gap_mm = float(rospy.get_param(
            "~thumb_precontact_gap_mm", (CENTER_TIP_OFFSET + CENTER_THUMB_APPROACH_MARGIN) * 1000.))
        if not np.isfinite(self.thumb_precontact_gap_mm) or self.thumb_precontact_gap_mm < 0:
            raise ValueError("~thumb_precontact_gap_mm must be a non-negative finite number")
        self.reset_cube_z = float(rospy.get_param("~reset_cube_z", _taskB_config["control"]["reset_cube_z"]))
        if not np.isfinite(self.reset_cube_z):
            raise ValueError("~reset_cube_z must be finite")
        rospy.loginfo("执行参数: 关节过渡 %.2f 秒/段，策略频率 %.1f Hz，动作缩放 %.5f",
                      self.smooth_move_time, self.control_hz, self.action_scale)
        rospy.loginfo("双指复位: 拇指接触前沿面外法线总偏移 %.1f mm", self.thumb_precontact_gap_mm)
        rospy.loginfo("双指复位: 规划使用固定方块中心 world Z %.1f mm", self.reset_cube_z * 1000.)
        self.rl_cube_length = _taskB_config["control"]["rl_cube_length"]
        self.model_based_cube_length = _taskB_config["control"]["model_based_cube_length"]
        self.flip_fingertip_radius = _taskB_config["control"]["flip_fingertip_radius"]
        self.rot_fingertip_radius = _taskB_config["control"]["rot_fingertip_radius"]
        self.enable_stop_after_every_flip = _taskB_config["control"]["enable_stop_after_every_flip"]
        self.control_stop_duration = _taskB_config["control"]["control_stop_duration"]
        self.flip_stop_detect_threshold = _taskB_config["control"]["flip_stop_detect_threshold"]

        ## hand reset pose
        # canonical_pose_path = os.path.join(self.package_paths["leap_sim"], "leapsim/cache", "leap_canonical_pose_v2.npy")
        self.init_pose = np.array(_taskB_config["leap_canonical_pose_v2"])
        if "reset_via_hand_pos" in _taskB_config:
            self.load_reset_via_points(_taskB_config["reset_via_hand_pos"])

        ## object should be reset to this position for better manipulation
        # self.object_center_pose = np.array([-0.0542509-0.005, 0.04004605-0.005, 0.08418902+0.005, 0.0, 0.0, 0.0, 1.0])
        self.object_center_pose = np.concatenate((_taskB_config["object_center_pos"], [0, 0, 0, 1]))
        self.rot_reset_pos = _taskB_config["reset_object_pos"]["rot"]
        self.flip_reset_pos = _taskB_config["reset_object_pos"]["flip"]
        
        self.finger_to_sim_index_map = {
            "finger1": [0, 1, 2, 3],
            "thumb": [4, 5, 6, 7],
            "finger2": [8, 9, 10, 11],
            "finger3": [12, 13, 14, 15]
        }
        # keep the disabled fingers at init_pose (finger1, finger2, finger3, thumb)
        self.disabled_fingers = []

        ## Initialize anomaly publisher
        self.current_policy_name = ""
        self.control_fail_pub = rospy.Publisher("/hand_control_fail", Bool, queue_size=1)
        self.control_fail_detail_pub = rospy.Publisher("/hand_control_fail_detail", String, queue_size=1)
        self.action_detail_pub = rospy.Publisher("/hand_action_detail", String, queue_size=10)
        self._next_control_detail_time = 0.0

        rospy.loginfo(f"Load config from {_taskB_config_path}!")

    def initialize_hardware(self):
        """Initialize LeapHand and object state service"""
        # Start LeapHand API
        rospy.loginfo("Waiting for hand services /leap_position and /leap_velocity...")
        rospy.wait_for_service("/leap_position")
        rospy.wait_for_service("/leap_velocity")
        self.leap_hw = LeapHand()
        self.leap_hw.leap_dof_lower = self.leap_dof_lower.cpu().numpy()
        self.leap_hw.leap_dof_upper = self.leap_dof_upper.cpu().numpy()
        self.leap_hw.sim_to_real_indices = self.sim_to_real_indices
        self.leap_hw.real_to_sim_indices = self.real_to_sim_indices
        self.rot_cw_tcp_lifter = CartesianTipLift(self.leap_hw.leap_kin)
        rospy.loginfo("ROT_CW 神经网络输出指尖目标 world Z 偏置: %.1f mm", self.rot_cw_tcp_lift_mm)

        self.reset_feedback = ResetFeedbackGuard(
            tolerance_deg=float(rospy.get_param("~reset_tolerance_deg", 8.0)),
            settle_timeout=float(rospy.get_param("~reset_settle_timeout", 0.0)),
            stable_time=float(rospy.get_param("~reset_stable_time", 0.2)),
            max_age=float(rospy.get_param("~reset_feedback_max_age", 0.4)),
            max_tracking_error_deg=float(rospy.get_param("~reset_max_tracking_error_deg", 30.0)),
            max_tracking_duration=float(rospy.get_param("~reset_max_tracking_duration", 1.0)),
        )
        # Grasp gating is independent of the optionally relaxed reset limits.
        self.grasp_tolerance_deg = float(rospy.get_param("~grasp_tolerance_deg", 8.0))
        self.grasp_stable_time = float(rospy.get_param("~grasp_stable_time", 0.2))
        if (not np.isfinite(self.grasp_tolerance_deg) or self.grasp_tolerance_deg <= 0 or
                not np.isfinite(self.grasp_stable_time) or self.grasp_stable_time <= 0):
            raise ValueError("抓取到位容差和稳定时间必须是正数")
        release_service = "/leaphand_node/emergency_release"
        height_service = "/leaphand_node/rotation_height_guard"
        try:
            rospy.wait_for_service(release_service, timeout=3.0)
            rospy.wait_for_service(height_service, timeout=3.0)
            master = rosgraph.Master(rospy.get_name())
            position_uri = master.lookupService("/leap_position")
            if (position_uri != master.lookupService(release_service) or
                    position_uri != master.lookupService(height_service)):
                raise RuntimeError("反馈、扭矩释放和旋转高度保护服务不属于同一节点")
            self._guard_release_proxy = rospy.ServiceProxy(release_service, Trigger)
            self._rotation_height_guard_proxy = rospy.ServiceProxy(height_service, SetBool)
            self._rotation_height_guard_enabled = False
            self._set_rotation_height_guard(False)
            rospy.on_shutdown(self._shutdown_rotation_height_guard)
            self._reset_feedback_sub = rospy.Subscriber(
                "/leaphand_node/feedback", JointState, self._on_reset_feedback, queue_size=1)
            first_feedback = rospy.wait_for_message("/leaphand_node/feedback", JointState, timeout=3.0)
            self._on_reset_feedback(first_feedback)
            self.reset_feedback.snapshot()
        except Exception as exc:
            raise RuntimeError("受保护手部接口未就绪，请重启 guarded_hand_trial.launch: {}".format(exc))
        timeout = self.reset_feedback.settle_timeout
        rospy.loginfo("复位跟踪检查已启用: 关节容差 %.1f°，%s",
                      self.reset_feedback.tolerance_deg,
                      "到位等待无时限" if timeout == 0 else "到位等待最多 {:.1f} 秒".format(timeout))
        rospy.loginfo("翻转抓取到位检查: 关节容差 %.1f°，稳定 %.1f 秒",
                      self.grasp_tolerance_deg, self.grasp_stable_time)

        # Start object state service
        rospy.loginfo("Waiting for object service /object_state...")
        rospy.wait_for_service("/object_state")
        self.object_state_proxy = rospy.ServiceProxy("/object_state", object_state)

        rospy.loginfo("Hardware is initialized successfully!")
        self._middle_thumb_command_pub = rospy.Publisher(
            "/leaphand_node/cmd_leap", JointState, queue_size=1)
        self._reset_cube_sub = rospy.Subscriber(
            "/object_transform", TransformStamped, self._on_reset_cube_pose, queue_size=1)

    def _on_reset_cube_pose(self, message):
        stamp = message.header.stamp.to_sec()
        position = message.transform.translation
        if (message.header.frame_id.lstrip("/") != "world" or stamp <= 0 or
                not np.isfinite([position.x, position.y, stamp]).all()):
            self._reset_cube_sample = None
            return
        sample = (position.x, position.y, stamp)
        self._reset_cube_sample = sample
        if (getattr(self, "_monitor_reset_edge", False) and
                -.1 <= rospy.get_time() - stamp <= .5 and cube_in_reset_edge(*sample[:2])):
            self._reset_edge_event = sample

    def _on_reset_feedback(self, message):
        self.reset_feedback.update_joint_state(message, rospy.get_time())

    def initialize_software(self):
        """Initialize grasp commander and other stuff"""
        self.grasp_commander = LeapGraspCommander(visualize=False)
        self.current_player = None
        self.current_player_config = None

        # setup flip stop detection
        self.flip_stop_detector = FlipStopDetector(threshold=self.flip_stop_detect_threshold, verbose=False)

        rospy.loginfo("Software is initialized successfully!")

    def start_action_server(self):
        """Start accepting goals after hardware initialization completes."""
        self._action_feedback = RunPolicyActionFeedback()
        self._action_result = RunPolicyActionResult()
        self._action_server = actionlib.SimpleActionServer(
            self.action_name, RunPolicyAction, execute_cb=self.execute_cb, auto_start=False
        )
        self._action_server.start()

    def switch_to_policy(self, policy_name):
        """Switch to another policy"""

        # check policy illegal
        if not policy_name in self.policy_name_to_player_map or \
            self.policy_name_to_player_map[policy_name] is None:
            rospy.logerr(f"Policy {policy_name} is illegal, cannot switch!")
            return
        
        self.current_player = self.policy_name_to_player_map[policy_name]
        self.current_player_config = self.policy_name_to_config_map[policy_name]
        self.current_player_extra_args = self.policy_name_to_extra_args_map[policy_name]
        
        # set defaults
        self.current_player_config = fill_config(self.current_player_config)

        self.num_obs_single = self.current_player_extra_args["num_obs"] // 3

        # generate auxiliary goal if needed
        if "FLIP" in policy_name:
            if "IN" in policy_name:
                flip_pitch_target = -np.pi/2
            elif "OUT" in policy_name:
                flip_pitch_target = np.pi/2
            else:
                flip_pitch_target = 0.0
            self.goal_rot = quat_from_euler_xyz(
                torch.zeros(1), torch.tensor(flip_pitch_target), torch.zeros(1)
            ).to(self.device)

    def real_to_sim(self, values):
        return values[:, self.real_to_sim_indices]

    def sim_to_real(self, values):
        return values[:, self.sim_to_real_indices]

    def get_dof_limits(self):
        asset_root = self.package_paths["leap_sim"]

        tree = ET.parse(os.path.join(asset_root, self.hand_asset_name))
        root = tree.getroot()

        self.leap_dof_lower = [0 for _ in range(16)]
        self.leap_dof_upper = [0 for _ in range(16)]

        for child in root.getchildren():
            if child.tag == "joint" and child.attrib["type"] == "revolute":
                joint_idx = int(child.attrib["name"])

                for gchild in child.getchildren():
                    if gchild.tag == "limit":
                        lower = float(gchild.attrib["lower"])
                        upper = float(gchild.attrib["upper"])

                        self.leap_dof_lower[joint_idx] = lower
                        self.leap_dof_upper[joint_idx] = upper

        self.leap_dof_lower = torch.tensor(self.leap_dof_lower).to(self.device)[None, :]
        self.leap_dof_upper = torch.tensor(self.leap_dof_upper).to(self.device)[None, :]

        self.leap_dof_lower = self.real_to_sim(self.leap_dof_lower).squeeze()
        self.leap_dof_upper = self.real_to_sim(self.leap_dof_upper).squeeze()

    # ----------------------------------------

    ## Motor control APIs
    # ----------------------------------------

    def _log_action(self, message, *args):
        """Show action progress here and in the high-level task terminal."""
        detail = message % args if args else message
        if detail.startswith(("方块复位(", "方块复位:", "边缘恢复:", "手部复位:", "抓取准备(")):
            self._tracking_stage = detail
        rospy.loginfo(message, *args)
        try:
            self.action_detail_pub.publish(detail)
        except rospy.ROSException as exc:
            rospy.logwarn_throttle(5.0, "无法转发动作日志: %s", exc)

    def move_hand_to_pose(
            self, 
            start_position: np.ndarray, 
            goal_position: np.ndarray, 
            total_time: float=2.0, 
            extend_ratio: float=0.0,
            enable_preempt: bool=True,
            check_feedback: bool=False,
            wait_for_grasp: bool=False
        ):
        """
        total_time should be in seconds
        extend_ratio: percentage
        """
        start_position = np.array(start_position).copy()
        goal_position = np.array(goal_position).copy()
        
        # handle disabled fingers
        for finger_name in self.disabled_fingers:
            sim_indices = self.finger_to_sim_index_map[finger_name]
            goal_position[sim_indices] = self.init_pose[sim_indices].copy()

        duration_limiter = getattr(self, "_full_flow_motion_duration", None)
        if duration_limiter is not None:
            total_time = duration_limiter(start_position, goal_position)
        total_iters = round((total_time * self.control_hz))
        self._log_action("关节过渡: 计划 %.2f 秒，最大关节目标变化 %.1f 度；发送完成不代表电机已到位",
                         total_time, np.rad2deg(np.max(np.abs(goal_position - start_position))))
        progress_interval = max(1, round(5 * self.control_hz))
        recorder = getattr(self, "_reset_tracking_recorder", None)
        last_tracking_sample = -float("inf")
        final_target_deg = None
        final_sequence = None
        if check_feedback:
            self.reset_feedback.begin_motion()
        elif wait_for_grasp:
            self.reset_feedback.snapshot()
        next_grasp_progress = 0.0
        for i in range(round((total_iters + 1) * (1 + extend_ratio))):
            # cancel current motion
            self._check_reset_interrupt(enable_preempt)

            progress = i / total_iters
            position = (1 - progress) * start_position + progress * goal_position
            if check_feedback or wait_for_grasp:
                final_target_deg = motor_target_degrees(position, self.leap_hw, lhu.sim_ones_to_LEAPhand)
                if check_feedback:
                    self.reset_feedback.check_motion(final_target_deg)
                final_sequence = self.reset_feedback.snapshot()[0]
            issued_time = time.monotonic()
            self._fast_reset_target_raw = None
            command_sent = self.leap_hw.command_joint_position(position)
            if (check_feedback or wait_for_grasp) and not command_sent:
                raise ResetTrackingError("关节目标发送失败")
            if wait_for_grasp and issued_time >= next_grasp_progress:
                self._log_action("抓取准备(%s): 正在移动到抓取姿态", self.current_policy_name)
                next_grasp_progress = issued_time + 2.0
            if i > 0 and i < total_iters and i % progress_interval == 0:
                self._log_action("关节过渡: 已发送约 %.0f%% 的插值目标", progress * 100)
            if duration_limiter is None:
                self.control_rate.sleep()
            else:
                delay = 1. / self.control_hz - (time.monotonic() - issued_time)
                if delay > 0.:
                    time.sleep(delay)
            if recorder is not None and command_sent and (
                    time.monotonic() - last_tracking_sample >= 0.2 or i == total_iters):
                try:
                    # The guarded service returns its cached samples; it does
                    # not start an extra serial-bus read for this diagnostic.
                    feedback = np.asarray(self.leap_hw.leap_position().position, dtype=float)
                    if feedback.shape != (16,) or not np.all(np.isfinite(feedback)):
                        raise ValueError("invalid motor feedback")
                    target_deg = motor_target_degrees(position, self.leap_hw, lhu.sim_ones_to_LEAPhand)
                    read_time = time.monotonic()
                    recorder.record(issued_time, read_time, time.time(), target_deg,
                                    np.rad2deg(feedback - math.pi),
                                    stage=getattr(self, "_tracking_stage", "关节过渡"))
                    last_tracking_sample = read_time
                except Exception as exc:
                    rospy.logwarn("复位跟踪数据记录失败: %s", exc)
                    recorder = None
        else:
            self._log_action("关节过渡: 最终目标已发送")
            if check_feedback:
                self._log_action("复位跟踪: 等待电机到位")
                self.reset_feedback.wait_until_reached(
                    final_target_deg, final_sequence,
                    lambda: self._check_reset_interrupt(enable_preempt))
            elif wait_for_grasp:
                self._log_action("抓取准备(%s): 等待手指到位", self.current_policy_name)
                last_report = -float("inf")
                last_wait_sample = -float("inf")

                def on_grasp_sample(motor_id, error, actual):
                    nonlocal last_report, last_wait_sample
                    now = time.monotonic()
                    if now - last_report >= 2.0:
                        self._log_action("抓取准备(%s): 等待手指到位，最大偏差 %.1f° (ID %d)",
                                         self.current_policy_name, error, motor_id)
                        last_report = now
                    if recorder is not None and now - last_wait_sample >= 0.2:
                        try:
                            recorder.record(issued_time, now, time.time(), final_target_deg,
                                            actual, stage="抓取准备: 等待到位")
                            last_wait_sample = now
                        except Exception as exc:
                            rospy.logwarn_throttle(5.0, "抓取跟踪数据记录失败: %s", exc)

                motor_id, error, actual = self.reset_feedback.wait_for_grasp(
                    final_target_deg, final_sequence,
                    lambda: self._check_reset_interrupt(enable_preempt),
                    tolerance_deg=self.grasp_tolerance_deg,
                    stable_time=self.grasp_stable_time, on_sample=on_grasp_sample)
                if recorder is not None:
                    try:
                        recorder.record(issued_time, time.monotonic(), time.time(),
                                        final_target_deg, actual, stage="抓取准备: 已到位")
                    except Exception as exc:
                        rospy.logwarn("抓取到位数据记录失败: %s", exc)
                self._log_action("抓取准备(%s): 手指已到位，最大偏差 %.1f° (ID %d)",
                                 self.current_policy_name, error, motor_id)

    def _check_reset_interrupt(self, enable_preempt):
        if rospy.is_shutdown():
            raise ResetTrackingError("ROS 已关闭，无法确认电机到位")
        if enable_preempt and self._action_server.is_preempt_requested():
            if self.current_policy_name in self.centered_trial_policies:
                # The ordinary preempt callback moves every finger. For this
                # trial, release instead of issuing another motion.
                raise ResetActionPreempted()
            watching = getattr(self, "_monitor_reset_edge", False)
            self._monitor_reset_edge = False
            try:
                self.preempt_cb()
            finally:
                self._monitor_reset_edge = watching
            raise ResetActionPreempted()
        if getattr(self, "_monitor_reset_edge", False):
            sample = getattr(self, "_reset_edge_event", None)
            if sample is None:
                latest = getattr(self, "_reset_cube_sample", None)
                if latest is not None and -.1 <= rospy.get_time() - latest[2] <= .5:
                    if cube_in_reset_edge(*latest[:2]):
                        sample = latest
                else:
                    rospy.logwarn_throttle(5., "方块复位期间相机暂时没有新位置，无法判断边缘")
            if sample is not None:
                raise CubeReachedResetEdge(sample)

    def smooth_move_hand_to_pose(self, goal_position: np.ndarray, total_time: float=2.0,
                                 check_feedback: bool=False, wait_for_grasp: bool=False):
        """Interpolate from current hand pose to goal"""
        current_position = self.leap_hw.poll_joint_position()[0]
        self.move_hand_to_pose(start_position=current_position, goal_position=goal_position.copy(),
                               total_time=total_time, check_feedback=check_feedback,
                               wait_for_grasp=wait_for_grasp)

    # ----------------------------------------

    ## Reset APIs
    # ----------------------------------------

    def set_run_model_based_policy(self):
        self.grasp_commander.set_cube_length(self.model_based_cube_length)

    def set_run_rl_policy(self):
        self.grasp_commander.set_cube_length(self.rl_cube_length)

    def check_hand_control_failed(self):
        """Check hand control failed if finger faraway from object or too low"""
        min_fingertip_height_m = 0.000  # 指尖高度下限，单位：米（0.040 m = 50 mm）
        ftip_states, ftip_links = self.leap_hw.poll_fingertip_state()
        object_state = self.object_state_proxy().pose
        assert len(ftip_states) == 4
        failures = []
        for i in range(4):
            fingertip = ftip_states[i][0:3]
            distance = np.linalg.norm(fingertip - object_state[0:3])
            height = fingertip[2]
            if distance > 0.2 or height < min_fingertip_height_m:
                failures.append(
                    "{}: 距离={:.1f}mm(上限200), 高度={:.1f}mm(下限{:.1f}), "
                    "指尖=({:.1f},{:.1f},{:.1f})mm".format(
                        ftip_links[i], distance * 1000, height * 1000, min_fingertip_height_m * 1000,
                        *(fingertip * 1000)
                    )
                )
        self.control_fail_pub.publish(bool(failures))
        if failures and time.monotonic() >= self._next_control_detail_time:
            detail = "策略={}, 方块中心=({:.1f},{:.1f},{:.1f})mm; {}".format(
                self.current_policy_name, *(np.asarray(object_state[0:3]) * 1000),
                "; ".join(failures)
            )
            rospy.logwarn("控制异常详情: %s", detail)
            try:
                self.control_fail_detail_pub.publish(detail)
            except rospy.ROSException as exc:
                rospy.logwarn_throttle(5.0, "无法转发控制异常详情: %s", exc)
            self._next_control_detail_time = time.monotonic() + 1.0
        elif not failures:
            self._next_control_detail_time = 0.0

    def _fast_preparation_ready(self, target_deg, enable_preempt=True, *, tolerance_deg=1.0):
        """Skip a tiny preparation only after two consistent, fresh samples."""
        target = np.asarray(target_deg, dtype=float)
        if target.shape != (16,) or not np.isfinite(target).all():
            raise ResetTrackingError("准备姿态目标无效")
        self._check_reset_interrupt(enable_preempt)
        sequence, _, first = self.reset_feedback.snapshot()
        if np.max(np.abs(first - target)) > tolerance_deg:
            return False
        deadline = time.monotonic() + .15
        while time.monotonic() < deadline:
            self._check_reset_interrupt(enable_preempt)
            next_sequence, _, actual = self.reset_feedback.snapshot()
            if next_sequence > sequence:
                return (np.max(np.abs(actual - target)) <= tolerance_deg and
                        np.max(np.abs(actual - first)) <= .25)
            time.sleep(.01)
        return False

    def _remember_reset_hand_target(self):
        """Remember the encoder ticks sent by a completed RESET_HAND action."""
        hand = self.leap_hw
        normalized = unscale(self.init_pose, hand.leap_dof_lower, hand.leap_dof_upper)
        normalized = np.clip(hand.sim_to_real(normalized), -1., 1.)
        raw = np.asarray(lhu.sim_ones_to_LEAPhand(normalized), dtype=float)
        self._fast_reset_target_raw = (np.trunc(raw / RAD_PER_TICK) + .25) * RAD_PER_TICK

    def reset_hand(self, enable_preempt=True):
        """move hand to pre-grasp position"""
        self._log_action("手部复位: 正在发送抓取准备姿态")
        self.disabled_fingers.clear()
        self._fast_reset_target_raw = None

        target_deg = motor_target_degrees(self.init_pose, self.leap_hw, lhu.sim_ones_to_LEAPhand)
        if self._fast_preparation_ready(target_deg, enable_preempt):
            self.reset_feedback.begin_motion()
            self.reset_feedback.check_motion(target_deg)
            self._check_reset_interrupt(enable_preempt)
            if not self.leap_hw.command_joint_position(self.init_pose):
                raise ResetTrackingError("准备姿态目标发送失败")
            self._centered_return_raw = None
            self._remember_reset_hand_target()
            self._log_action("手部复位: 已在准备姿态附近，保持目标并跳过重复过渡")
            return

        current_position = self.leap_hw.poll_joint_position()[0]
        self.move_hand_to_pose(
            start_position=current_position, 
            goal_position=self.init_pose, 
            total_time=self.smooth_move_time,
            enable_preempt=enable_preempt,
            check_feedback=True
        )
        self._centered_return_raw = None
        self._remember_reset_hand_target()
        # TODO(yongpeng): add via points
        """add via-points here"""

    def reset_object(self, yaw=None, current_policy="ROT"):
        """reset object to center position"""
        self._log_action("方块复位(%s): 步骤 1/4，手部回到准备姿态", current_policy)
        self.grasp_commander.set_fingertip_height_bias(0.03)

        self.reset_hand()

        curr_object_state = np.array(self.object_state_proxy().pose)

        # TODO(yongpeng): debug this aggressive reset condition
        if cube_in_reset_edge(curr_object_state[0], curr_object_state[1]):
            self._log_action("方块复位: 检测到边缘位置，将先执行额外恢复动作")
            self.reset_object_aggressive()
            curr_object_state = np.array(self.object_state_proxy().pose)
        
        # disable fingers based on object position
        if curr_object_state[0] < -0.065 and curr_object_state[1] > 0.05:
            self.disabled_fingers = ["finger1", "finger2"]
        elif curr_object_state[0] > -0.035 and curr_object_state[1] > 0.04:
            self.disabled_fingers = ["thumb", "finger2"]
        elif curr_object_state[0] < -0.035 and curr_object_state[1] > 0.04:
            self.disabled_fingers = ["thumb"]
        else:
            self.disabled_fingers = ["thumb"]

        self._log_action("方块复位(%s): 步骤 2/4，向当前方块位置移动；目标设为准备姿态的手指: %s",
                         current_policy, ", ".join(self.disabled_fingers) or "无")
        
        self.grasp_commander.set_fake_cube_transform_from_pos_quat(pos=curr_object_state[0:3], quat=curr_object_state[3:7])
        self.grasp_pose = self.grasp_commander.solve_hand_grasp_IK(use_saved_ftip_pos=False)
        self.smooth_move_hand_to_pose(self.grasp_pose, total_time=self.smooth_move_time, check_feedback=True)

        if yaw is None:
            current_yaw = get_euler_from_quat(get_z_up_quat(curr_object_state[3:7]))[2]
            goal_yaw = get_nearest_yaw_pi2(current_yaw)
        else:
            goal_yaw = yaw
        desired_object_quat = get_quat_from_euler([0, 0, goal_yaw])

        if current_policy == "ROT":
            desired_object_pose = np.concatenate(
                [self.rot_reset_pos[0:2].copy(),
                [curr_object_state[2]],
                desired_object_quat])
        elif current_policy == "FLIP":
            desired_object_pose = np.concatenate(
                [self.flip_reset_pos[0:2].copy(),
                [curr_object_state[2]],
                desired_object_quat])
        else:
            desired_object_pose = np.concatenate(
                [self.object_center_pose[0:2].copy(),
                [curr_object_state[2]],
                desired_object_quat])
            
        # current_hand_pose = self.grasp_pose.copy()
        self._log_action("方块复位(%s): 步骤 3/4，向目标位置发送抓取姿态", current_policy)
        self.grasp_commander.set_fake_cube_transform_from_pos_quat(pos=desired_object_pose[0:3], quat=desired_object_pose[3:7])
        self.grasp_pose = self.grasp_commander.solve_hand_grasp_IK(use_saved_ftip_pos=True)
        self.smooth_move_hand_to_pose(self.grasp_pose, total_time=self.smooth_move_time, check_feedback=True)

        self._log_action("方块复位(%s): 步骤 4/4，手部回到准备姿态", current_policy)
        self.reset_hand()

    def _middle_thumb_move(self, goal_sim, start_raw, returning=False, total_time=None,
                           held_sim=HELD_SIM, held_motors=HELD_MOTORS, validate_start=None,
                           *, start_sim_override=None, wait_at_end=True,
                           continue_tracking=False, skip_if_ready=False, skip_known_reset=False,
                           command_guard=None):
        """Move the selected fingers; hold the other motor targets at their start ticks."""
        raw = np.asarray(self.leap_hw.leap_position().position, dtype=float)
        if raw.shape != (16,) or not np.isfinite(raw).all():
            raise ResetTrackingError("电机起点反馈无效")
        current_sim = (raw - 3.14159)[self.real_to_sim_indices]
        held_indices = np.asarray(held_sim, dtype=int)
        held_position = (start_raw - 3.14159)[self.real_to_sim_indices]
        current_sim[held_indices] = held_position[held_indices]
        measured_sim = current_sim.copy()
        if start_sim_override is not None:
            current_sim = np.asarray(start_sim_override, dtype=float).copy()
            if current_sim.shape != (16,) or not np.isfinite(current_sim).all():
                raise ResetTrackingError("连续搬运的关节起点无效")
            current_sim[held_indices] = held_position[held_indices]
        goal_sim = np.asarray(goal_sim, dtype=float).copy()
        goal_sim[held_indices] = held_position[held_indices]
        duration = self.smooth_move_time if total_time is None else total_time
        duration_limiter = getattr(self, "_full_flow_motion_duration", None)
        if duration_limiter is not None:
            duration = duration_limiter(current_sim, goal_sim)
        iterations = max(1, round(duration * self.control_hz))
        if validate_start is not None:
            validate_start(measured_sim, iterations)
            if start_sim_override is not None and not np.allclose(current_sim, measured_sim, atol=1e-9):
                validate_start(current_sim, iterations)
        if skip_if_ready:
            target = middle_thumb_raw_target(goal_sim, self.leap_hw, start_raw, held_motors)
            target_deg = np.rad2deg(target - math.pi)
            previous = getattr(self, "_fast_reset_target_raw", None)
            if (skip_known_reset and previous is not None and
                    np.array_equal(np.trunc(target / RAD_PER_TICK), np.trunc(previous / RAD_PER_TICK)) and
                    self._fast_preparation_ready(target_deg, tolerance_deg=2.0)):
                self.reset_feedback.begin_motion()
                self.reset_feedback.check_motion(target_deg)
                self._check_reset_interrupt(True)
                self._log_action("方块复位(双指): reset_hand 目标仍在保持，跳过重复准备")
                return True
            if self._fast_preparation_ready(target_deg):
                self.reset_feedback.begin_motion()
                self.reset_feedback.check_motion(target_deg)
                self._check_reset_interrupt(True)
                self._fast_reset_target_raw = None
                self._middle_thumb_command_pub.publish(JointState(position=target.tolist()))
                self._log_action("方块复位(双指): 已在准备姿态附近，保持目标并跳过重复过渡")
                return
        if continue_tracking:
            self.reset_feedback.snapshot()
        else:
            self.reset_feedback.begin_motion()
        final_sequence = None
        final_target_deg = None
        last_record = -float("inf")
        recorder = getattr(self, "_reset_tracking_recorder", None)
        for i in range(iterations + 1):
            self._check_reset_interrupt(True)
            fraction = i / iterations
            pose = (1 - fraction) * current_sim + fraction * goal_sim
            command = middle_thumb_raw_target(pose, self.leap_hw, start_raw, held_motors)
            if returning and i == iterations:
                # Preserve the measured starting tick even with float rounding.
                command = (np.rint(start_raw / (2 * math.pi / 4096)) + .25) * (2 * math.pi / 4096)
            if command_guard is not None:
                command_guard(command)
            final_target_deg = np.rad2deg(command - math.pi)
            self.reset_feedback.check_motion(final_target_deg)
            final_sequence, _, feedback_deg = self.reset_feedback.snapshot()
            issued = time.monotonic()
            self._fast_reset_target_raw = None
            self._middle_thumb_command_pub.publish(JointState(position=command.tolist()))
            if recorder is not None and (issued - last_record >= .2 or i == iterations):
                recorder.record(issued, time.monotonic(), time.time(), final_target_deg,
                                feedback_deg, stage=getattr(self, "_tracking_stage", "双指复位"))
                last_record = issued
            if duration_limiter is None:
                self.control_rate.sleep()
            else:
                delay = 1. / self.control_hz - (time.monotonic() - issued)
                if delay > 0.:
                    time.sleep(delay)
        if wait_at_end:
            self._log_action("方块复位(双指): 等待本阶段手指到位")
            def interrupt_wait():
                self._check_reset_interrupt(True)
                if command_guard is not None:
                    command_guard(command)
            self.reset_feedback.wait_until_reached(
                final_target_deg, final_sequence, interrupt_wait)
        else:
            _, _, actual = self.reset_feedback.snapshot()
            if np.max(np.abs(final_target_deg - actual)) > self.reset_feedback.tolerance_deg:
                self._log_action("方块复位(双指): 搬运跟踪偏差较大，等待当前路点到位")
                self.reset_feedback.wait_until_reached(
                    final_target_deg, final_sequence, lambda: self._check_reset_interrupt(True))

    def _cube_avoidance_planner(self, cube, start_raw, limits):
        return CubeAvoidancePlanner(self.grasp_commander.leap_kin.model, self.leap_hw, limits,
                                    start_raw, cube, lambda: self._check_reset_interrupt(True))

    def _execute_cube_avoidance_path(self, planner, path, start_raw, held_sim=(), held_motors=(),
                                     extra_clear=None, skip_if_ready=False, *, skip_known_reset=False,
                                     start_sim_override=None):
        skipped = False
        for index, point in enumerate(path):
            def validate_start(current, iterations):
                if not planner.segment_clear(current, point, held_motors, iterations, extra_clear):
                    raise ResetTrackingError("实测关节起点到下一避碰点未通过方块间隙检查")
            skipped = self._middle_thumb_move(point, start_raw, total_time=self.smooth_move_time,
                                              held_sim=held_sim, held_motors=held_motors,
                                              validate_start=validate_start,
                                              start_sim_override=start_sim_override if index == 0 else None,
                                              skip_if_ready=skip_if_ready and len(path) == 1,
                                              skip_known_reset=skip_known_reset and len(path) == 1)
        return bool(skipped) if len(path) == 1 else False

    def _move_cube_avoiding(self, cube, start_raw, start_sim, goal, limits,
                            held_sim=(), held_motors=(), extra_clear=None, *, skip_known_reset=False):
        planner = self._cube_avoidance_planner(cube, start_raw, limits)
        path = planner.plan(start_sim, goal, held_sim, held_motors, extra_clear)
        if path is None:
            raise CubeAvoidanceUnavailable("准备阶段未找到避开方块的路径")
        return self._execute_cube_avoidance_path(planner, path, start_raw, held_sim, held_motors, extra_clear,
                                                 skip_if_ready=True, skip_known_reset=skip_known_reset)

    def _centered_goal_xy(self):
        return self.rot_reset_pos[:2]

    def _middle_thumb_trial_start(self):
        """Read the current cube and joint state for an isolated two-finger trial."""
        # The target markers read this file as well. Do not show a changed
        # target while executing an old one loaded by a previous agent start.
        config_path = os.path.join(rospkg.RosPack().get_path("leap_task_B"), "config/taskB_XL.yaml")
        with open(config_path) as handle:
            config = yaml.safe_load(handle)
        if not np.allclose(np.asarray(config["reset_object_pos"]["rot"][:2], dtype=float),
                           np.asarray(self.rot_reset_pos[:2], dtype=float), atol=1e-9):
            raise ResetTrackingError("目标配置已变化，请重启 agent_hw.py")
        if (self.current_policy_name == "RESET_OBJECT_CENTERED_FIXED_FLIP" and
                not np.allclose(np.asarray(config["object_center_pos"][:2], dtype=float),
                                np.asarray(self.object_center_pose[:2], dtype=float), atol=1e-9)):
            raise ResetTrackingError("检查点配置已变化，请重启 agent_hw.py")
        if self._middle_thumb_command_pub.get_num_connections() < 1:
            raise ResetTrackingError("电机命令话题未连接守护节点")
        self._check_reset_interrupt(True)
        try:
            obj = rospy.wait_for_message("/object_transform", TransformStamped, timeout=2.0)
        except rospy.ROSException as exc:
            if self.current_policy_name in ("RESET_OBJECT_CENTERED_TEST", "RESET_OBJECT_CENTERED_FIXED_FLIP"):
                raise CenteredPlanUnreachable("方块当前不可见，开始前需要一次位置识别；双指动作未执行")
            raise ResetTrackingError("没有新的方块位姿：{}".format(exc))
        age = (rospy.Time.now() - obj.header.stamp).to_sec()
        if obj.header.frame_id.lstrip("/") != "world" or not -0.1 <= age <= .5:
            if self.current_policy_name in ("RESET_OBJECT_CENTERED_TEST", "RESET_OBJECT_CENTERED_FIXED_FLIP"):
                raise CenteredPlanUnreachable("方块当前不可见或位姿已过期；双指动作未执行")
            raise ResetTrackingError("方块位姿坐标系或时间无效；请检查相机识别")
        p, q = obj.transform.translation, obj.transform.rotation
        cube_pose = [p.x, p.y, p.z, q.x, q.y, q.z, q.w]
        start_raw = np.asarray(self.leap_hw.leap_position().position, dtype=float)
        if start_raw.shape != (16,) or not np.isfinite(start_raw).all():
            raise ResetTrackingError("没有有效的 16 电机起点反馈")
        start_sim = (start_raw - 3.14159)[self.real_to_sim_indices]
        goal_x, goal_y = self._centered_goal_xy()
        self._log_action("方块复位(双指): 起点方块=(%.1f, %.1f) mm，目标=(%.1f, %.1f) mm",
                         p.x * 1000, p.y * 1000, goal_x * 1000, goal_y * 1000)
        return cube_pose, start_raw, start_sim

    def _middle_thumb_joint_feedback(self):
        """Read joints while retaining the cube pose captured at action start."""
        raw = np.asarray(self.leap_hw.leap_position().position, dtype=float)
        if raw.shape != (16,) or not np.isfinite(raw).all():
            raise ResetTrackingError("没有有效的 16 电机反馈")
        return raw, (raw - 3.14159)[self.real_to_sim_indices]

    def reset_object_middle_thumb_test(self):
        """Run the existing two-finger plan once from the present hand pose."""
        cube_pose, start_raw, start_sim = self._middle_thumb_trial_start()
        approach, target, _ = middle_thumb_plan(self.grasp_commander, cube_pose,
                                                 self.rot_reset_pos[:2], start_sim)
        # The regular controller clips IK targets to the model joint limits.
        # Do the same for waypoints, while retaining the actual start position.
        approach = np.clip(approach, self.leap_hw.leap_dof_lower, self.leap_hw.leap_dof_upper)
        target = np.clip(target, self.leap_hw.leap_dof_lower, self.leap_hw.leap_dof_upper)
        self._check_reset_interrupt(True)
        self._log_action("方块复位(双指): 步骤 1/3，拇指和中指接近方块")
        self._middle_thumb_move(approach, start_raw)
        self._log_action("方块复位(双指): 步骤 2/3，拇指和中指推向目标")
        self._middle_thumb_move(target, start_raw)
        self._log_action("方块复位(双指): 步骤 3/3，拇指和中指回到开始姿态")
        self._middle_thumb_move(start_sim, start_raw, returning=True)
        self._log_action("方块复位(双指): 动作完成，请查看方块位置")

    def _run_centered_with_edge_monitor(self, action):
        self._reset_edge_event = None
        self._monitor_reset_edge = True
        try:
            self._check_reset_interrupt(True)
            result = action()
            self._check_reset_interrupt(True)
            return result
        except CubeReachedResetEdge as exc:
            self._monitor_reset_edge = False
            x, y, _ = exc.args[0]
            self._log_action("方块复位: 物块进入边缘区域 (%.1f, %.1f) mm，停止复位并执行边缘恢复",
                             x * 1000, y * 1000)
            raw, _ = self._middle_thumb_joint_feedback()
            scale = 2 * math.pi / 4096
            hold = (np.rint(raw / scale) + .25) * scale
            self._fast_reset_target_raw = None
            self._middle_thumb_command_pub.publish(JointState(position=hold.tolist()))
            self._centered_return_raw = None
            self.reset_object_aggressive()
            return False
        except Exception:
            self._centered_return_raw = None
            raise
        finally:
            self._monitor_reset_edge = False
            self._reset_edge_event = None

    def _centered_edge_recovery(self):
        watching = self._monitor_reset_edge
        if watching:
            self._check_reset_interrupt(True)
        self._monitor_reset_edge = False
        self._reset_edge_event = None
        self._centered_return_raw = None
        try:
            self.reset_object_aggressive()
        finally:
            self._reset_edge_event = None
            self._monitor_reset_edge = watching

    def _restore_centered_avoidance(self):
        saved = getattr(self, "_centered_return_raw", None)
        if saved is None:
            return
        self._log_action("方块复位(双指): 食指和无名指返回准备姿态")
        raw, _ = self._middle_thumb_joint_feedback()
        scale = 2 * math.pi / 4096
        ticks = np.rint(saved / scale)
        goal = ((ticks + .25) * scale - 3.14159)[self.real_to_sim_indices]
        self._middle_thumb_move(goal, raw, held_sim=ACTIVE_SIM, held_motors=ACTIVE_MOTORS)
        self._centered_return_raw = None

    def reset_object_centered_main(self):
        return self._run_centered_with_edge_monitor(self._reset_object_centered_main)

    def _reset_object_centered_main(self):
        """Keep the original edge recovery before the two-finger reset."""
        cube, raw, sim = self._middle_thumb_trial_start()
        limits = load_limits(rospy.get_param("/leaphand_node/joint_limits_file"))
        goal = np.clip(self.init_pose, self.leap_hw.leap_dof_lower, self.leap_hw.leap_dof_upper)
        if getattr(self, "_centered_return_raw", None) is None:
            self.disabled_fingers.clear()
            self._move_cube_avoiding(cube, raw, sim, goal, limits)
            self._centered_return_raw = None
        else:
            self._log_action("方块复位(双指): 连续复位，中指和拇指回到准备姿态，其他手指保持避让")
            self._move_cube_avoiding(cube, raw, sim, goal, limits, HELD_SIM, HELD_MOTORS)
        position = np.asarray(self.object_state_proxy().pose, dtype=float)
        if cube_in_reset_edge(position[0], position[1]):
            self._log_action("方块复位: 检测到边缘位置，将先执行额外恢复动作")
            self._centered_edge_recovery()
        self._reset_object_centered_test(hand_already_reset=True, keep_avoidance=True)

    def reset_object_centered_test(self, hand_already_reset=False, keep_avoidance=False, *, recover_edge=True):
        if not recover_edge:
            return self._reset_object_centered_test(hand_already_reset, keep_avoidance, recover_edge=False)
        return self._run_centered_with_edge_monitor(
            lambda: self._reset_object_centered_test(hand_already_reset, keep_avoidance))

    def _reset_object_centered_test(self, hand_already_reset=False, keep_avoidance=False, *, recover_edge=True):
        """Use the selected fixed neighbor poses and plan the two active fingers."""
        cube_pose, original_raw, original_sim = self._middle_thumb_trial_start()
        goal_xy = self._centered_goal_xy()
        reset_goal = np.clip(self.init_pose, self.leap_hw.leap_dof_lower, self.leap_hw.leap_dof_upper)
        limits = load_limits(rospy.get_param("/leaphand_node/joint_limits_file"))
        cached = getattr(self, "_full_flow_cached_middle", None)
        passive_reset_hand = cached is not None and cached["plan"].get("passive_reset_hand", False)
        retain_prepared_fingers = passive_reset_hand and cached.get("retain_prepared_fingers", False)
        if not passive_reset_hand:
            fixed_avoidance_pose(original_sim, self.leap_hw, limits)
        self._check_reset_interrupt(True)

        def plan_from(cube, raw, sim):
            self._log_action("方块复位(双指): 优先较近侧；顺时针偏转超过 5° 时只尝试 Y 侧")
            planning_cube_pose = list(cube)
            planning_cube_pose[2] = self.reset_cube_z
            extra = ({"ik_tolerance": .004} if getattr(self, "_full_flow_probe_middle", False) else {})
            yaw_adjust = (self._full_flow_adjust_for_cube(cube)
                          if extra and getattr(self, "_full_flow_reset_yaw_delta", None) is not None else None)
            if extra and yaw_adjust is not None:
                extra["yaw_adjust_rad"] = yaw_adjust
            plans = centered_plan(self.grasp_commander, planning_cube_pose, goal_xy, sim,
                                  self.leap_hw, raw, return_all=True,
                                  thumb_precontact_gap=self.thumb_precontact_gap_mm / 1000., **extra)
            self._check_reset_interrupt(True)
            if not plans:
                return None
            if isinstance(plans, dict):
                plans = [plans]
            if getattr(self, "_full_flow_probe_middle", False):
                plans = sorted(plans, key=lambda item: item["max_ik_error_mm"])
            avoidance = self._cube_avoidance_planner(cube, raw, limits)
            for plan in plans:
                path = avoidance.plan(sim, plan["q"][0], HELD_SIM, HELD_MOTORS)
                if path is not None:
                    return dict(plan, approach_path=path)
            raise CubeAvoidanceUnavailable("中指和拇指到预接触点未找到避开方块的路径")

        predicted_raw = None
        preflight = None
        if not recover_edge:
            def quantized_raw(goal, raw, held_motors):
                command = middle_thumb_raw_target(goal, self.leap_hw, raw, held_motors)
                return np.trunc(command / RAD_PER_TICK) * RAD_PER_TICK

            retaining_avoidance = (not passive_reset_hand and
                                   getattr(self, "_centered_return_raw", None) is not None)
            predicted_raw = original_raw
            if not hand_already_reset:
                held_motors = HELD_MOTORS if retaining_avoidance or retain_prepared_fingers else ()
                predicted_raw = quantized_raw(reset_goal, original_raw, held_motors)
            if not retaining_avoidance and not passive_reset_hand:
                predicted_sim = (predicted_raw - 3.14159)[self.real_to_sim_indices]
                fixed_goal = fixed_avoidance_pose(predicted_sim, self.leap_hw, limits)
                predicted_raw = quantized_raw(fixed_goal, predicted_raw, ACTIVE_MOTORS)
            predicted_sim = (predicted_raw - 3.14159)[self.real_to_sim_indices]
            if cached is not None:
                self._full_flow_validate_cached_start(cached, cube_pose, original_raw, goal_xy)
                preflight = cached["plan"]
            else:
                preflight = plan_from(cube_pose, predicted_raw, predicted_sim)
            if not preflight:
                raise CenteredPlanUnreachable("中指和拇指未找到合格的夹持路径")
            if getattr(self, "_full_flow_probe_middle", False):
                return {"plan": preflight, "cube": np.asarray(cube_pose, dtype=float).copy(),
                        "raw": original_raw.copy(), "goal_xy": np.asarray(goal_xy).copy()}

        self.disabled_fingers.clear()
        preparation_check = ({"extra_clear": self._full_flow_four_preparation_clear}
                             if passive_reset_hand else {})
        retained_reset_raw = None
        approach_start_override = None
        if hand_already_reset:
            self._log_action("方块复位(双指): 步骤 1/6，手部已回到 reset_hand 准备姿态")
        elif passive_reset_hand:
            self._centered_return_raw = None
            if retain_prepared_fingers:
                self._log_action("方块复位(双指): 保持已到达的 reset_hand 指姿，重新准备中指和拇指")
                self._move_cube_avoiding(cube_pose, original_raw, original_sim, reset_goal, limits,
                                         HELD_SIM, HELD_MOTORS, **preparation_check)
            else:
                self._log_action("方块复位(双指): 手部回到 reset_hand，食指和无名指保持该姿态")
                confirm_first_command = getattr(self, "_confirm_reset_start", False)
                skipped = self._move_cube_avoiding(
                    cube_pose, original_raw, original_sim, reset_goal, limits,
                    skip_known_reset=cached is not None, **preparation_check)
                if skipped:
                    retained_reset_raw = self._fast_reset_target_raw.copy()
                    # No command was sent yet; repeat the vision gate at the
                    # first actual approach command, after feedback rechecks.
                    if confirm_first_command:
                        self._confirm_reset_start = True
        elif getattr(self, "_centered_return_raw", None) is not None:
            self._log_action("方块复位(双指): 连续复位，中指和拇指回到准备姿态，其他手指保持避让")
            self._move_cube_avoiding(cube_pose, original_raw, original_sim, reset_goal, limits,
                                     HELD_SIM, HELD_MOTORS, **preparation_check)
        else:
            self._log_action("方块复位(双指): 步骤 1/6，手部回到 reset_hand 准备姿态")
            self._move_cube_avoiding(cube_pose, original_raw, original_sim, reset_goal, limits,
                                     **preparation_check)
        reset_raw, reset_sim = self._middle_thumb_joint_feedback()
        attempt = 0
        while True:
            if passive_reset_hand:
                self._log_action("方块复位(双指): 食指和无名指保持 reset_hand 姿态")
            elif getattr(self, "_centered_return_raw", None) is None:
                fixed_goal = fixed_avoidance_pose(reset_sim, self.leap_hw, limits)
                self._log_action("方块复位(双指): 食指和无名指移动到固定避让姿态")
                self._move_cube_avoiding(cube_pose, reset_raw, reset_sim, fixed_goal, limits,
                                         ACTIVE_SIM, ACTIVE_MOTORS, **preparation_check)
                if getattr(self, "_full_flow_cached_middle", None) is not None:
                    # If the cube moved during preparation, the next planning
                    # attempt must keep the fingers at this completed pose.
                    self._centered_return_raw = reset_raw.copy()
            else:
                self._log_action("方块复位(双指): 食指和无名指保持避让姿态")
            if cached is not None:
                cached["preparation_complete"] = True
            cube_pose, start_raw, start_sim = self._middle_thumb_trial_start()
            if retained_reset_raw is not None:
                target_deg = np.rad2deg(retained_reset_raw - math.pi)
                if not self._fast_preparation_ready(target_deg, tolerance_deg=2.0):
                    self._log_action("方块复位(双指): 准备姿态变化，重新执行准备过渡")
                    retained_reset_raw = None
                    if cached is not None:
                        cached.pop("preparation_complete", None)
                    self._move_cube_avoiding(cube_pose, start_raw, start_sim, reset_goal, limits,
                                             **preparation_check)
                    reset_raw, reset_sim = self._middle_thumb_joint_feedback()
                    continue
            if getattr(self, "_full_flow_cached_middle", None) is not None:
                self._full_flow_validate_middle_after(self._full_flow_cached_middle, cube_pose,
                                                      start_raw, start_sim, limits)
                if retained_reset_raw is not None:
                    # The previous reset command is still active. Check both the
                    # measured posture and that commanded posture before keeping
                    # passive motor targets through the approach.
                    command_sim = (retained_reset_raw - 3.14159)[self.real_to_sim_indices]
                    avoidance = self._cube_avoidance_planner(cube_pose, start_raw, limits)
                    if not avoidance.segment_clear(start_sim, command_sim, (),
                                                   extra_clear=self._full_flow_four_preparation_clear):
                        raise CubeAvoidanceUnavailable("实测姿态到保持目标未通过避碰检查")
                    held_raw = start_raw.copy()
                    held_raw[HELD_MOTORS] = retained_reset_raw[HELD_MOTORS]
                    held_sim = (held_raw - 3.14159)[self.real_to_sim_indices]
                    self._full_flow_validate_middle_after(self._full_flow_cached_middle, cube_pose,
                                                          held_raw, held_sim, limits)
                    start_raw, start_sim = held_raw, held_sim
                    approach_start_override = command_sim
                plan = preflight
            else:
                plan = plan_from(cube_pose, start_raw, start_sim)
            if plan:
                break
            if not recover_edge:
                raise CenteredPlanUnreachable("准备到位后的实测关节位置无法生成合格的夹持路径")
            attempt += 1
            self._log_action("方块复位(双指): 规划失败，执行第 %d 次边缘恢复后重新规划", attempt)
            self._centered_edge_recovery()
            cube_pose, reset_raw, reset_sim = self._middle_thumb_trial_start()
        self._log_action("方块复位(双指): 目标 Z 轴角 %.1f° → %.1f°",
                         plan["yaw_start_deg"], plan["yaw_target_deg"])
        self._log_action("方块复位(双指): 两面中心已规划，最大模型误差 %.2f mm", plan["max_ik_error_mm"])
        self._log_action("方块复位(双指): 拇指接触前总偏移 %.1f mm", self.thumb_precontact_gap_mm)
        self._log_action("方块复位(双指): 拇指接近世界坐标 %s 一侧", plan.get("thumb_side_world", "未知"))
        points = plan["q"]
        self._log_action("方块复位(双指): 步骤 2/6，手指到达方块两侧")
        avoidance = self._cube_avoidance_planner(cube_pose, start_raw, limits)
        self._execute_cube_avoidance_path(avoidance, plan["approach_path"], start_raw,
                                          held_sim=HELD_SIM, held_motors=HELD_MOTORS,
                                          extra_clear=self._full_flow_four_clear if passive_reset_hand else None,
                                          start_sim_override=approach_start_override)
        cached = getattr(self, "_full_flow_cached_middle", None)
        check_precontact = getattr(self, "_full_flow_check_precontact", None)
        if cached is not None and check_precontact is not None:
            check_precontact(cached)

        def move_checked(goal, raw, *, total_time=None, returning=False, **motion_options):
            def validate(current, iterations):
                target = np.asarray(goal, dtype=float).copy()
                target[HELD_SIM] = current[HELD_SIM]
                self._full_flow_check_four_motion(avoidance, current, target,
                                                  HELD_MOTORS, iterations)

            self._middle_thumb_move(goal, raw, returning=returning, total_time=total_time,
                                    held_sim=HELD_SIM, held_motors=HELD_MOTORS,
                                    validate_start=validate, **motion_options)

        self._log_action("方块复位(双指): 步骤 3/6，手指靠近面中心")
        if passive_reset_hand:
            move_checked(points[1], start_raw)
        else:
            self._middle_thumb_move(points[1], start_raw)
        self._log_action("方块复位(双指): 步骤 4/6，双指调整方块位置和 Z 轴角度")
        for index, target in enumerate(points[2:6]):
            motion_options = dict(start_sim_override=None if index == 0 else points[index + 1],
                                  wait_at_end=index == 3, continue_tracking=index > 0)
            if passive_reset_hand:
                move_checked(target, start_raw, total_time=self.smooth_move_time / 4., **motion_options)
            else:
                self._middle_thumb_move(target, start_raw, total_time=self.smooth_move_time / 4.,
                                        **motion_options)
        self._log_action("方块复位(双指): 步骤 5/6，手指张开")
        if passive_reset_hand:
            move_checked(points[6], start_raw)
        else:
            self._middle_thumb_move(points[6], start_raw)
        self._log_action("方块复位(双指): 步骤 6/6，手指返回准备姿态")
        if cached is not None:
            self._execute_middle_return(start_sim, start_raw, limits, passive_reset_hand)
        elif passive_reset_hand:
            move_checked(start_sim, start_raw, returning=True)
        else:
            self._middle_thumb_move(start_sim, start_raw, returning=True)
        if not passive_reset_hand and getattr(self, "_centered_return_raw", None) is None:
            self._centered_return_raw = reset_raw.copy()
        if keep_avoidance:
            self._log_action("方块复位(双指): 食指和无名指保持当前位置，等待下一步")
        else:
            self._restore_centered_avoidance()
        self._report_centered_end(plan, goal_xy)

    def _report_centered_end(self, plan, goal_xy):
        try:
            observed = rospy.wait_for_message("/object_transform", TransformStamped, timeout=1.5)
            age = (rospy.Time.now() - observed.header.stamp).to_sec()
            if observed.header.frame_id.lstrip("/") != "world" or not -.1 <= age <= .5:
                raise ValueError("方块位姿坐标系或时间无效")
            rotation = observed.transform.rotation
            yaw = get_euler_from_quat(get_z_up_quat([rotation.x, rotation.y, rotation.z, rotation.w]))[2]
            error = math.degrees(math.atan2(math.sin(yaw - math.radians(plan["yaw_target_deg"])),
                                            math.cos(yaw - math.radians(plan["yaw_target_deg"]))))
            pos = observed.transform.translation
            xy_error = math.hypot(pos.x - goal_xy[0], pos.y - goal_xy[1]) * 1000
            self._log_action("方块复位(双指): 结束位置=(%.1f, %.1f) mm，位置偏差=%.1f mm，"
                             "Z 轴角=%.1f°，目标=%.1f°，角度偏差=%.1f°",
                             pos.x * 1000, pos.y * 1000, xy_error,
                             math.degrees(yaw), plan["yaw_target_deg"], error)
        except (rospy.ROSException, ValueError) as exc:
            self._log_action("方块复位(双指): 动作已结束；方块不可见，无法确认最终位置和角度")
            rospy.logwarn("动作结束后没有可靠方块位姿: %s", exc)

    def _post_reset_cube_xy(self):
        """Wait for a fresh observation after the reset, without moving the hand."""
        after = rospy.Time.now().to_sec()
        self._log_action("方块复位(双指): 等待相机检查方块位置")
        while True:
            self._check_reset_interrupt(True)
            try:
                msg = rospy.wait_for_message("/object_transform", TransformStamped, timeout=.5)
            except rospy.ROSException:
                rospy.logwarn_throttle(5., "等待相机重新识别方块后检查位置")
                continue
            stamp = msg.header.stamp.to_sec()
            age = (rospy.Time.now() - msg.header.stamp).to_sec()
            p = msg.transform.translation
            if (msg.header.frame_id.lstrip("/") == "world" and stamp >= after and
                    -.1 <= age <= .5 and np.isfinite([p.x, p.y]).all()):
                return np.array([p.x, p.y], dtype=float)

    def _fixed_flip_wait_until(self, deadline):
        while True:
            self._check_reset_interrupt(True)
            self.reset_feedback.snapshot()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(.05, remaining))

    def _run_fixed_flip(self, initial_ticks, frames):
        """Replay the same 16-motor ticks through the existing guarded driver."""
        if self._middle_thumb_command_pub.get_num_connections() < 1:
            raise ResetTrackingError("固定翻转无法连接电机驱动")
        scale = 2 * math.pi / 4096
        initial_ticks = np.asarray(initial_ticks, dtype=float)
        initial = (initial_ticks + .25) * scale
        target_deg = np.rad2deg(initial_ticks * scale - math.pi)
        sequence = self.reset_feedback.snapshot()[0]
        self._log_action("固定翻转: 手指移动到轨迹起始姿态")
        self._fast_reset_target_raw = None
        self._middle_thumb_command_pub.publish(JointState(position=initial.tolist()))
        deadline = time.monotonic() + 10.
        stable_since = None
        last_sequence = sequence
        last_error = None
        while True:
            self._check_reset_interrupt(True)
            sequence, received, actual = self.reset_feedback.snapshot()
            if sequence > last_sequence:
                last_sequence = sequence
                last_error = np.abs(target_deg - actual)
                if np.max(last_error) <= self.reset_feedback.tolerance_deg:
                    if stable_since is None:
                        stable_since = received
                    elif received - stable_since >= self.reset_feedback.stable_time:
                        break
                else:
                    stable_since = None
            if time.monotonic() >= deadline:
                detail = "没有新反馈" if last_error is None else "最大偏差 {:.1f}°".format(np.max(last_error))
                raise ResetTrackingError("固定翻转起始姿态未到位（{}）".format(detail))
            time.sleep(.05)

        self._log_action("策略运行: FIXED_FLIP，开始按原时间发送固定翻转轨迹")
        begin = time.monotonic()
        for timestamp, ticks in frames:
            self._fixed_flip_wait_until(begin + timestamp)
            command = (np.asarray(ticks, dtype=float) + .25) * scale
            self._middle_thumb_command_pub.publish(JointState(position=command.tolist()))
        self._log_action("固定翻转: 轨迹已发送，保持末端姿态")
        final = (np.asarray(frames[-1][1], dtype=float) + .25) * scale
        end = time.monotonic() + 2.05
        while time.monotonic() < end:
            self._check_reset_interrupt(True)
            self.reset_feedback.snapshot()
            self._middle_thumb_command_pub.publish(JointState(position=final.tolist()))
            self._fixed_flip_wait_until(min(end, time.monotonic() + .05))

    def reset_centered_then_fixed_flip(self):
        """Repeat centered resets until XY is within 7.5 mm, then flip once."""
        try:
            limits = load_limits(rospy.get_param("/leaphand_node/joint_limits_file"))
            initial, frames = load_fixed_flip(DEFAULT_TRAJECTORY, limits)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise CenteredPlanUnreachable("固定翻转轨迹无法使用：{}".format(exc))

        target = np.asarray(self.object_center_pose[:2], dtype=float)
        if target.shape != (2,) or not np.isfinite(target).all():
            raise CenteredPlanUnreachable("检查点坐标无效")
        count = 0
        while True:
            self._check_reset_interrupt(True)
            count += 1
            self._log_action("方块复位(双指): 开始第 %d 次调整", count)
            self.reset_object_centered_test(keep_avoidance=True)
            xy = self._post_reset_cube_xy()
            error = float(np.linalg.norm(xy - target))
            self._log_action("方块复位(双指): 检查点距离 %.1f mm，容差 7.5 mm", error * 1000.)
            if error <= CENTERED_FLIP_TOLERANCE_M:
                break
            self._log_action("方块复位(双指): 尚未进入容差，继续调整")
        self._log_action("方块复位(双指): 已进入容差，准备执行固定翻转")
        self._restore_centered_avoidance()
        self._run_fixed_flip(initial, frames)
        self._log_action("固定翻转: 已完成，正在执行 reset_hand")
        self.reset_hand()

    def reset_object_aggressive(self):
        """reset the object aggressively with thumb and finger3"""
        # _finger_up_pos = np.array([-0.34508689,  0.15192281, -0.41258202,  0.15805872,
        #                            1.27939877, 1.57545698,  0.19180612,  0.01539837,
        #                            -0.34508689,  0.1733986 , -0.42025195,  0.18106826,
        #                            1.10759299, -0.02755298,  0.15345682, 0.11970909])
        # _finger_reach_out_pos = np.array([-0.34508689,  0.15959273, -0.41258202,  0.15499075,
        #                                   0.51087436, 1.87611711,  1.58772878,  0.88976751,
        #                                   -0.34508689,  0.1733986 , -0.42025195,  0.18106826,
        #                                   1.36376755,  0.89590345,  0.84528221, 1.03549559])
        # _finger_back_pos = np.array([-0.34508689,  0.17646657, -0.41258202,  0.15499075,
        #                              -0.378834634,  1.59233081,  1.89452486,  1.09225307,
        #                              -0.34508689,  0.1733986 , -0.42025195,  0.18106826,
        #                              0.949592993,  1.01095186,  1.35763158,  0.978738621])
        self._log_action("边缘恢复: 手部先回到准备姿态")
        self.reset_hand()
        # _finger_up_pos[0:4] = current_position[0:4].copy(); _finger_up_pos[8:12] = current_position[8:12].copy()
        # _finger_reach_out_pos[0:4] = current_position[0:4].copy(); _finger_reach_out_pos[8:12] = current_position[8:12].copy()
        # _finger_back_pos[0:4] = current_position[0:4].copy(); _finger_back_pos[8:12] = current_position[8:12].copy()
        self._log_action("边缘恢复: 发送抬起手指姿态")
        self.smooth_move_hand_to_pose(
            self.reset_finger_up_pos, total_time=self.smooth_move_time, check_feedback=True
        )
        self._log_action("边缘恢复: 发送手指伸出姿态")
        self.smooth_move_hand_to_pose(
            self.reset_finger_reach_out_pos, total_time=self.smooth_move_time, check_feedback=True
        )
        self._log_action("边缘恢复: 发送手指收回姿态")
        self.smooth_move_hand_to_pose(
            self.reset_finger_back_pos, total_time=self.smooth_move_time, check_feedback=True
        )
        self._log_action("边缘恢复: 手部回到准备姿态")
        self.reset_hand()

    def grasp_object(self):
        if self.current_policy_name == "ROT_CCW":
            self.grasp_commander.set_fingertip_height_bias(0.015)
        elif self.current_policy_name == "ROT_CW":
            self.grasp_commander.set_fingertip_height_bias(0.015)
        else:
            self.grasp_commander.reset_fingertip_height_bias()
        curr_object_state = np.array(self.object_state_proxy().pose)
        self._log_action("抓取准备(%s): 方块中心=(%.1f,%.1f,%.1f)mm，正在计算指尖姿态",
                         self.current_policy_name, *(curr_object_state[0:3] * 1000))
        self.grasp_commander.set_fake_cube_transform_from_pos_quat(pos=curr_object_state[0:3], quat=curr_object_state[3:7])
        self.grasp_pose = self.grasp_commander.solve_hand_grasp_IK(use_saved_ftip_pos=False)
        self._log_action("抓取准备(%s): 正在发送抓取姿态", self.current_policy_name)
        flip_grasp = self.current_policy_name in ("FLIP_OUT", "FLIP_IN")
        previous_recorder = getattr(self, "_reset_tracking_recorder", None)
        recorder = None
        if flip_grasp:
            recorder = self._create_tracking_recorder(self.current_policy_name + "_GRASP", "~record_flip_tracking")
            self._reset_tracking_recorder = recorder
        try:
            self.smooth_move_hand_to_pose(self.grasp_pose, total_time=self.smooth_move_time,
                                         wait_for_grasp=flip_grasp)
        finally:
            if flip_grasp:
                self._reset_tracking_recorder = previous_recorder
                if recorder is not None:
                    try:
                        recorder.close()
                    except Exception as exc:
                        rospy.logwarn("关闭抓取跟踪记录失败: %s", exc)


    # ----------------------------------------

    ## RL APIs
    # ----------------------------------------

    def forward_network(self, obs):
        return self.current_player.get_action(obs, True)

    def _create_tracking_recorder(self, policy_name, enabled_param):
        if not rospy.get_param(enabled_param, True):
            return None

        def tracking_warning(message):
            rospy.logwarn("%s", message)
            try:
                self.action_detail_pub.publish(message)
            except rospy.ROSException:
                pass

        try:
            directory = os.path.expanduser(rospy.get_param(
                "~flip_tracking_dir", "~/inhand_ws/logs/flip_tracking"))
            recorder = FlipTrackingRecorder(directory, policy_name, tracking_warning,
                                            lambda message: rospy.loginfo("%s", message))
            rospy.loginfo("正在记录动作跟踪误差: %s", recorder.path)
            return recorder
        except Exception as exc:
            rospy.logwarn("无法创建动作跟踪记录: %s", exc)
            return None

    def deploy_current_policy(self):
        if self.current_policy_name in ("FLIP_OUT", "FLIP_IN"):
            recording_param = "~record_flip_tracking"
        elif self.current_policy_name in ("ROT_CW", "ROT_CCW"):
            recording_param = "~record_rotation_tracking"
        else:
            recording_param = None
        recorder = (self._create_tracking_recorder(self.current_policy_name, recording_param)
                    if recording_param else None)
        rotation = self.current_policy_name in ("ROT_CW", "ROT_CCW")
        try:
            if rotation:
                self._set_rotation_height_guard(True)
            self._deploy_current_policy(recorder)
        finally:
            try:
                if rotation:
                    try:
                        self._set_rotation_height_guard(False)
                    except Exception as exc:
                        rospy.logerr("无法关闭旋转高度保护，尝试释放扭矩: %s", exc)
                        success, detail = self._request_guard_release()
                        if not success:
                            rospy.logerr("扭矩释放未确认: %s", detail)
                        raise
            finally:
                if recorder is not None:
                    try:
                        recorder.close()
                    except Exception as exc:
                        rospy.logwarn("关闭动作跟踪记录失败: %s", exc)

    def _deploy_current_policy(self, recorder=None):
        # hardware deployment buffer
        obs_buf = torch.from_numpy(np.zeros((1, 0)).astype(np.float32)).cuda()

        # get the very first observation
        obses, _ = self.leap_hw.poll_joint_position()
        obses = torch.from_numpy(obses.astype(np.float32)).cuda()
        prev_target = obses[None].clone()
        cur_obs_buf = unscale(obses, self.leap_dof_lower, self.leap_dof_upper)[None]

        if self.current_player_config["task"]["env"]["include_history"]:
            num_append_iters = 3
        else:
            num_append_iters = 1

        for i in range(num_append_iters):
            obs_buf = torch.cat([obs_buf, cur_obs_buf.clone()], dim=-1)

            if self.current_player_config["task"]["env"]["include_targets"]:
                obs_buf = torch.cat([obs_buf, prev_target.clone()], dim=-1)

            if self.current_player_config["task"]["env"]["include_obj_target"]:
                obs_buf = torch.cat([obs_buf, self.goal_rot.clone()], dim=-1)

            if "phase_period" in self.current_player_config["task"]["env"]:
                phase = torch.tensor([[0.0, 1.0]], device=self.device)
                obs_buf = torch.cat([obs_buf, phase], dim=-1)

        if "obs_mask" in self.current_player_config["task"]["env"]:
            obs_buf = obs_buf * torch.tensor(self.current_player_config["task"]["env"]["obs_mask"]).cuda()[None, :]

        obs_buf = obs_buf.float()

        counter = 0
        recording_failed = False
        last_rot_cw_command = None
        rot_cw_thumb_min_z_m = getattr(self, "rot_cw_thumb_min_z_m", None)

        if self.current_player.is_rnn:
            self.current_player.init_rnn()

        while True:
            counter += 1
            # obs = self.running_mean_std(obs_buf.clone()) # ! Need to check if this is implemented
            """Implement terminate condition here"""
            # if counter >= 200:
            #     break
            # cancel current motion
            if self._action_server.is_preempt_requested():
                self.preempt_cb()
                rospy.loginfo("Current goal is preempted")
                self._action_server.set_preempted()
                break
            # check hand control failure
            self.check_hand_control_failed()

            action = self.forward_network(obs_buf)
            action = torch.clamp(action, -1.0, 1.0)

            if "actions_mask" in self.current_player_config["task"]["env"]:
                action = action * torch.tensor(self.current_player_config["task"]["env"]["actions_mask"]).cuda()[None, :]

            target = prev_target + self.action_scale * action
            target = torch.clip(target, self.leap_dof_lower, self.leap_dof_upper)
            prev_target = target.clone()

            # interact with the hardware
            commands = target.cpu().numpy()[0]

            """Implement FlipStopDetection here"""
            if "FLIP" in self.current_policy_name and self.enable_stop_after_every_flip:
                # use finger2 motor target pose to stop flip
                should_stop_flip = self.flip_stop_detector.process_data_point(commands[8])
            else:
                should_stop_flip = False

            if should_stop_flip:
                rospy.sleep(self.control_stop_duration)

            command_sent = False
            if "disable_actions" not in self.current_player_config["task"]["env"]:
                if (self.current_policy_name == "ROT_CW" and
                        (self.rot_cw_tcp_lift_mm or rot_cw_thumb_min_z_m is not None)):
                    # Match the transfer package: correct only the outgoing
                    # command, keeping the network's target history unchanged.
                    try:
                        min_z = ({"finger_min_z_m": {"thumb": rot_cw_thumb_min_z_m}}
                                 if rot_cw_thumb_min_z_m is not None else {})
                        commands, lift_diagnostics = self.rot_cw_tcp_lifter.apply_sim_target(
                            commands, self.rot_cw_tcp_lift_mm / 1000.,
                            self.leap_hw.leap_dof_lower, self.leap_hw.leap_dof_upper,
                            self.sim_to_real_indices, self.real_to_sim_indices, **min_z)
                    except Exception as exc:
                        raise ResetTrackingError("顺时针指尖偏置计算失败：{}".format(exc)) from exc
                    if lift_diagnostics:
                        worst = max(lift_diagnostics, key=lambda item: np.linalg.norm(item["xyz_error_mm"]))
                        error = np.linalg.norm(worst["xyz_error_mm"])
                        if error > 1.:
                            rospy.logwarn_throttle(
                                2., "顺时针指尖偏置模型误差 %.2f mm (%s)，模型 Z 上移 %.2f mm",
                                error, worst["finger"], worst["achieved_lift_mm"])
                    if last_rot_cw_command is not None:
                        jump = np.rad2deg(np.max(np.abs(commands - last_rot_cw_command)))
                        if jump > 30.:
                            rospy.logwarn_throttle(2., "顺时针连续关节目标变化 %.1f°，请留意手部", jump)
                    if self._action_server.is_preempt_requested():
                        continue
                issued_time = time.monotonic()
                command_sent = self.leap_hw.command_joint_position(commands)
                if (command_sent and self.current_policy_name == "ROT_CW" and
                        (self.rot_cw_tcp_lift_mm or rot_cw_thumb_min_z_m is not None)):
                    last_rot_cw_command = commands.copy()

            self.control_rate.sleep()  # keep 20 Hz command

            # command_list.append(commands)
            # get o_{t+1}
            obses, _ = self.leap_hw.poll_joint_position()
            if recorder is not None and command_sent and not recording_failed:
                try:
                    # Reconstruct the exact normalized command the hardware
                    # controller publishes, then use the same driver mapping.
                    target_deg, feedback_deg = motor_tracking_degrees(
                        commands, obses, self.leap_hw, lhu.sim_ones_to_LEAPhand)
                    recorder.record(issued_time, time.monotonic(), time.time(), target_deg, feedback_deg)
                except Exception as exc:
                    recording_failed = True
                    rospy.logwarn("翻转跟踪数据记录失败: %s", exc)
            obses = torch.from_numpy(obses.astype(np.float32)).cuda()

            # obs_buf_list.append(obses.cpu().numpy().squeeze())
            cur_obs_buf = unscale(obses, self.leap_dof_lower, self.leap_dof_upper)[None]
            self.cur_obs_joint_angles = cur_obs_buf.clone()

            if self.current_player_config["task"]["env"]["include_history"]:
                obs_buf = obs_buf[:, self.num_obs_single:].clone()
            else:
                obs_buf = torch.zeros((1, 0), device=self.device)

            obs_buf = torch.cat([obs_buf, cur_obs_buf.clone()], dim=-1)

            if self.current_player_config["task"]["env"]["include_targets"]:
                obs_buf = torch.cat([obs_buf, target.clone()], dim=-1)

            if self.current_player_config["task"]["env"]["include_obj_target"]:
                obs_buf = torch.cat([obs_buf, self.goal_rot.clone()], dim=-1)

            if "phase_period" in self.current_player_config["task"]["env"]:
                omega = 2 * math.pi / self.current_player_config["task"]["env"]["phase_period"]
                phase_angle = (counter - 1) * omega / self.control_hz   # default hz: 20
                num_envs = obs_buf.shape[0]
                phase = torch.zeros((num_envs, 2), device=obs_buf.device)
                phase[:, 0] = math.sin(phase_angle)
                phase[:, 1] = math.cos(phase_angle)
                obs_buf = torch.cat([obs_buf, phase.clone()], dim=-1)

            if "obs_mask" in self.current_player_config["task"]["env"]:
                obs_buf = obs_buf * torch.tensor(self.current_player_config["task"]["env"]["obs_mask"]).cuda()[None, :]

            obs_buf = obs_buf.float()

    # ----------------------------------------

    ## Actionlib APIs
    # ----------------------------------------
    def _set_rotation_height_guard(self, enabled):
        response = self._rotation_height_guard_proxy(bool(enabled))
        if not response.success:
            raise RuntimeError("无法{}旋转高度保护: {}".format(
                "启用" if enabled else "关闭", response.message))
        self._rotation_height_guard_enabled = bool(enabled)

    def _shutdown_rotation_height_guard(self):
        if getattr(self, "_rotation_height_guard_enabled", False):
            try:
                self._set_rotation_height_guard(False)
            except Exception as exc:
                rospy.logerr("策略退出时无法关闭旋转高度保护: %s", exc)

    def _request_guard_release(self):
        """Bound the wait for an acknowledged torque-release request."""
        done = threading.Event()
        outcome = {}

        def request():
            try:
                response = self._guard_release_proxy()
                outcome["success"] = bool(response.success)
                outcome["message"] = response.message
            except Exception as exc:
                outcome["success"] = False
                outcome["message"] = str(exc)
            finally:
                done.set()

        threading.Thread(target=request, name="request_guard_release", daemon=True).start()
        if not done.wait(4.0):
            return False, "释放请求超时，请立即断电"
        if not outcome.get("success"):
            return False, "扭矩关闭未确认，请立即断电：{}".format(outcome.get("message", "无响应"))
        return True, outcome.get("message", "扭矩关闭已确认")

    def _abort_reset(self, error):
        self._centered_return_raw = None
        self._log_action("复位跟踪异常: %s；停止当前动作并尝试释放扭矩", error)
        success, detail = self._request_guard_release()
        self._log_action("复位扭矩释放: %s", detail)
        self._action_server.set_aborted(text="{}; {}".format(error, detail))
        if not success:
            rospy.logerr("扭矩释放未确认，请立即断电")

    def execute_cb(self, goal):
        self._reset_tracking_recorder = None
        try:
            if goal.policy_name.startswith("RESET"):
                self._reset_tracking_recorder = self._create_tracking_recorder(
                    goal.policy_name, "~record_reset_tracking")
            self._execute_cb(goal)
        except ResetActionPreempted:
            self._centered_return_raw = None
            rospy.loginfo("Current goal is preempted")
            if goal.policy_name in self.centered_trial_policies:
                success, detail = self._request_guard_release()
                self._log_action("双指测试取消：%s", detail)
                if not success:
                    rospy.logerr("扭矩释放未确认，请立即断电")
                self._action_server.set_preempted(text=detail)
            else:
                self._action_server.set_preempted()
        except CenteredPlanUnreachable as exc:
            self._log_action("双指面中心规划被拒绝：%s；电机保持当前状态", exc)
            self._action_server.set_aborted(text=self.plan_rejection_status_prefix + str(exc))
        except ResetTrackingError as exc:
            self._abort_reset(exc)
        except Exception as exc:
            rospy.logerr("Policy action failed: %s", exc)
            if goal.policy_name.startswith("RESET"):
                self._abort_reset("复位执行失败: {}".format(exc))
            else:
                self._action_server.set_aborted()
                if rospy.get_param("~require_guarded_hand", False):
                    rospy.signal_shutdown("policy action failed")
        finally:
            recorder = self._reset_tracking_recorder
            self._reset_tracking_recorder = None
            if recorder is not None:
                try:
                    recorder.close()
                except Exception as exc:
                    rospy.logwarn("关闭复位跟踪记录失败: %s", exc)

    def _execute_cb(self, goal):
        _requested_policy = "ROT_CW" if goal.policy_name == "ROT_CCW" else goal.policy_name
        if goal.policy_name == "ROT_CCW":
            self._log_action("旋转请求: 已将逆时针改为顺时针")
        rospy.loginfo(f"Receiving new action goal, preparing to execute policy {_requested_policy}")
        self._log_action("动作开始: %s - %s", _requested_policy,
                         POLICY_DESCRIPTIONS.get(_requested_policy, "未知动作"))

        _success = False
        self.current_policy_name = _requested_policy
        if _requested_policy not in ("RESET_OBJECT", "RESET_OBJECT_ROT", "RESET_OBJECT_FLIP",
                                     "RESET_OBJECT_CENTERED_TEST", "RESET_OBJECT_CENTERED_FIXED_FLIP",
                                     "RESET_HAND", "RESET_OBJECT_AGGRESSIVE"):
            self._restore_centered_avoidance()
        if _requested_policy == "RESET_HAND":
            self.set_run_model_based_policy()
            self.reset_hand()
            _success = True
        elif _requested_policy == "RESET_OBJECT_MIDDLE_THUMB_TEST":
            self.reset_object_middle_thumb_test()
            _success = True
        elif _requested_policy == "RESET_OBJECT_CENTERED_TEST":
            try:
                self.reset_object_centered_test(recover_edge=False)
            except CenteredPlanUnreachable:
                self._log_action("动作分支结束: %s，未完成试验", _requested_policy)
                raise
            _success = True
        elif _requested_policy == "RESET_OBJECT_CENTERED_FIXED_FLIP":
            self.reset_centered_then_fixed_flip()
            _success = True
        elif _requested_policy in ['RESET_OBJECT_TEST']:
            self.set_run_model_based_policy()
            self.reset_object(current_policy="NONE")
            _success = True
        elif _requested_policy in ["RESET_OBJECT", "RESET_OBJECT_ROT", "RESET_OBJECT_FLIP"]:
            self.reset_object_centered_main()
            _success = True
        elif _requested_policy == "RESET_OBJECT_AGGRESSIVE":
            self.set_run_model_based_policy()
            self.reset_object_aggressive()
            _success = True
        elif _requested_policy == "FLIP_OUT":
            try:
                limits = load_limits(rospy.get_param("/leaphand_node/joint_limits_file"))
                initial, frames = load_fixed_flip(DEFAULT_TRAJECTORY, limits)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise ResetTrackingError("固定翻转轨迹无法使用：{}".format(exc))
            self._run_fixed_flip(initial, frames)
            self._log_action("固定翻转: 已完成，正在执行 reset_hand")
            self.reset_hand()
            _success = True
        elif _requested_policy in ["ROT_CW", "FLIP_IN"]:
            self.set_run_rl_policy()
            self.switch_to_policy(_requested_policy)
            if "ROT" in _requested_policy:
                self.grasp_commander.set_fingertip_radius(self.rot_fingertip_radius)
                self.grasp_object()
                self.grasp_commander.reset_fingertip_radius()
            else:
                self.flip_stop_detector.clear_prev_value()
                self.grasp_commander.set_fingertip_radius(self.flip_fingertip_radius)
                self.grasp_object()
                self.grasp_commander.reset_fingertip_radius()
            self._log_action("策略运行: %s 抓取目标已发送，开始神经网络控制", _requested_policy)
            self.deploy_current_policy()
            _success = False
        else:
            raise NotImplementedError(f"Policy {_requested_policy} is not implemented!")
    
        if _success:
            self._log_action("动作分支结束: %s，正在报告动作结果", _requested_policy)
            self._action_server.set_succeeded(self._action_result)

    def preempt_cb(self):
        if getattr(self, "_rotation_height_guard_enabled", False):
            self._set_rotation_height_guard(False)
        self.reset_hand(enable_preempt=False)


    ## Test APIs
    # ----------------------------------------

    def test_deploy(self):
        # pdb.set_trace()
        # self.reset_hand()

        # curr_object_state = self.object_state_proxy().pose
        # self.grasp_commander.set_cube_transform_from_pos_quat(pos=curr_object_state[0:3], quat=curr_object_state[3:7])
        # self.grasp_pose = self.grasp_commander.solve_hand_grasp_IK()

        # current_position = self.leap_hw.poll_joint_position()[0]
        # print(f"Hand will move {self.grasp_pose - current_position} in joint space!")

        # pdb.set_trace()
        # self.move_hand_to_pose(start_position=current_position, goal_position=self.grasp_pose, total_time=2.0)
        # pdb.set_trace()

        # self.grasp_commander.set_cube_transform_from_pos_quat(pos=curr_object_state[0:3]+np.array([-0.025, 0.0, 0.0]), quat=curr_object_state[3:7])
        # self.grasp_pose = self.grasp_commander.solve_hand_grasp_IK()
        # current_position = self.leap_hw.poll_joint_position()[0]
        # self.move_hand_to_pose(start_position=current_position, goal_position=self.grasp_pose, total_time=2.0)
        # pdb.set_trace()

        while not rospy.is_shutdown():
            # pdb.set_trace()
            # self.reset_object()
            self.leap_hw.poll_joint_position()
            self.check_hand_control_failed()
            self.control_rate.sleep()

    # ----------------------------------------
    

if __name__ == "__main__":
    player = MultiHardwarePlayer()
    # player.test_deploy()
    rospy.spin()
    
