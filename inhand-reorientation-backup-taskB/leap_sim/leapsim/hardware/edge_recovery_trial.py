#!/usr/bin/env python3
"""Run one fixed edge-recovery motion per Enter through the guarded hand driver."""
import argparse
from pathlib import Path
import sys

import rospy

import agent_hw
from worldx_reset_trial import check_trial_conflicts, run_trial


ACTION = "/edge_recovery_trial/run_policy"
POLICY = "RESET_OBJECT_AGGRESSIVE"


class EdgeRecoveryTrialPlayer(agent_hw.MultiHardwarePlayer):
    node_name = "edge_recovery_trial_agent"
    centered_trial_policies = agent_hw.CENTERED_TRIAL_POLICIES + (POLICY,)
    load_policy_checkpoints = False

    def initialize_hardware(self):
        rospy.set_param("~require_guarded_hand", True)
        if not rospy.has_param("~reset_settle_timeout"):
            rospy.set_param("~reset_settle_timeout", 3.)
        super().initialize_hardware()

    def start_action_server(self):
        self.action_name = ACTION
        super().start_action_server()

    def execute_cb(self, goal):
        if goal.policy_name != POLICY:
            self._action_server.set_aborted(text="本测试只接受单次边缘恢复")
            return
        super().execute_cb(goal)

    def _log_cube_xy(self, stage):
        latest = self._reset_cube_sample
        if latest is not None and -.1 <= rospy.get_time() - latest[2] <= .5:
            self._log_action("边缘测试: %s方块 world X/Y=(%.1f, %.1f) mm",
                             stage, latest[0] * 1000., latest[1] * 1000.)
        else:
            self._log_action("边缘测试: %s未收到新的方块位姿", stage)

    def reset_object_aggressive(self):
        self._log_cube_xy("动作前")
        try:
            super().reset_object_aggressive()
        finally:
            self._log_cube_xy("动作后")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(rospy.myargv()[1:])
    check_trial_conflicts()
    path = rospy.get_param("/leaphand_node/motor_session_dir", "")
    if not path or not Path(path).is_dir():
        raise RuntimeError("守护节点未启用电机日志记录，请检查 guarded_hand_trial.launch")
    player = EdgeRecoveryTrialPlayer()
    run_trial(ACTION, POLICY, "edge", (
        "按回车执行一遍固定边缘恢复，方块位置用于观察和记录。",
    ), show_edge_recovery=True)
    return player


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, rospy.ROSException) as exc:
        print("无法启动边缘恢复测试：{}".format(exc), file=sys.stderr)
        sys.exit(1)
