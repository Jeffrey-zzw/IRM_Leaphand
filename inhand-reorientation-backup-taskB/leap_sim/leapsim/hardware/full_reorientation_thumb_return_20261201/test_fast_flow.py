import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import Mock, patch
import numpy as np

folder = Path(__file__).resolve().parent
sys.path[:0] = [str(folder), str(folder.parent)]
import agent_hw as fast
import full_reorientation_flow as flow

class Guard:
    def __init__(self):
        self.actual = np.zeros(16)
        self.tolerance_deg = 8.
        self.sequence = 0
        self.waits = []
        self.begins = 0
        self.follow = True
    def snapshot(self):
        self.sequence += 1
        return self.sequence, 0., self.actual.copy()
    def begin_motion(self):
        self.begins += 1
    def check_motion(self, target):
        assert np.isfinite(target).all()
    def wait_until_reached(self, target, sequence, interrupt):
        self.waits.append(np.array(target))
        self.actual = np.array(target)
        interrupt()

class Publisher:
    def __init__(self, guard):
        self.guard, self.sent = guard, []
    def publish(self, msg):
        self.sent.append(np.array(msg.position))
        if self.guard.follow:
            self.guard.actual = np.rad2deg(self.sent[-1] - np.pi)

class FastFlowTests(TestCase):
    def player(self):
        p = object.__new__(fast.MultiHardwarePlayer)
        p.control_hz, p.smooth_move_time = 20, 1.5
        p.real_to_sim_indices = list(range(16))
        p.reset_feedback = Guard()
        p._middle_thumb_command_pub = Publisher(p.reset_feedback)
        p._check_reset_interrupt = Mock()
        p._log_action = Mock()
        p._reset_tracking_recorder = None
        lower, upper = fast.lhu.LEAPsim_limits()
        p.leap_hw = SimpleNamespace(leap_dof_lower=np.asarray(lower), leap_dof_upper=np.asarray(upper),
            sim_to_real=lambda x: x, leap_position=lambda: SimpleNamespace(position=(np.deg2rad(p.reset_feedback.actual) + np.pi)))
        p._full_flow_motion_duration = lambda a, b: flow.FullFlowPlayer._full_flow_motion_duration(p, a, b)
        return p

    @patch.object(fast.time, 'sleep', lambda _: None)
    def test_four_waypoints_are_continuous_and_only_final_settles(self):
        p = self.player()
        start = np.full(16, np.pi)
        points = [np.zeros(16) for _ in range(7)]
        for i in range(1, 7):
            points[i][0] = .03 * i
        for i, goal in enumerate(points[2:6]):
            p._middle_thumb_move(goal, start, held_sim=(), held_motors=(),
                start_sim_override=None if i == 0 else points[i + 1],
                wait_at_end=i == 3, continue_tracking=i > 0)
        self.assertEqual(p.reset_feedback.begins, 1)
        self.assertEqual(len(p.reset_feedback.waits), 1)
        sent = np.array(p._middle_thumb_command_pub.sent)
        self.assertLessEqual(np.max(np.abs(np.diff(sent, axis=0))) * 180 / np.pi, 3.0)
        for waypoint in points[2:6]:
            target = fast.middle_thumb_raw_target(waypoint, p.leap_hw, start, ())
            self.assertTrue(np.any(np.max(np.abs(sent - target), axis=1) < 1e-9))

    @patch.object(fast.time, 'sleep', lambda _: None)
    def test_lagging_motor_still_waits_at_intermediate_waypoint(self):
        p = self.player()
        p.reset_feedback.follow = False
        start = np.full(16, np.pi)
        first = np.zeros(16); first[0] = .2
        p._middle_thumb_move(first, start, held_sim=(), held_motors=(), wait_at_end=False)
        self.assertEqual(len(p.reset_feedback.waits), 1)
        second = np.zeros(16); second[0] = .25
        p._middle_thumb_move(second, start, held_sim=(), held_motors=(),
                             start_sim_override=first, continue_tracking=True)
        self.assertEqual(len(p.reset_feedback.waits), 2)
        self.assertEqual(p.reset_feedback.begins, 1)

    @patch.object(fast.time, 'sleep', lambda _: None)
    def test_close_prepare_skips_but_distant_or_unstable_does_not(self):
        p = self.player()
        self.assertTrue(p._fast_preparation_ready(np.zeros(16)))
        self.assertFalse(p._fast_preparation_ready(np.full(16, 1.01)))
        samples = iter([(1, 0., np.zeros(16)), (2, 0., np.full(16, .3))])
        p.reset_feedback.snapshot = lambda: next(samples)
        self.assertFalse(p._fast_preparation_ready(np.zeros(16)))

    @patch.object(fast.time, 'sleep', lambda _: None)
    def test_skipped_preparation_still_checks_collision(self):
        p = self.player()
        start = np.full(16, np.pi)
        reject = Mock(side_effect=fast.ResetTrackingError('collision'))
        with self.assertRaises(fast.ResetTrackingError):
            p._middle_thumb_move(np.zeros(16), start, held_sim=(), held_motors=(),
                                  validate_start=reject, skip_if_ready=True)
        self.assertFalse(p._middle_thumb_command_pub.sent)
        reject.assert_called_once()
        p._middle_thumb_move(np.zeros(16), start, held_sim=(), held_motors=(),
                              validate_start=Mock(), skip_if_ready=True)
        self.assertEqual(len(p._middle_thumb_command_pub.sent), 1)
        self.assertFalse(p.reset_feedback.waits)

    def prepared_middle_player(self):
        p = self.player()
        order = [1, 0, 2, 3, 12, 13, 14, 15, 5, 4, 6, 7, 9, 8, 10, 11]
        inverse = [1, 0, 2, 3, 9, 8, 10, 11, 13, 12, 14, 15, 4, 5, 6, 7]
        lower, upper = fast.lhu.LEAPsim_limits()
        p.real_to_sim_indices = order
        p.leap_hw.leap_dof_lower = np.asarray(lower)[order]
        p.leap_hw.leap_dof_upper = np.asarray(upper)[order]
        p.leap_hw.sim_to_real = lambda q: q[inverse]
        p.init_pose = np.zeros(16)
        p._remember_reset_hand_target()
        reset_raw = p._fast_reset_target_raw.copy()
        p.reset_feedback.actual = np.rad2deg(reset_raw - np.pi)
        p.reset_feedback.actual[[1, 5, 9, 12]] -= 1.3
        cube = np.array([-.055, .03, .089, 0., 0., 0., 1.])

        def feedback():
            raw = np.deg2rad(p.reset_feedback.actual) + np.pi
            return raw, (raw - 3.14159)[order]

        p._middle_thumb_joint_feedback = feedback
        p._middle_thumb_trial_start = lambda: (cube.copy(), *feedback())
        p._centered_goal_xy = lambda: np.array([-.049, .03])
        p._centered_return_raw = None
        p.disabled_fingers = set()
        p.thumb_precontact_gap_mm = 17.5
        p.reset_cube_z = .089
        start = (reset_raw - 3.14159)[order]
        approach = start.copy()
        approach[fast.ACTIVE_SIM] += .04
        plan = {'q': [approach.copy() for _ in range(7)], 'approach_path': [approach],
                'yaw_start_deg': 0., 'yaw_target_deg': 0., 'max_ik_error_mm': 0.,
                'thumb_side_world': '-X', 'passive_reset_hand': True}
        p._full_flow_cached_middle = {'kind': 'four', 'plan': plan}
        p._full_flow_validate_cached_start = Mock()
        p._full_flow_validate_middle_after = Mock()
        p._full_flow_four_clear = Mock(return_value=True)
        p._full_flow_four_preparation_clear = Mock(return_value=True)
        p._full_flow_check_four_motion = Mock()
        p._report_centered_end = Mock()
        # The inherited preparation tests focus on the earlier phases; the
        # return-specific checks are covered in test_thumb_return.py.
        def previous_return(goal, raw, limits, passive):
            avoidance = p._cube_avoidance_planner(None, raw, limits)
            def validate(current, iterations):
                target = np.asarray(goal, dtype=float).copy()
                target[fast.HELD_SIM] = current[fast.HELD_SIM]
                p._full_flow_check_four_motion(avoidance, current, target, fast.HELD_MOTORS, iterations)
            p._middle_thumb_move(goal, raw, returning=True, validate_start=validate if passive else None)
        p._execute_middle_return = previous_return
        planner = SimpleNamespace(
            plan=lambda start, goal, *args: [np.asarray(goal).copy()],
            segment_clear=Mock(return_value=True))
        p._cube_avoidance_planner = Mock(return_value=planner)
        return p, reset_raw, planner

    @patch.object(fast.time, 'sleep', lambda _: None)
    @patch.object(fast.rospy, 'get_param', return_value='unused')
    @patch.object(fast, 'load_limits', return_value={i: (-180., 180.) for i in range(16)})
    def test_known_reset_is_not_resent_and_approach_keeps_previous_targets(self, *_):
        p, reset_raw, planner = self.prepared_middle_player()
        p.reset_object_centered_test(keep_avoidance=True, recover_edge=False)
        sent = np.trunc(np.asarray(p._middle_thumb_command_pub.sent) / fast.RAD_PER_TICK).astype(int)
        reset_ticks = np.trunc(reset_raw / fast.RAD_PER_TICK).astype(int)
        self.assertGreater(len(sent), 1)
        # The first command belongs to the approach and begins at the last
        # reset target, including the lagging middle and thumb joints.
        np.testing.assert_array_equal(sent[0], reset_ticks)
        for command in sent:
            np.testing.assert_array_equal(command[fast.HELD_MOTORS], reset_ticks[fast.HELD_MOTORS])
        self.assertEqual(p._full_flow_validate_middle_after.call_count, 2)
        self.assertTrue(any(not len(call.args[2]) for call in planner.segment_clear.call_args_list))
        self.assertIsNone(p._fast_reset_target_raw)

    @patch.object(fast.time, 'sleep', lambda _: None)
    def test_unknown_or_unstable_reset_does_not_use_the_new_skip(self):
        p, reset_raw, _ = self.prepared_middle_player()
        raw, _ = p._middle_thumb_joint_feedback()
        validate = Mock()
        p._fast_reset_target_raw = None
        p._middle_thumb_move(p.init_pose, raw, held_sim=(), held_motors=(),
                             validate_start=validate, skip_if_ready=True, skip_known_reset=True)
        self.assertTrue(p._middle_thumb_command_pub.sent)
        validate.assert_called_once()

        p, reset_raw, _ = self.prepared_middle_player()
        target = np.rad2deg(reset_raw - np.pi)
        first = target.copy()
        first[1] -= 1.3
        second = first.copy()
        second[1] += .3
        samples = iter([(1, 0., first), (2, 0., second)])
        p.reset_feedback.snapshot = lambda: next(samples)
        self.assertFalse(p._fast_preparation_ready(target, tolerance_deg=2.0))

        p, reset_raw, _ = self.prepared_middle_player()
        p.reset_feedback.actual = np.rad2deg(reset_raw - np.pi)
        p._fast_reset_target_raw[1] += fast.RAD_PER_TICK
        raw, _ = p._middle_thumb_joint_feedback()
        p._middle_thumb_move(p.init_pose, raw, held_sim=(), held_motors=(),
                             skip_if_ready=True, skip_known_reset=True)
        self.assertEqual(len(p._middle_thumb_command_pub.sent), 1)

    @patch.object(fast.time, 'sleep', lambda _: None)
    def test_stale_feedback_stops_before_skipping_or_sending(self):
        p, _, _ = self.prepared_middle_player()
        raw, _ = p._middle_thumb_joint_feedback()
        p.reset_feedback.snapshot = Mock(side_effect=fast.ResetTrackingError('stale'))
        with self.assertRaisesRegex(fast.ResetTrackingError, 'stale'):
            p._middle_thumb_move(p.init_pose, raw, held_sim=(), held_motors=(),
                                 skip_if_ready=True, skip_known_reset=True)
        self.assertFalse(p._middle_thumb_command_pub.sent)

    @patch.object(fast.time, 'sleep', lambda _: None)
    @patch.object(fast.rospy, 'get_param', return_value='unused')
    @patch.object(fast, 'load_limits', return_value={i: (-180., 180.) for i in range(16)})
    def test_collision_after_skip_stops_before_any_motion(self, *_):
        p, _, planner = self.prepared_middle_player()
        planner.segment_clear.side_effect = lambda *args, **kwargs: 'extra_clear' not in kwargs
        with self.assertRaises(fast.CubeAvoidanceUnavailable):
            p.reset_object_centered_test(keep_avoidance=True, recover_edge=False)
        self.assertFalse(p._middle_thumb_command_pub.sent)
        self.assertEqual(p._full_flow_validate_middle_after.call_count, 1)

    @patch.object(fast.time, 'sleep', lambda _: None)
    @patch.object(fast.rospy, 'get_param', return_value='unused')
    @patch.object(fast, 'load_limits', return_value={i: (-180., 180.) for i in range(16)})
    @patch.object(flow.continuous, 'inside_reset_region', return_value=True)
    def test_skipped_reset_rechecks_vision_before_first_approach_command(self, *_):
        base, _, _ = self.prepared_middle_player()
        p = object.__new__(flow.FullFlowPlayer)
        p.__dict__.update(base.__dict__)
        cube = p._middle_thumb_trial_start()[0]
        p.trial_start_pose = flow.measure_pose(cube)
        p.reset_faces = None
        p._reset_pose_allowed = Mock(return_value=True)
        p._confirm_reset_start = True
        p._record = Mock()
        p._full_flow_check_precontact = Mock()
        checks = []
        p._observe_cube = lambda stage: checks.append((stage, len(p._middle_thumb_command_pub.sent))) or cube
        p.reset_object_centered_test(keep_avoidance=True, recover_edge=False)
        self.assertEqual(checks, [('reset_before_first_command', 0),
                                  ('reset_before_first_command', 0)])

    @patch.object(fast.time, 'sleep', lambda _: None)
    @patch.object(fast.rospy, 'get_param', return_value='unused')
    @patch.object(fast, 'load_limits', return_value={i: (-180., 180.) for i in range(16)})
    def test_skipped_reset_reverts_to_preparation_if_feedback_drifts(self, *_):
        p, _, _ = self.prepared_middle_player()
        actual_check = p._fast_preparation_ready
        calls = []
        def ready(target, *args, **kwargs):
            calls.append(kwargs.get('tolerance_deg', 1.0))
            if len(calls) == 2:
                return False
            return actual_check(target, *args, **kwargs)
        p._fast_preparation_ready = ready
        p.reset_object_centered_test(keep_avoidance=True, recover_edge=False)
        self.assertGreater(len(p._middle_thumb_command_pub.sent), 1)
        self.assertEqual(calls[:2], [2.0, 2.0])
        self.assertEqual(p._full_flow_validate_middle_after.call_count, 1)

    @patch.object(fast.time, 'sleep', lambda _: None)
    @patch.object(fast.rospy, 'get_param', return_value='unused')
    @patch.object(fast, 'load_limits', return_value={i: (-180., 180.) for i in range(16)})
    def test_failed_fallback_does_not_claim_preparation_completed(self, *_):
        p, _, planner = self.prepared_middle_player()
        calls = []
        def plan(start, goal, *args):
            calls.append(True)
            return [goal.copy()] if len(calls) == 1 else None
        planner.plan = plan
        p._fast_preparation_ready = Mock(side_effect=[True, False])
        with self.assertRaises(fast.CubeAvoidanceUnavailable):
            p.reset_object_centered_test(keep_avoidance=True, recover_edge=False)
        self.assertNotIn('preparation_complete', p._full_flow_cached_middle)
        self.assertFalse(p._middle_thumb_command_pub.sent)

if __name__ == '__main__':
    main()
