import math
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import Mock, patch

folder = Path(__file__).resolve().parent
sys.path[:0] = [str(folder), str(folder.parent)]
import numpy as np
import pinocchio as pin
import yaml
from leap_hardware import leap_hand_utils as lhu
import cube_avoidance
import agent_hw
import full_reorientation_flow as flow
import parallel_reset_planner as parallel
from four_finger_collision import prepare_four_finger_collision
from middle_thumb_trial import ACTIVE_SIM, HELD_MOTORS, HELD_SIM, RAD_PER_TICK
from thumb_return_clearance import ThumbReturnPlanner, predicted_return_cube, return_goal


ORDER = [1, 0, 2, 3, 12, 13, 14, 15, 5, 4, 6, 7, 9, 8, 10, 11]
INVERSE = [1, 0, 2, 3, 9, 8, 10, 11, 13, 12, 14, 15, 4, 5, 6, 7]


class Hand:
    real_to_sim_indices = ORDER
    sim_to_real_indices = INVERSE
    lower, upper = lhu.LEAPsim_limits()
    leap_dof_lower = np.asarray(lower)[ORDER]
    leap_dof_upper = np.asarray(upper)[ORDER]

    def sim_to_real(self, q):
        return q[INVERSE]


def cube(x=-.05, y=.03):
    return np.array([x, y, .089, 0., 0., 0., 1.])


class ThumbReturnTests(TestCase):
    def mock_planner(self):
        planner = object.__new__(ThumbReturnPlanner)
        planner.hand = Hand()
        planner.start_raw = np.full(16, np.pi)
        planner.use_active_pairs = Mock()
        planner.segment_clear = Mock()
        planner.plan = Mock()
        return planner

    def test_predicted_cube_uses_final_position_and_yaw(self):
        original = cube()
        result = predicted_return_cube(original, [-.04, .02], .09, {"yaw_target_deg": 90.})
        np.testing.assert_allclose(result[:3], [-.04, .02, .09])
        np.testing.assert_allclose(result[3:], [0., 0., math.sqrt(.5), math.sqrt(.5)])
        np.testing.assert_allclose(original, cube())

    def test_clear_direct_path_preserves_the_original_return(self):
        planner = self.mock_planner()
        planner.segment_clear.return_value = True
        release, home = np.full(16, .1), np.zeros(16)
        stages = planner.plan_return(release, home)
        self.assertEqual(len(stages), 1)
        self.assertTrue(stages[0]["returning"])
        self.assertFalse(stages[0]["detour"])
        np.testing.assert_allclose(stages[0]["q"], return_goal(release, home))
        planner.plan.assert_not_called()

    def test_blocked_direct_path_replans_thumb_then_middle(self):
        planner = self.mock_planner()
        planner.segment_clear.side_effect = [False, True]
        planner.plan.side_effect = lambda _start, goal, *_args, **_kwargs: [goal.copy()]
        release, home = np.zeros(16), np.zeros(16)
        release[4], release[8] = .25, .3
        collision = Mock(return_value=True)
        stages = planner.plan_return(release, home, detour_clear=collision)
        self.assertEqual(len(stages), 2)
        self.assertTrue(all(stage["detour"] for stage in stages))
        self.assertFalse(stages[0]["returning"])
        self.assertTrue(stages[1]["returning"])
        self.assertEqual(stages[0]["q"][8], release[8])
        self.assertEqual(stages[0]["q"][4], home[4])
        np.testing.assert_allclose(stages[-1]["q"][ACTIVE_SIM], home[ACTIVE_SIM])
        np.testing.assert_array_equal(stages[0]["held_motors"], np.arange(12))
        planner.use_active_pairs.assert_any_call(True)

    def test_no_valid_detour_rejects_return(self):
        planner = self.mock_planner()
        planner.segment_clear.return_value = False
        planner.plan.return_value = None
        self.assertIsNone(planner.plan_return(np.zeros(16), np.ones(16) * .1))

    def test_real_thumb_mesh_applies_negative_six_mm_threshold(self):
        root = folder.parents[3]
        model = pin.buildModelFromUrdf(str(root / "my_robot_description/urdf/leaphand.urdf"))
        raw = np.full(16, 2048.) * RAD_PER_TICK
        planner = ThumbReturnPlanner(model, Hand(), {i: (-180., 180.) for i in range(16)},
                                     raw, [2., 2., 2., 0., 0., 0., 1.])
        joints = np.zeros(16)
        self.assertEqual(planner.cube_margin, -.006)
        self.assertTrue(planner.clear(joints))
        index = planner.links[-1]
        pose = planner.geometry_data.oMg[index]
        center = pose.rotation @ planner.checker.local_centers[index] + pose.translation
        planner.update_cube([*center, 0., 0., 0., 1.])
        self.assertFalse(planner.clear(joints))
        for distance, expected in ((-.005, True), (-.006, False), (-.007, False)):
            with self.subTest(distance=distance), patch.object(cube_avoidance.fcl, 'distance',
                                                               return_value=distance):
                self.assertEqual(planner.clear(joints), expected)
        # Exercise real mesh-to-box signed distances around the threshold too.
        planner.links = [index]
        planner._thumb_links = {index}
        pose = planner.geometry_data.oMg[index]
        origin = pose.rotation @ planner.checker.local_centers[index] + pose.translation
        half = np.abs(pose.rotation) @ planner.checker.local_half_sizes[index]
        for gap_mm, expected in ((-5.9, True), (-6.1, False)):
            center = origin + np.array([half[0] + .025 + gap_mm / 1000., 0., 0.])
            planner.update_cube([*center, 0., 0., 0., 1.])
            self.assertEqual(planner.clear(joints), expected)

    def test_detour_finger_pairs_match_the_existing_mesh_checker(self):
        root = folder.parents[3]
        model = pin.buildModelFromUrdf(str(root / "my_robot_description/urdf/leaphand.urdf"))
        hand = Hand()
        raw = np.full(16, 2048.) * RAD_PER_TICK
        limits = {i: (-180., 180.) for i in range(16)}
        distant_cube = [2., 2., 2., 0., 0., 0., 1.]
        baseline = cube_avoidance.CubeAvoidancePlanner(
            model, hand, limits, raw, distant_cube, cube_margin=-.006, reuse_model=True,
            active_fingers=("finger1", "thumb"))
        planner = ThumbReturnPlanner(model, hand, limits, raw, distant_cube)
        planner.use_active_pairs(True)
        rng = np.random.RandomState(42)
        outcomes = []
        for _ in range(80):
            joints = rng.uniform(hand.leap_dof_lower, hand.leap_dof_upper)
            expected = baseline.clear(joints)
            outcomes.append(expected)
            self.assertEqual(planner.clear(joints), expected)
        self.assertIn(False, outcomes)
        self.assertIn(True, outcomes)

    def test_real_mesh_finds_a_safe_thumb_detour(self):
        root = folder.parents[3]
        model = pin.buildModelFromUrdf(str(root / "my_robot_description/urdf/leaphand.urdf"))
        hand = Hand()
        config = yaml.safe_load((root / "leap_task_B/config/taskB_XL.yaml").read_text())
        initial = np.asarray(config["leap_canonical_pose_v2"])
        normalized = np.clip(hand.sim_to_real(
            (2 * initial - hand.leap_dof_lower - hand.leap_dof_upper) /
            (hand.leap_dof_upper - hand.leap_dof_lower)), -1., 1.)
        raw = np.trunc(lhu.sim_ones_to_LEAPhand(normalized) / RAD_PER_TICK) * RAD_PER_TICK
        home = (raw - 3.14159)[ORDER]
        start = home.copy()
        start[4:8] = [.560735796167699, .9206695640826772, -.065739804080162, 1.358095941675819]
        obstacle = [-.06385452729106615, .03217680611818746, .089, 0., 0., 0., 1.]
        planner = ThumbReturnPlanner(model, hand, {i: (-180., 180.) for i in range(16)}, raw, obstacle)
        collision = prepare_four_finger_collision(model)
        self.assertFalse(planner.segment_clear(start, home, HELD_MOTORS, extra_clear=collision.clear))
        stages = planner.plan_return(start, home, direct_clear=collision.clear, detour_clear=collision.clear)
        self.assertIsNotNone(stages)
        self.assertGreater(len(stages), 1)
        self.assertTrue(all(stage["detour"] for stage in stages))
        previous = start
        planner.use_active_pairs(True)
        for stage in stages:
            planner.start_raw = stage["hold_raw"]
            self.assertTrue(planner.segment_clear(previous, stage["q"], stage["held_motors"],
                                                  extra_clear=collision.clear))
            previous = stage["q"]

    def test_parallel_candidates_require_a_return_path(self):
        hand = Hand()
        raw = np.full(16, 2048.) * RAD_PER_TICK
        snapshot = {"cube": cube(), "raw": raw, "goal_xy": np.array([-.04, .03]),
                    "limits": {i: (-180., 180.) for i in range(16)}, "init_pose": np.zeros(16),
                    "retaining_middle_avoidance": False, "retaining_home_pose": False,
                    "middle_enabled": False, "four_enabled": True, "cube_margin": -.006,
                    "reset_cube_z": .089, "thumb_precontact_gap": .0175, "yaw_adjust_rad": None}
        candidate = {"q": [np.zeros(16) for _ in range(7)], "yaw_target_deg": 0.,
                     "max_ik_error_mm": 0.}
        checker = Mock()
        checker.plan.side_effect = lambda _start, goal, *_args: [goal]
        collision = Mock()
        collision.trajectory_clear.return_value = True
        clearance = Mock()
        def centered(*_args, **kwargs):
            kwargs["stop_on_plan"](candidate)
            return [candidate]
        commander = SimpleNamespace(leap_kin=SimpleNamespace(model=object()))
        with patch.object(parallel, 'CubeAvoidancePlanner', return_value=checker), \
             patch.object(parallel, 'prepare_four_finger_collision', return_value=collision), \
             patch.object(parallel, 'ThumbReturnPlanner', return_value=clearance), \
             patch.object(parallel, 'centered_plan', side_effect=centered):
            clearance.plan_return.return_value = None
            self.assertIsNone(parallel._middle_plan(commander, hand, snapshot))
            clearance.plan_return.return_value = [{"q": np.zeros(16)}]
            self.assertIsNotNone(parallel._middle_plan(commander, hand, snapshot)["four"])
            release, home = clearance.plan_return.call_args.args[:2]
            np.testing.assert_allclose(release[HELD_SIM], home[HELD_SIM])

    def return_player(self, planners, stages):
        p = object.__new__(flow.FullFlowPlayer)
        p._observe_cube = Mock(return_value=cube())
        p._middle_thumb_joint_feedback = Mock(return_value=(np.full(16, np.pi), np.zeros(16)))
        p._thumb_return_planner = Mock(side_effect=planners)
        p._plan_thumb_return = Mock(side_effect=stages)
        p._four_finger_collision = SimpleNamespace(clear=Mock(return_value=True))
        p._record = Mock()
        p._log_action = Mock()
        p._hold_middle_return = Mock()
        p.vision = SimpleNamespace(latest_cube=Mock(return_value=cube()))
        p.real_to_sim_indices = ORDER
        return p

    @staticmethod
    def stage():
        return {"q": np.zeros(16), "held_sim": HELD_SIM, "held_motors": HELD_MOTORS,
                "hold_raw": np.full(16, np.pi), "returning": True, "detour": False}

    def test_invalidated_command_replans_from_fresh_feedback(self):
        first, second = Mock(), Mock()
        first.segment_clear.side_effect = [True, False]
        second.segment_clear.side_effect = [True, True]
        p = self.return_player([first, second], [[self.stage()], [self.stage()]])
        sent = []
        def move(_q, _raw, **kwargs):
            kwargs["validate_start"](np.zeros(16), 3)
            command = np.full(16, np.pi)
            kwargs["command_guard"](command)
            sent.append(command)
        p._middle_thumb_move = move
        p._execute_middle_return(np.zeros(16), np.full(16, np.pi), {}, False)
        self.assertEqual(p._observe_cube.call_count, 2)
        self.assertEqual(p._plan_thumb_return.call_count, 2)
        self.assertEqual(len(sent), 1)
        p._hold_middle_return.assert_called_once()
        self.assertTrue(any(call.kwargs.get("decision") == "replan" for call in p._record.call_args_list))

    def test_missing_camera_replans_before_next_command(self):
        first, second = Mock(), Mock()
        first.segment_clear.return_value = True
        second.segment_clear.return_value = True
        p = self.return_player([first, second], [[self.stage()], [self.stage()]])
        p.vision.latest_cube.side_effect = [cube(), None, cube(), cube()]
        sent = []
        def move(_q, _raw, **kwargs):
            kwargs["validate_start"](np.zeros(16), 3)
            kwargs["command_guard"](np.full(16, np.pi))
            sent.append(True)
        p._middle_thumb_move = move
        p._execute_middle_return(np.zeros(16), np.full(16, np.pi), {}, False)
        self.assertEqual(p._observe_cube.call_count, 2)
        self.assertEqual(sent, [True])
        p._hold_middle_return.assert_called_once()

    def test_no_safe_return_holds_without_sending_a_command(self):
        p = self.return_player([Mock()], [None])
        p._middle_thumb_move = Mock()
        with self.assertRaises(flow.ResetCandidatesExhausted):
            p._execute_middle_return(np.zeros(16), np.full(16, np.pi), {}, False)
        p._middle_thumb_move.assert_not_called()
        p._hold_middle_return.assert_called_once()

    def test_hold_uses_fresh_measured_ticks(self):
        p = object.__new__(flow.FullFlowPlayer)
        p._check_reset_interrupt = Mock()
        ticks = np.arange(16) + 2000
        degrees = (ticks - 2048) * 360. / 4096.
        p.reset_feedback = Mock()
        p.reset_feedback.snapshot.return_value = (1, 0., degrees)
        p._middle_thumb_command_pub = Mock()
        p._middle_thumb_command_pub.get_num_connections.return_value = 1
        p._fast_reset_target_raw = np.ones(16)
        p._hold_middle_return()
        sent = np.asarray(p._middle_thumb_command_pub.publish.call_args.args[0].position)
        np.testing.assert_array_equal(np.trunc(sent / RAD_PER_TICK), ticks)
        self.assertIsNone(p._fast_reset_target_raw)

    def test_feedback_wait_rechecks_the_last_command(self):
        p = object.__new__(agent_hw.MultiHardwarePlayer)
        p.leap_hw = SimpleNamespace(leap_position=lambda: SimpleNamespace(position=np.full(16, np.pi)),
                                    leap_dof_lower=np.asarray(lhu.LEAPsim_limits()[0]),
                                    leap_dof_upper=np.asarray(lhu.LEAPsim_limits()[1]),
                                    sim_to_real=lambda q: q)
        p.real_to_sim_indices = list(range(16))
        p.control_hz, p.smooth_move_time = 20, .05
        p.control_rate = SimpleNamespace(sleep=Mock())
        p._check_reset_interrupt = Mock()
        p._log_action = Mock()
        p.reset_feedback = Mock()
        p.reset_feedback.snapshot.return_value = (1, 0., np.zeros(16))
        p.reset_feedback.wait_until_reached.side_effect = lambda _target, _seq, interrupt: interrupt()
        p._middle_thumb_command_pub = Mock()
        guard = Mock()
        p._middle_thumb_move(np.zeros(16), np.full(16, np.pi), held_sim=(), held_motors=(),
                             command_guard=guard)
        self.assertEqual(p._middle_thumb_command_pub.publish.call_count, 2)
        self.assertEqual(guard.call_count, 3)


if __name__ == '__main__':
    main()
