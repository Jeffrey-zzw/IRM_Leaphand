"""Offline checks for the combined rotation, reset and fixed-flip workflow."""
import csv
import json
import math
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "leapsim/hardware"))
import full_reorientation_flow as flow
import parallel_reset_planner as parallel
from actionlib_msgs.msg import GoalStatus
from leap_task_B.msg import RunPolicyGoal
from reset_feedback_guard import ResetActionPreempted, ResetTrackingError


def cube(pose):
    x, y, angle = pose
    half = math.radians(angle) / 2.
    return (x / 1000., y / 1000., .089, 0., 0., math.sin(half), math.cos(half))


class RotationRegionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.target, cls.region = flow.load_rotation_region(flow.ROTATION_REGION)

    def test_cylinder_center_and_boundaries(self):
        self.assertEqual(self.target, (-49.17, 30.00, 0.))
        x, y, _ = self.target
        diagonal = 10. / math.sqrt(2.)
        for pose in (self.target, (x + 10., y, -20.3), (x, y - 10., 16.),
                     (x + diagonal, y + diagonal, 0.)):
            self.assertTrue(flow.inside_rotation_region(pose, self.region), pose)
        for pose in ((x + 10.0001, y, 0.), (x + 8.2, y + 8.2, 0.),
                     (x, y, -20.301), (x, y, 16.001), (math.nan, y, 0.)):
            self.assertFalse(flow.inside_rotation_region(pose, self.region), pose)

    def test_theta_seam_and_absolute_face_angle(self):
        faces = ((0., 0., 1., -45.), (0., 0., -1., 44.))
        self.assertTrue(flow.continuous.inside_reset_region((0., 0., -45.), faces))
        self.assertAlmostEqual(flow.angle_distance(math.radians(179), math.radians(-179)), math.radians(2))
        self.assertAlmostEqual(flow.angle_distance(0., math.pi / 2), math.pi / 2)

    def test_invalid_region_is_rejected(self):
        data = json.loads(flow.ROTATION_REGION.read_text(encoding='utf-8'))
        for key in ('frame_id', 'center_xy_mm', 'radius_mm', 'theta_deg'):
            bad = dict(data)
            bad[key] = {'frame_id': 'camera', 'center_xy_mm': [0.], 'radius_mm': 0.,
                        'theta_deg': [1., 16.]}[key]
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'bad.json'
                path.write_text(json.dumps(bad), encoding='utf-8')
                with self.assertRaises(RuntimeError):
                    flow.load_rotation_region(path)


class FaceObserverTests(unittest.TestCase):
    def observer(self, service):
        observer = object.__new__(flow.FaceAndCubeObserver)
        observer._service_lock = threading.Lock()
        observer._pending_lock = threading.Lock()
        observer._pending_face = None
        observer._face_service = service
        return observer

    def test_face_pose_is_read_with_original_quaternion_convention(self):
        response = SimpleNamespace(visible=True, pose=[0., 0., .089, 0., 0., 0., 1.])
        observer = self.observer(Mock(return_value=response))
        yaw, vertical = observer.face('A')
        self.assertAlmostEqual(yaw, 0.)
        self.assertAlmostEqual(vertical, 1.)
        self.assertEqual(observer._face_service.call_args.args[0].face, 'A')

    def test_unresponsive_face_service_returns_without_waiting_forever(self):
        release = threading.Event()
        observer = self.observer(Mock(side_effect=lambda _: release.wait(1.)))
        try:
            with patch.object(flow, 'FACE_SERVICE_TIMEOUT_S', .01):
                for _ in range(3):
                    with self.assertRaisesRegex(flow.VisionUnavailable, '超时'):
                        observer.face('A')
                observer._face_service.assert_called_once()
        finally:
            release.set()

    def test_wait_cube_and_face_survive_invalid_samples(self):
        observer = self.observer(Mock())
        valid_cube = cube((-48., 40., 0.))
        observer.latest_cube = Mock(side_effect=[None, flow.VisionUnavailable('bad z'), valid_cube,
                                                valid_cube, valid_cube])
        observer.face = Mock(side_effect=[flow.VisionUnavailable('service'), (.1, 1.)])
        interrupt = Mock()
        with patch.object(flow.rospy, 'is_shutdown', return_value=False), patch.object(flow.time, 'sleep'), \
             patch.object(flow.rospy, 'logwarn_throttle'):
            self.assertEqual(observer.wait_cube(interrupt), valid_cube)
            self.assertEqual(observer.wait_face('A', interrupt), (.1, 1.))
        self.assertGreaterEqual(interrupt.call_count, 5)

    def test_wait_face_reports_a_different_stable_upward_face(self):
        observer = self.observer(Mock())
        observer.latest_cube = Mock(return_value=cube((-48., 30., 0.)))
        observer.face = Mock(return_value=None)
        observer.initial_face = Mock(return_value='F')
        with patch.object(flow.rospy, 'is_shutdown', return_value=False):
            with self.assertRaises(flow.UpwardFaceChanged) as changed:
                observer.wait_face('B', detect_change=True)
        self.assertEqual(changed.exception.face, 'F')


class ResetIntegrationTests(unittest.TestCase):
    def player(self, observations=()):
        player = object.__new__(flow.FullFlowPlayer)
        player.reset_faces = flow.continuous.load_reset_region(flow.continuous.RESET_REGION, flow.continuous.FLIP_REGION)
        player.no_contact_slices = flow.continuous.load_no_contact_region(flow.continuous.NO_CONTACT_REGION)
        player.rotation_target, player.rotation_faces = flow.load_rotation_region(flow.ROTATION_REGION)
        player._check_reset_interrupt = Mock()
        player._check_command_conflicts = Mock()
        player._record = Mock()
        player._log_action = Mock()
        player._full_flow_excluded_methods = set()
        player._ineffective_edge_cube = None
        player.rotation_vision_ready = threading.Event()
        player.rotation_vision_ready.set()
        player.rotation_y_guard_triggered = threading.Event()
        player.rotation_y_guard_holding = threading.Event()
        player.rotation_y_guard_pose = None
        player._rotation_y_guard_lock = threading.Lock()
        player.rotation_vision_stamp = time.monotonic()
        player.rotation_waiting = threading.Event()
        player.vision = SimpleNamespace(latest_cube=Mock(return_value=cube((-48., 40., 0.))))
        events = []
        samples = iter(observations)
        def observe(stage):
            events.append(stage)
            value = next(samples)
            if isinstance(value, Exception):
                raise value
            return cube(value)
        player._observe_cube = observe
        player._ring_thumb_reset = Mock(side_effect=lambda: events.append('ring'))
        player._edge_recovery = Mock(side_effect=lambda: events.append('edge'))
        player.reset_object_centered_test = Mock(side_effect=lambda **_: events.append('middle'))
        return player, events

    def test_transition_duration_limits_every_joint_and_uses_actual_travel(self):
        player, _ = self.player()
        player.control_hz = 20
        start = np.zeros(16)
        for travel_deg, expected in ((0., .2), (17.7, .35), (80.4, 1.4), (120., 2.1)):
            target = start.copy()
            target[8] = math.radians(travel_deg)
            duration = player._full_flow_motion_duration(start, target)
            self.assertAlmostEqual(duration, expected)
            self.assertLessEqual(travel_deg / duration, flow.TRANSITION_MAX_SPEED_DEG_S + 1e-9)
        with self.assertRaises(ResetTrackingError):
            player._full_flow_motion_duration(start, np.full(16, np.nan))

    def test_rotation_reset_temporarily_changes_both_planners_targets(self):
        player, _ = self.player()
        player.trial_target = (-45.4, 31.6, 0.)
        player.trial_target_xy = np.array([-.0454, .0316])
        player.publish_target = Mock()
        player._action_server = Mock()
        original_target = player.trial_target
        original_xy = player.trial_target_xy
        def run():
            self.assertEqual(player.trial_target, player.rotation_target)
            np.testing.assert_allclose(player.trial_target_xy, np.array(player.rotation_target[:2]) / 1000)
        player._run_rotation_reset = Mock(side_effect=run)
        player._execute_cb(RunPolicyGoal(policy_name=flow.ROTATION_RESET))
        self.assertIs(player.trial_target, original_target)
        self.assertIs(player.trial_target_xy, original_xy)
        self.assertEqual(player.publish_target.call_count, 2)
        player._action_server.set_succeeded.assert_called_once()
        player._run_rotation_reset.side_effect = ResetTrackingError('camera lost')
        with self.assertRaises(ResetTrackingError):
            player._execute_cb(RunPolicyGoal(policy_name=flow.ROTATION_RESET))
        self.assertIs(player.trial_target, original_target)
        self.assertIs(player.trial_target_xy, original_xy)

    def test_rechecks_complete_3d_region_after_each_reset(self):
        player, _ = self.player()
        player._observe = Mock(side_effect=[(0., 0., 0.), (-48.3, 40.1, 44.), player.rotation_target])
        player._one_rotation_reset = Mock(return_value=True)
        with patch.object(flow.rospy, 'is_shutdown', return_value=False):
            player._run_rotation_reset()
        self.assertEqual(player._one_rotation_reset.call_count, 2)

    def test_precontact_yaw_change_checks_full_rotation_and_wrap(self):
        player, _ = self.player()
        player._request_guard_release = Mock()
        for start, end, should_replan in ((0., 19.9, False), (0., 20., False),
                                          (0., 20.1, True), (0., 90., True), (179., -179., False)):
            with self.subTest(start=start, end=end):
                player._full_flow_precontact_replan = False
                player._observe_cube = Mock(return_value=cube((-48., 40., end)))
                cached = {'kind': 'middle', 'cube': cube((-48., 40., start))}
                if should_replan:
                    with self.assertRaises(flow.continuous.ResetStartChanged):
                        player._full_flow_check_precontact(cached)
                else:
                    player._full_flow_check_precontact(cached)
                self.assertEqual(player._full_flow_precontact_replan, should_replan)
        player._request_guard_release.assert_not_called()

    def test_precontact_change_forces_replan_even_inside_rotation_region(self):
        player, _ = self.player()
        player._full_flow_precontact_replan = True
        player._observe = Mock(return_value=player.rotation_target)
        def replan():
            player._full_flow_precontact_replan = False
            return True
        player._one_rotation_reset = Mock(side_effect=replan)
        with patch.object(flow.rospy, 'is_shutdown', return_value=False):
            player._run_rotation_reset()
        player._one_rotation_reset.assert_called_once()

    def test_precontact_replan_survives_another_stale_observation(self):
        start = (-48., 40., 0.)
        player, events = self.player([start, start, start])
        player._full_flow_precontact_replan = True
        self.candidates(player, {'middle': 1.}, events)
        probe = player._probe_reset_candidates.side_effect
        player._probe_reset_candidates.side_effect = [flow.continuous.ResetStartChanged(), probe(cube(start))]
        self.assertFalse(player._one_rotation_reset())
        self.assertTrue(player._full_flow_precontact_replan)
        self.assertTrue(player._one_rotation_reset())
        self.assertFalse(player._full_flow_precontact_replan)

    def test_full_flow_cube_x_tolerance_is_two_mm(self):
        player, _ = self.player()
        start = cube((-50., 30., 0.))
        player._full_flow_validate_cube_unchanged(start, cube((-48.01, 30., 0.)))
        player._full_flow_validate_cube_unchanged(start, cube((-48., 30., 0.)))
        with self.assertRaises(flow.continuous.ResetStartChanged):
            player._full_flow_validate_cube_unchanged(start, cube((-47.99, 30., 0.)))
        with self.assertRaises(flow.continuous.ResetStartChanged):
            player._full_flow_validate_cube_unchanged(start, cube((-50., 31.92, 0.)))

    def test_full_flow_middle_reset_keeps_passive_fingers_away(self):
        player, _ = self.player()
        candidate = {'kind': 'middle', 'plan': {'max_ik_error_mm': 1.}}
        player._execute_reset_candidate(candidate, 2.)
        player.reset_object_centered_test.assert_called_once_with(keep_avoidance=True, recover_edge=False)

    def test_rotation_does_not_restore_avoidance_before_its_grasp(self):
        player, _ = self.player()
        player.rotation_deployed = threading.Event()
        player.normal_rotation_stop = threading.Event()
        player.smooth_move_time = .8
        player._centered_return_raw = np.ones(16)
        player._require_rotation_start = Mock()
        def rotate(instance, _goal):
            self.assertIsNone(instance._centered_return_raw)
        with patch.object(flow.agent_hw.MultiHardwarePlayer, '_execute_cb', rotate):
            player._execute_cb(RunPolicyGoal(policy_name=flow.ROTATE))

    def test_exhausted_reset_actions_hold_without_releasing_torque(self):
        player, _ = self.player()
        player.workflow_ready = True
        player._action_server = Mock()
        player._request_guard_release = Mock()
        player._create_tracking_recorder = Mock(return_value=None)
        player.trial_target = (0., 0., 0.)
        player.trial_target_xy = np.zeros(2)
        player.publish_target = Mock()
        player._run_rotation_reset = Mock(side_effect=flow.ResetCandidatesExhausted('none'))
        player.execute_cb(RunPolicyGoal(policy_name=flow.ROTATION_RESET))
        self.assertTrue(player._action_server.set_aborted.call_args.kwargs['text'].startswith(
            flow.WAIT_FOR_ADJUSTMENT))
        player._request_guard_release.assert_not_called()
        with patch.object(flow.continuous.ContinuousTrialPlayer, '_execute_cb',
                          side_effect=flow.ResetCandidatesExhausted('none')):
            player.execute_cb(RunPolicyGoal(policy_name=flow.FLIP))
        self.assertTrue(player._action_server.set_aborted.call_args.kwargs['text'].startswith(
            flow.WAIT_FOR_ADJUSTMENT))
        player._request_guard_release.assert_not_called()

    def candidates(self, player, values, events):
        def probe(observed):
            candidates = []
            for kind in ('middle', 'ring'):
                if kind in player._full_flow_excluded_methods:
                    continue
                events.append('probe_' + kind)
                value = values.get(kind)
                if value is not None:
                    candidates.append({'kind': kind, 'cube': observed, 'plan': {'max_ik_error_mm': value}})
            return candidates
        player._probe_reset_candidates = Mock(side_effect=probe)
        player._execute_reset_candidate = Mock(
            side_effect=lambda candidate, limit: events.append(('execute', candidate['kind'], limit)))

    def test_both_strict_candidates_are_compared_even_in_middle_region(self):
        start = (-50., 30., 0.)
        player, events = self.player([start, start])
        self.candidates(player, {'middle': 2., 'ring': 1.}, events)
        with patch.object(flow.continuous, 'inside_reset_region', return_value=True):
            self.assertTrue(player._one_rotation_reset())
        self.assertEqual(events, ['reset_check', 'probe_middle', 'probe_ring',
                                  'reset_candidates_checked', ('execute', 'ring', 2.)])
        self.assertIsNone(player._reset_bypass_cube)

    def test_middle_preferred_within_half_mm_only_among_eligible_candidates(self):
        pose = (-50., 30., 0.)
        cases = ((1.5, 1., 'middle', 2.), (1.501, 1., 'ring', 2.),
                 (.482, .275, 'middle', 2.),
                 (2.05, 1.9, 'ring', 2.), (2.25, 2.1, 'middle', 4.))
        for middle, ring, expected, limit in cases:
            with self.subTest(middle=middle, ring=ring):
                player, events = self.player([pose, pose])
                self.candidates(player, {'middle': middle, 'ring': ring}, events)
                with patch.object(flow.continuous, 'inside_no_contact_region', return_value=True):
                    self.assertTrue(player._one_rotation_reset())
                self.assertEqual(events[-1], ('execute', expected, limit))

    def test_reset_hand_wins_over_avoidance_but_respects_ring_comparison(self):
        player, _ = self.player()
        def candidate(kind, error):
            return {'kind': kind, 'plan': {'max_ik_error_mm': error}}
        for ring_error, expected in ((.3, 'four'), (.199, 'ring')):
            choices = [candidate('middle', .2), candidate('four', .7), candidate('ring', ring_error)]
            self.assertEqual(player._choose_reset_candidate(choices)['kind'], expected)
        self.assertEqual(player._choose_reset_candidate([candidate('middle', .7),
                                                          candidate('ring', .3)])['kind'], 'middle')

    def test_failed_four_finger_preparation_falls_back_to_middle(self):
        pose = (-50., 30., 0.)
        player, _ = self.player([pose] * 4)
        def probe(observed):
            return [{'kind': kind, 'cube': observed, 'plan': {'max_ik_error_mm': .4}}
                    for kind in ('middle', 'four') if kind not in player._full_flow_excluded_methods]
        executed = []
        def execute(candidate, limit):
            executed.append(candidate['kind'])
            if candidate['kind'] == 'four':
                raise flow.CenteredPlanUnreachable('four-finger plan invalid')
        player._probe_reset_candidates = Mock(side_effect=probe)
        player._execute_reset_candidate = Mock(side_effect=execute)
        self.assertFalse(player._one_rotation_reset())
        self.assertTrue(player._one_rotation_reset())
        self.assertEqual(executed, ['four', 'middle'])

    def test_changed_cube_replans_from_completed_avoidance(self):
        pose = (-50., 30., 0.)
        player, _ = self.player([pose] * 4)
        player._full_flow_excluded_methods.add('four')
        def probe(observed):
            return [{'kind': kind, 'cube': observed, 'plan': {'max_ik_error_mm': .4}}
                    for kind in ('middle', 'four') if kind not in player._full_flow_excluded_methods]
        executed = []
        def execute(candidate, limit):
            executed.append(candidate['kind'])
            if len(executed) == 1:
                candidate['preparation_complete'] = True
                raise flow.continuous.ResetStartChanged()
        player._probe_reset_candidates = Mock(side_effect=probe)
        player._execute_reset_candidate = Mock(side_effect=execute)
        self.assertFalse(player._one_rotation_reset())
        self.assertEqual(player._full_flow_prepared_kind, 'middle')
        self.assertTrue(player._one_rotation_reset())
        self.assertEqual(executed, ['middle', 'middle'])
        self.assertIsNone(player._full_flow_prepared_kind)

    def test_prepared_home_replans_once_then_falls_back(self):
        pose = (-50., 30., 0.)
        player, _ = self.player([pose] * 6)
        def probe(observed):
            return [{'kind': kind, 'cube': observed, 'plan': {'max_ik_error_mm': .4}}
                    for kind in ('middle', 'four') if kind not in player._full_flow_excluded_methods]
        executed = []
        def execute(candidate, limit):
            executed.append(candidate['kind'])
            if candidate['kind'] == 'four':
                candidate['preparation_complete'] = True
                raise flow.CenteredPlanUnreachable('cached path invalid')
        player._probe_reset_candidates = Mock(side_effect=probe)
        player._execute_reset_candidate = Mock(side_effect=execute)
        self.assertFalse(player._one_rotation_reset())
        self.assertEqual(player._full_flow_prepared_kind, 'four')
        self.assertFalse(player._one_rotation_reset())
        self.assertIn('four', player._full_flow_excluded_methods)
        self.assertTrue(player._one_rotation_reset())
        self.assertEqual(executed, ['four', 'four', 'middle'])

    def test_four_collision_during_motion_waits_without_releasing(self):
        pose = (-50., 30., 0.)
        player, events = self.player([pose, pose])
        self.candidates(player, {'middle': .4}, events)
        player._execute_reset_candidate.side_effect = flow.ResetCandidatesExhausted('collision')
        player._request_guard_release = Mock()
        with self.assertRaises(flow.ResetCandidatesExhausted):
            player._one_rotation_reset()
        player._request_guard_release.assert_not_called()
        self.assertFalse(player._full_flow_excluded_methods)

    def test_middle_can_win_outside_the_old_priority_region(self):
        start = (-70., 40., 0.)
        player, events = self.player([start, start])
        self.candidates(player, {'middle': .5, 'ring': 1.5}, events)
        with patch.object(flow.continuous, 'inside_reset_region', side_effect=AssertionError('priority consulted')):
            self.assertTrue(player._one_rotation_reset())
        self.assertEqual(events[-1], ('execute', 'middle', 2.))

    def test_parallel_workers_receive_snapshot_before_either_result(self):
        pool = object.__new__(parallel.ParallelResetPlanners)
        middle, ring = Mock(), Mock()
        middle.recv.return_value = ('ok', {'max_ik_error_mm': .5})
        ring.recv.return_value = ('ok', {'max_ik_error_mm': 1.5})
        pool.workers = {'middle': (middle, Mock()), 'ring': (ring, Mock())}
        snapshot = {'cube': 'same snapshot'}
        ready = iter(([ring], [middle]))
        def wait_for_workers(*args, **kwargs):
            middle.send.assert_called_once_with(snapshot)
            ring.send.assert_called_once_with(snapshot)
            return next(ready)
        with patch.object(parallel, 'wait', side_effect=wait_for_workers):
            results = pool.solve(snapshot, ('middle', 'ring'), lambda: None)
        self.assertEqual(results['middle'][1]['max_ik_error_mm'], .5)
        self.assertEqual(results['ring'][1]['max_ik_error_mm'], 1.5)

    def test_parallel_probe_submits_one_common_joint_and_cube_snapshot(self):
        player, _ = self.player()
        observed = cube((-50., 30., 0.))
        raw = np.arange(16, dtype=float)
        player._middle_thumb_command_pub = SimpleNamespace(get_num_connections=lambda: 1)
        player.read_supported_pose = Mock(return_value=(observed, 0.))
        player._reset_pose_allowed = Mock(return_value=True)
        player._middle_thumb_joint_feedback = Mock(return_value=(raw, np.zeros(16)))
        player._centered_goal_xy = Mock(return_value=[-.0454, .0316])
        player.trial_target_xy = np.array([-.0454, .0316])
        player.leap_hw = SimpleNamespace(leap_dof_lower=np.full(16, -1.), leap_dof_upper=np.ones(16),
                                         real_to_sim_indices=list(range(16)), sim_to_real_indices=list(range(16)))
        player.init_pose = np.zeros(16)
        player._centered_return_raw = None
        player._full_flow_prepared_kind = 'four'
        player.reset_cube_z = .089
        player.thumb_precontact_gap_mm = 17.5
        player.current_policy_name = flow.FLIP
        player.expected_yaw = math.pi / 2.
        player._parallel_reset_planners = Mock()
        home = {'q': ['home'], 'approach_path': ['approach'], 'max_ik_error_mm': .7,
                'passive_reset_hand': True}
        player._parallel_reset_planners.solve.return_value = {
            'middle': ('ok', {'middle': {'max_ik_error_mm': .5}, 'four': home}),
            'ring': ('ok', {'max_ik_error_mm': 1.5}),
        }
        limits = {i: (-180., 180.) for i in range(16)}
        with patch.object(flow.rospy, 'get_param', return_value='limits.json'), \
             patch.object(flow, 'load_limits', return_value=limits):
            candidates = player._probe_reset_candidates(observed)
        snapshot, kinds, _ = player._parallel_reset_planners.solve.call_args.args
        self.assertEqual(kinds, ('middle', 'ring'))
        np.testing.assert_array_equal(snapshot['raw'], raw)
        np.testing.assert_array_equal(snapshot['cube'], observed)
        self.assertIsNone(snapshot['yaw_adjust_rad'])
        self.assertEqual(snapshot['cube_margin'], -.006)
        self.assertTrue(snapshot['retaining_home_pose'])
        self.assertEqual([item['kind'] for item in candidates], ['middle', 'four', 'ring'])
        self.assertEqual(candidates[1]['plan']['max_ik_error_mm'], .7)
        self.assertEqual(candidates[1]['plan']['q'], ['home'])
        self.assertTrue(candidates[1]['retain_prepared_fingers'])

    def test_horizontal_recheck_matches_planning_when_camera_tilt_changes(self):
        from scipy.spatial.transform import Rotation
        from test_worldx_reset_trial import Commander, centered_plan

        quat1 = Rotation.from_euler('xyz', (0., 0., 20.), degrees=True).as_quat()
        quat2 = Rotation.from_euler('xyz', (8., -6., 20.), degrees=True).as_quat()
        start = np.array([0., 0., .089, *quat1])
        observed = np.array([0., 0., .089, *quat2])
        plans = centered_plan(Commander(), start, [.01, .02], np.zeros(16), return_all=True,
                              horizontal=True, middle_contact_margin=flow.MIDDLE_CONTACT_MARGIN_M,
                              thumb_precontact_gap=.0175)
        plan = plans[0]
        plan['approach_path'] = [plan['q'][0]]
        player, _ = self.player()
        player.reset_cube_z = .089
        player.thumb_precontact_gap_mm = 17.5
        player.grasp_commander = Commander()
        player._full_flow_validate_cube_unchanged = Mock()
        player._validate_cached_approach = Mock()
        player._cube_avoidance_planner = Mock(return_value=SimpleNamespace(quantize=lambda q, held: q))
        cached = {'kind': 'middle', 'cube': start, 'goal_xy': [.01, .02],
                  'plan': plan, 'allowed_error_mm': 2.}
        player._full_flow_validate_middle_after(cached, observed, np.zeros(16), np.zeros(16), {})
        self.assertLess(plan['max_ik_error_mm'], 1e-8)

    def test_second_strict_candidate_is_used_before_relaxed_one(self):
        start = (-50., 30., 0.)
        player, events = self.player([start, start])
        self.candidates(player, {'middle': 2.8, 'ring': 1.9}, events)
        with patch.object(flow.continuous, 'inside_reset_region', return_value=True):
            self.assertTrue(player._one_rotation_reset())
        self.assertEqual(events, ['reset_check', 'probe_middle', 'probe_ring',
                                  'reset_candidates_checked', ('execute', 'ring', 2.)])
        player._edge_recovery.assert_not_called()

    def test_relaxed_fallback_compares_both_complete_candidates(self):
        start = (-30., 0., 0.)
        player, events = self.player([start, start])
        self.candidates(player, {'middle': 2.4, 'ring': 3.1}, events)
        with patch.object(flow.continuous, 'inside_reset_region', return_value=False), \
             patch.object(flow.continuous, 'inside_no_contact_region', return_value=True):
            self.assertTrue(player._one_rotation_reset())
        self.assertEqual(events, ['reset_check', 'probe_middle', 'probe_ring',
                                  'reset_candidates_checked', ('execute', 'middle', 4.)])
        player._edge_recovery.assert_not_called()

    def test_four_mm_or_no_safe_path_stops_without_motion(self):
        start = (-30., 0., 0.)
        for values in ({'middle': 4., 'ring': None}, {'middle': None, 'ring': None}):
            player, events = self.player([start, start])
            self.candidates(player, values, events)
            player._request_guard_release = Mock()
            with patch.object(flow.continuous, 'inside_no_contact_region', return_value=True):
                with self.assertRaises(flow.ResetCandidatesExhausted):
                    player._one_rotation_reset()
            player._execute_reset_candidate.assert_not_called()
            player._request_guard_release.assert_not_called()

    def test_edge_action_replans_once_and_then_selects_best(self):
        for after in [(-70., 0., 0.), (-79.5, 3., 1.)]:
            with self.subTest(after=after):
                start = (-80., 0., 0.)
                player, events = self.player([start, start, after, after, after])
                self.candidates(player, {'middle': 3.3, 'ring': 2.6}, events)
                with patch.object(flow.continuous, 'inside_no_contact_region', return_value=False):
                    self.assertFalse(player._one_rotation_reset())
                    self.assertTrue(player._one_rotation_reset())
                player._edge_recovery.assert_called_once()
                self.assertEqual(player._probe_reset_candidates.call_count, 2)
                self.assertEqual(events[-1], ('execute', 'ring', 4.))

    def test_tracking_failure_does_not_try_another_motion(self):
        start = (-50., 30., 0.)
        player, events = self.player([start, start])
        self.candidates(player, {'middle': 1.5, 'ring': 1.6}, events)
        player._execute_reset_candidate.side_effect = ResetTrackingError('feedback failed')
        with patch.object(flow.continuous, 'inside_reset_region', return_value=True):
            with self.assertRaises(ResetTrackingError):
                player._one_rotation_reset()
        self.assertEqual(events, ['reset_check', 'probe_middle', 'probe_ring', 'reset_candidates_checked'])
        player._edge_recovery.assert_not_called()

    def test_flip_reset_plans_nearest_without_face_goal(self):
        pose = (-50., 30., 37.)
        player, events = self.player([pose, pose])
        player.current_policy_name = flow.FLIP
        player.expected_face = 'D'
        player.expected_yaw = math.pi
        player.vision = SimpleNamespace(face=Mock(side_effect=AssertionError('face goal read during reset')))
        self.candidates(player, {'middle': 1.}, events)
        with patch.object(flow.rospy, 'is_shutdown', return_value=False):
            self.assertTrue(player._one_rotation_reset())
        player.vision.face.assert_not_called()
        self.assertEqual(events[-1], ('execute', 'middle', 2.))

    def test_flip_reset_nearest_failure_holds_without_release(self):
        pose = (-32., 28., -30.)
        player, _ = self.player([pose] * 2)
        player.current_policy_name = flow.FLIP
        player.expected_face = 'F'
        player.expected_yaw = math.radians(-90.)
        player.vision = SimpleNamespace(latest_cube=Mock(return_value=cube(pose)),
                                        face=Mock(return_value=(math.radians(-30.), 1.)))
        player._probe_reset_candidates = Mock(return_value=[])
        player._execute_reset_candidate = Mock()
        player._request_guard_release = Mock()
        with patch.object(flow.rospy, 'is_shutdown', return_value=False), \
             patch.object(flow.continuous, 'inside_no_contact_region', return_value=True):
            with self.assertRaises(flow.ResetCandidatesExhausted):
                player._one_rotation_reset()
        self.assertEqual(player._probe_reset_candidates.call_count, 1)
        player._execute_reset_candidate.assert_not_called()
        player._request_guard_release.assert_not_called()

    def test_flip_rechecks_current_face_and_target_yaw(self):
        player, _ = self.player()
        player.trial_target, player.tolerance_faces = flow.continuous.load_tolerance(flow.continuous.FLIP_REGION)
        player._observe_cube = Mock(return_value=cube(player.trial_target))
        player.vision = SimpleNamespace(latest_cube=Mock(return_value=cube((-48., 40., 0.))),
                                        face=Mock(return_value=(math.pi / 2., 1.)))
        player.expected_face = 'A'
        player.expected_yaw = 0.
        player.yaw_tolerance = .2
        with patch.object(flow.rospy, 'is_shutdown', return_value=False), \
             patch.object(flow.rospy, 'logwarn_throttle'), \
             patch.object(flow.continuous.ContinuousTrialPlayer, '_flip', return_value='done') as flip:
            with self.assertRaises(flow.NeedRotation):
                player._flip()
            flip.assert_not_called()
            player.vision.face.return_value = (.15, 1.)
            self.assertEqual(player._flip(), 'done')
            flip.assert_called_once()
            player.vision.face.return_value = (math.pi / 4., 1.)
            with self.assertRaises(flow.NeedRotation):
                player._flip()
            player.vision.face.side_effect = [flow.VisionUnavailable('lost'), None, (.01, 1.)]
            with patch.object(flow.time, 'sleep'):
                self.assertEqual(player._flip(), 'done')
            player._observe_cube.return_value = cube((0., 0., 0.))
            player.vision.latest_cube.return_value = cube((0., 0., 0.))
            player.vision.face.side_effect = None
            player.vision.face.return_value = (0., 1.)
            with self.assertRaises(flow.RecheckFlip):
                player._flip()

    def test_pose_loss_waits_for_fresh_valid_pose_without_releasing(self):
        player, _ = self.player()
        player._observe_cube = flow.FullFlowPlayer._observe_cube.__get__(player)
        player._request_guard_release = Mock()
        low = list(cube((-48., 40., 0.)))
        low[2] = .02
        valid = cube((-48., 40., 0.))
        with patch.object(flow.continuous, 'fresh_world_cube', side_effect=[None, low, valid]), \
             patch.object(flow.rospy, 'is_shutdown', return_value=False), patch.object(flow.time, 'sleep'), \
             patch.object(flow.rospy, 'logwarn_throttle'):
            self.assertEqual(player._observe_cube('flip_check'), valid)
        player._request_guard_release.assert_not_called()
        self.assertEqual([c.kwargs.get('decision', c.args[2] if len(c.args) > 2 else '')
                          for c in player._record.call_args_list], ['waiting_for_camera', 'camera_restored'])

    def test_middle_pose_race_retries_only_camera_failures(self):
        player, _ = self.player()
        player._observe_cube = Mock(return_value=cube((-48., 40., 0.)))
        valid = (cube((-48., 40., 0.)), np.zeros(16), np.zeros(16))
        with patch.object(flow.continuous.ContinuousTrialPlayer, '_middle_thumb_trial_start',
                          side_effect=[ResetTrackingError('方块位姿坐标系或时间无效；请检查相机识别'), valid]), \
             patch.object(flow.rospy, 'is_shutdown', return_value=False):
            result = player._middle_thumb_trial_start()
        self.assertEqual(result[0], valid[0])
        self.assertEqual(player._observe_cube.call_count, 2)
        with patch.object(flow.continuous.ContinuousTrialPlayer, '_middle_thumb_trial_start',
                          side_effect=ResetTrackingError('电机反馈未更新')):
            with self.assertRaisesRegex(ResetTrackingError, '电机反馈'):
                player._middle_thumb_trial_start()

    def test_ring_pose_waits_when_measured_height_is_unusable(self):
        player, _ = self.player()
        player._request_guard_release = Mock()
        valid = (np.asarray(cube((-48., 40., 0.))), 0.)
        with patch.object(flow.continuous.ContinuousTrialPlayer, 'read_supported_pose',
                          side_effect=[flow.CenteredPlanUnreachable('height'), valid]) as check, \
             patch.object(flow.rospy, 'is_shutdown', return_value=False), \
             patch.object(flow.rospy, 'logwarn_throttle'), patch.object(flow.time, 'sleep'):
            pose, angle = player.read_supported_pose()
        np.testing.assert_allclose(pose, valid[0])
        self.assertEqual(angle, 0.)
        self.assertTrue(all(call.kwargs == {'check_tilt': False} for call in check.call_args_list))
        player._request_guard_release.assert_not_called()

    def test_full_flow_accepts_tilt_but_waits_for_valid_height(self):
        player, _ = self.player()
        tilted = np.array([-.05, .03, .089, math.sin(math.radians(15.) / 2.),
                           0., 0., math.cos(math.radians(15.) / 2.)])
        low = tilted.copy()
        low[2] = .074
        player.read_cube = Mock(side_effect=[(low, 0.), (tilted, 0.)])
        player._request_guard_release = Mock()
        with patch.object(flow.rospy, 'is_shutdown', return_value=False), \
             patch.object(flow.rospy, 'logwarn_throttle'), patch.object(flow.time, 'sleep'):
            pose, yaw = player.read_supported_pose()
        np.testing.assert_array_equal(pose, tilted)
        self.assertEqual(yaw, 0.)
        self.assertEqual(player.read_cube.call_count, 2)
        player._request_guard_release.assert_not_called()

    def test_only_automatic_rotation_stop_returns_hand_normally(self):
        player, _ = self.player()
        player.current_policy_name = flow.ROTATE
        player.normal_rotation_stop = threading.Event()
        with patch.object(flow.agent_hw.MultiHardwarePlayer, 'preempt_cb', return_value='returned') as callback:
            with self.assertRaises(ResetActionPreempted):
                player.preempt_cb()
            callback.assert_not_called()
            player.normal_rotation_stop.set()
            self.assertEqual(player.preempt_cb(), 'returned')
            callback.assert_called_once_with(player)

    def test_rotation_control_uses_fresh_cube_and_pauses_on_missing_vision(self):
        player, _ = self.player()
        player.current_policy_name = flow.ROTATE
        original_proxy = Mock(side_effect=RuntimeError('stale object service'))
        player.object_state_proxy = original_proxy
        valid = cube((-48., 40., 0.))
        with patch.object(flow.agent_hw.MultiHardwarePlayer, 'check_hand_control_failed',
                          lambda instance: instance.object_state_proxy().pose):
            self.assertEqual(player.check_hand_control_failed(), valid)
        self.assertIs(player.object_state_proxy, original_proxy)
        original_proxy.assert_not_called()
        player.vision.latest_cube.return_value = None
        self.assertFalse(player._rotation_vision_allowed())
        self.assertFalse(player.rotation_vision_ready.is_set())
        player.vision.latest_cube.return_value = valid
        self.assertFalse(player._rotation_vision_allowed())  # face has not been rechecked yet
        with self.assertRaises(flow.RotationVisionPause):
            player.check_hand_control_failed()
        player.rotation_vision_stamp = time.monotonic()
        player.rotation_vision_ready.set()
        self.assertTrue(player._rotation_vision_allowed())

    def test_rotation_y_guard_latches_at_strictly_above_80_mm(self):
        player, _ = self.player()
        player.vision.latest_cube.return_value = cube((-48., 80., 0.))
        self.assertTrue(player._rotation_vision_allowed())
        player.vision.latest_cube.return_value = cube((-48., 80.001, 0.))
        self.assertFalse(player._rotation_vision_allowed())
        self.assertTrue(player.rotation_y_guard_triggered.is_set())
        self.assertAlmostEqual(player.rotation_y_guard_pose[1], .080001)
        player.vision.latest_cube.return_value = cube((-48., 30., 0.))
        player.rotation_vision_ready.set()
        self.assertFalse(player._rotation_vision_allowed())

    def test_rotation_y_guard_preempts_grasp_without_release_or_reset(self):
        player, _ = self.player()
        player.current_policy_name = flow.ROTATE
        player._action_server = Mock()
        player._action_server.is_preempt_requested.return_value = False
        player.vision.latest_cube.return_value = cube((-48., 81., 0.))
        with self.assertRaises(flow.RotationYGuardPreempted):
            flow.FullFlowPlayer._check_reset_interrupt(player, True)
        self.assertTrue(player.rotation_y_guard_triggered.is_set())
        player.rotation_y_guard_holding.set()
        player._action_server.is_preempt_requested.return_value = True
        player.rotation_deployed = threading.Event()
        player.normal_rotation_stop = threading.Event()
        player.smooth_move_time = .8
        player._require_rotation_start = Mock()
        player.grasp_commander = Mock()
        player.reset_hand = Mock()
        player._request_guard_release = Mock()
        with patch.object(flow.agent_hw.MultiHardwarePlayer, '_execute_cb',
                          side_effect=flow.RotationYGuardPreempted()):
            player._execute_cb(RunPolicyGoal(policy_name=flow.ROTATE))
        player._action_server.set_preempted.assert_called_once()
        player.reset_hand.assert_not_called()
        player._request_guard_release.assert_not_called()

    def test_rotation_y_guard_blocks_commands_until_hold_preemption(self):
        player, _ = self.player()
        player.current_policy_name = flow.ROTATE
        player.rotation_deployed = threading.Event()
        player.rotation_waiting = threading.Event()
        player.normal_rotation_stop = threading.Event()
        player._action_server = Mock()
        player._action_server.is_preempt_requested.return_value = False
        player._request_guard_release = Mock()
        player.reset_hand = Mock()
        command = Mock(return_value=True)
        publisher = Mock()
        publisher.get_num_connections.return_value = 1
        player.leap_hw = SimpleNamespace(command_joint_position=command, pub_joint=publisher)
        failures = []
        def deploy(instance, recorder):
            instance.leap_hw.command_joint_position([1] * 16)
            instance.vision.latest_cube.return_value = cube((-48., 81., 0.))
            instance.leap_hw.command_joint_position([2] * 16)
        def run():
            try:
                player._deploy_current_policy()
            except Exception as exc:
                failures.append(exc)
        with patch.object(flow.agent_hw.MultiHardwarePlayer, '_deploy_current_policy', deploy), \
             patch.object(flow.rospy, 'is_shutdown', return_value=False):
            worker = threading.Thread(target=run)
            worker.start()
            try:
                self.assertTrue(player.rotation_waiting.wait(2.))
                self.assertTrue(player.rotation_y_guard_triggered.is_set())
                self.assertEqual(command.call_count, 1)
                player.rotation_y_guard_holding.set()
                player._action_server.is_preempt_requested.return_value = True
                worker.join(2.)
                self.assertFalse(worker.is_alive())
            finally:
                player.rotation_y_guard_holding.set()
                player._action_server.is_preempt_requested.return_value = True
                worker.join(2.)
        self.assertEqual(failures, [])
        player._action_server.set_preempted.assert_called_once()
        player.reset_hand.assert_not_called()
        player._request_guard_release.assert_not_called()

    def test_deployment_checks_conflicts_and_driver_and_restores_method(self):
        player, _ = self.player()
        player.current_policy_name = flow.ROTATE
        player.rotation_deployed = threading.Event()
        command = Mock(return_value=True)
        publisher = Mock()
        publisher.get_num_connections.return_value = 1
        player.leap_hw = SimpleNamespace(command_joint_position=command, pub_joint=publisher)
        def deploy(instance, recorder):
            self.assertTrue(instance.rotation_deployed.is_set())
            return instance.leap_hw.command_joint_position([0.] * 16)
        with patch.object(flow.agent_hw.MultiHardwarePlayer, '_deploy_current_policy', deploy):
            self.assertTrue(player._deploy_current_policy())
            self.assertIs(player.leap_hw.command_joint_position, command)
            player._check_command_conflicts.assert_called()
            publisher.get_num_connections.return_value = 0
            player.rotation_vision_stamp = time.monotonic()
            player.rotation_vision_ready.set()
            with self.assertRaises(ResetTrackingError):
                player._deploy_current_policy()
            self.assertIs(player.leap_hw.command_joint_position, command)
            publisher.get_num_connections.return_value = 1
            command.return_value = False
            player.rotation_vision_stamp = time.monotonic()
            player.rotation_vision_ready.set()
            with self.assertRaises(ResetTrackingError):
                player._deploy_current_policy()

    def test_lost_vision_pauses_commands_then_reinitializes_policy(self):
        player, _ = self.player()
        player.current_policy_name = flow.ROTATE
        player.rotation_deployed = threading.Event()
        player.normal_rotation_stop = threading.Event()
        player._request_guard_release = Mock()
        player._action_server = Mock()
        player._action_server.is_preempt_requested.return_value = False
        command = Mock(return_value=True)
        publisher = Mock()
        publisher.get_num_connections.return_value = 1
        player.leap_hw = SimpleNamespace(command_joint_position=command, pub_joint=publisher)
        attempts = []
        failures = []
        def deploy(instance, recorder):
            attempts.append('init_policy_from_latest_feedback')
            instance.leap_hw.command_joint_position([len(attempts)] * 16)
            if len(attempts) == 1:
                instance.rotation_vision_ready.clear()
                instance.leap_hw.command_joint_position([99] * 16)
        def run():
            try:
                player._deploy_current_policy()
            except Exception as exc:
                failures.append(exc)
        with patch.object(flow.agent_hw.MultiHardwarePlayer, '_deploy_current_policy', deploy), \
             patch.object(flow.rospy, 'is_shutdown', return_value=False):
            worker = threading.Thread(target=run)
            worker.start()
            try:
                self.assertTrue(player.rotation_waiting.wait(2.))
                self.assertEqual(command.call_count, 1)
                time.sleep(.12)
                self.assertEqual(command.call_count, 1)
                player._request_guard_release.assert_not_called()
                player.rotation_vision_stamp = time.monotonic()
                player.rotation_vision_ready.set()
                worker.join(2.)
                self.assertFalse(worker.is_alive())
            finally:
                player.rotation_vision_stamp = time.monotonic()
                player.rotation_vision_ready.set()
                worker.join(2.)
        self.assertEqual(failures, [])
        self.assertEqual(len(attempts), 2)
        self.assertEqual([call.args[0][0] for call in command.call_args_list], [1, 2])
        self.assertIs(player.leap_hw.command_joint_position, command)


class CoordinatorTests(unittest.TestCase):
    def coordinator(self):
        player = Mock()
        player.rotation_target, player.rotation_faces = flow.load_rotation_region(flow.ROTATION_REGION)
        player.normal_rotation_stop = threading.Event()
        player.rotation_deployed = threading.Event()
        player.rotation_vision_ready = threading.Event()
        player.rotation_waiting = threading.Event()
        player.rotation_y_guard_triggered = threading.Event()
        player.rotation_y_guard_holding = threading.Event()
        player.rotation_y_guard_pose = None
        vision = Mock()
        client = Mock()
        view = Mock()
        view.poll.return_value = None
        coordinator = flow.FullFlowCoordinator(player, vision, client, view, .2, .5)
        return coordinator, player, vision, client

    def test_view_exit_prevents_sending_motion(self):
        c, player, _, client = self.coordinator()
        c.view.poll.return_value = 1
        with patch.object(flow.rospy, 'is_shutdown', return_value=False):
            with self.assertRaisesRegex(RuntimeError, '未发送动作'):
                c._send('RESET_HAND')
        player._check_command_conflicts.assert_not_called()
        client.send_goal.assert_not_called()

    def test_cancel_transport_failure_attempts_guard_release(self):
        c, player, _, client = self.coordinator()
        c.active = True
        client.cancel_goal.side_effect = OSError('connection lost')
        player._request_guard_release.return_value = (True, 'simulated release')
        c.abort_active()
        player._request_guard_release.assert_called_once()
        self.assertFalse(c.active)

    def test_reset_rotate_flip_and_reorient_after_reset_changes_angle(self):
        c, player, vision, _ = self.coordinator()
        desired = flow.DESIRED_YAW_DICT['A']['B']
        vision.wait_cube.side_effect = [cube((0., 0., 0.)), cube(player.rotation_target), cube(player.rotation_target)]
        vision.wait_face.side_effect = [(desired + 1., 1.)] * 3
        vision.face_after_flip.return_value = 'B'
        events = []
        def action(name):
            events.append(name)
            if name == flow.FLIP and events.count(flow.FLIP) == 1:
                return GoalStatus.ABORTED, flow.NEED_ROTATION + 'shifted'
            return GoalStatus.SUCCEEDED, ''
        c._run_action = action
        c._rotate = Mock(side_effect=lambda face, angle, tol: events.append(('rotate', face, angle, tol)) or True)
        with patch.object(flow.rospy, 'is_shutdown', return_value=False):
            c.execute_target('A', 'B')
        self.assertEqual(events, ['RESET_HAND', flow.ROTATION_RESET, ('rotate', 'A', desired, .2), flow.FLIP,
                                  ('rotate', 'A', desired, .2), flow.FLIP])
        vision.face_after_flip.assert_called_once_with('A', 'B')

    def test_aligned_face_skips_rotation_and_uses_fixed_flip(self):
        c, _, vision, _ = self.coordinator()
        desired = flow.DESIRED_YAW_DICT['A']['B']
        vision.wait_cube.return_value = cube((0., 0., 0.))
        vision.wait_face.return_value = (desired, 1.)
        vision.face_after_flip.return_value = 'B'
        c._run_action = Mock(return_value=(GoalStatus.SUCCEEDED, ''))
        c._rotate = Mock()
        with patch.object(flow.rospy, 'is_shutdown', return_value=False):
            c.execute_target('A', 'B')
        self.assertEqual([call.args[0] for call in c._run_action.call_args_list], ['RESET_HAND', flow.FLIP])
        c._rotate.assert_not_called()

    def test_target_uses_full_face_yaw_and_waits_for_hand_return(self):
        c, player, vision, client = self.coordinator()
        desired = -math.pi / 2
        vision.latest_cube.return_value = cube(player.rotation_target)
        vision.face.side_effect = [(0., 1.), (desired, 1.)]
        vision.control_failed.return_value = False
        client.wait_for_result.side_effect = [False, False, True]
        client.get_state.return_value = GoalStatus.PREEMPTED
        client.get_goal_status_text.return_value = ''
        client.send_goal.side_effect = lambda _: player.rotation_deployed.set()
        with patch.object(flow.rospy, 'is_shutdown', return_value=False):
            self.assertTrue(c._rotate('A', desired, .2))
        self.assertEqual(vision.face.call_count, 2)
        self.assertEqual(client.wait_for_result.call_count, 3)
        client.cancel_goal.assert_called_once()
        self.assertFalse(c.active)
        self.assertFalse(player.normal_rotation_stop.is_set())

    def test_rotation_y_guard_stops_before_waiting_for_face(self):
        c, player, vision, client = self.coordinator()
        vision.latest_cube.return_value = cube((-48., 80.1, 0.))
        client.wait_for_result.side_effect = [False, True]
        client.get_state.return_value = GoalStatus.PREEMPTED
        player._request_guard_release = Mock()
        def cancel():
            self.assertTrue(player.rotation_y_guard_holding.is_set())
            self.assertFalse(player.normal_rotation_stop.is_set())
        client.cancel_goal.side_effect = cancel
        with patch.object(flow.rospy, 'is_shutdown', return_value=False):
            self.assertFalse(c._rotate('A', -math.pi / 2, .2))
        vision.face.assert_not_called()
        client.cancel_goal.assert_called_once()
        player._request_guard_release.assert_not_called()
        self.assertFalse(player.rotation_y_guard_holding.is_set())
        self.assertFalse(c.active)
        self.assertEqual(player._record.call_args.args[0], 'rotation_y_guard')

    def test_latched_rotation_y_guard_stops_after_face_service_delay(self):
        c, player, vision, client = self.coordinator()
        vision.latest_cube.side_effect = [cube((-48., 30., 0.)), None]
        def face(_):
            player.rotation_y_guard_pose = cube((-48., 81., 0.))
            player.rotation_y_guard_triggered.set()
            return None
        vision.face.side_effect = face
        client.wait_for_result.side_effect = [False, True]
        client.get_state.return_value = GoalStatus.PREEMPTED
        with patch.object(flow.rospy, 'is_shutdown', return_value=False):
            self.assertFalse(c._rotate('A', -math.pi / 2, .2))
        client.cancel_goal.assert_called_once()
        vision.initial_face.assert_not_called()

    def test_rotation_y_guard_already_stopped_during_grasp_returns_to_main(self):
        c, player, _, client = self.coordinator()
        def action_stopped(_):
            player.rotation_y_guard_pose = cube((-48., 81., 0.))
            player.rotation_y_guard_triggered.set()
            return True
        client.wait_for_result.side_effect = action_stopped
        client.get_state.return_value = GoalStatus.PREEMPTED
        with patch.object(flow.rospy, 'is_shutdown', return_value=False):
            self.assertFalse(c._rotate('A', -math.pi / 2, .2))
        client.cancel_goal.assert_not_called()
        self.assertFalse(c.active)
        self.assertEqual(player._record.call_args.args[0], 'rotation_y_guard')

    def test_rotation_y_stop_returns_to_main_reset_logic(self):
        c, player, vision, _ = self.coordinator()
        desired = flow.DESIRED_YAW_DICT['A']['B']
        vision.wait_cube.side_effect = [cube(player.rotation_target), cube((-48., 81., 0.)),
                                        cube(player.rotation_target)]
        vision.wait_face.return_value = (desired + 1., 1.)
        vision.face_after_flip.return_value = 'B'
        events = []
        c._run_action = Mock(side_effect=lambda name: (events.append(name) or GoalStatus.SUCCEEDED, ''))
        c._rotate = Mock(side_effect=lambda *args: events.append('rotate') or events.count('rotate') > 1)
        with patch.object(flow.rospy, 'is_shutdown', return_value=False):
            self.assertEqual(c.execute_target('A', 'B'), 'B')
        self.assertEqual(events, ['RESET_HAND', 'rotate', flow.ROTATION_RESET, 'rotate', flow.FLIP])

    def test_rotation_detects_new_upward_face_and_returns_after_hand_reset(self):
        c, player, vision, client = self.coordinator()
        vision.latest_cube.return_value = cube(player.rotation_target)
        vision.face.return_value = None
        vision.initial_face.side_effect = ['F', 'F']
        client.send_goal.side_effect = lambda _: player.rotation_deployed.set()
        client.wait_for_result.side_effect = [False, True]
        client.get_state.return_value = GoalStatus.PREEMPTED
        client.get_goal_status_text.return_value = ''
        player._request_guard_release = Mock()
        with patch.object(flow.rospy, 'is_shutdown', return_value=False):
            with self.assertRaises(flow.UpwardFaceChanged) as changed:
                c._rotate('B', math.pi, .2)
        self.assertEqual(changed.exception.face, 'F')
        self.assertEqual(vision.initial_face.call_count, 2)
        client.cancel_goal.assert_called_once()
        player._request_guard_release.assert_not_called()

    def test_rotation_return_rechecks_upward_face(self):
        c, player, vision, client = self.coordinator()
        vision.latest_cube.return_value = cube(player.rotation_target)
        vision.face.return_value = (1., 1.)
        vision.wait_face.side_effect = flow.UpwardFaceChanged('F')
        client.send_goal.side_effect = lambda _: player.rotation_deployed.set()
        client.wait_for_result.side_effect = [False, True]
        client.get_state.return_value = GoalStatus.PREEMPTED
        client.get_goal_status_text.return_value = ''
        with patch.object(flow.rospy, 'is_shutdown', return_value=False):
            with self.assertRaises(flow.UpwardFaceChanged) as changed:
                c._rotate('B', 1., .2)
        self.assertEqual(changed.exception.face, 'F')
        client.cancel_goal.assert_called_once()

    def test_changed_upward_face_continues_cycle_from_actual_face(self):
        c, _, vision, _ = self.coordinator()
        vision.initial_face.return_value = 'B'
        targets = []
        def execute(current, target):
            targets.append((current, target))
            if len(targets) == 1:
                return 'F'
            raise StopIteration
        c.execute_target = execute
        with self.assertRaises(StopIteration):
            c.run()
        self.assertEqual(targets, [('B', 'C'), ('F', 'E')])

    def test_control_failure_keeps_action_active_for_emergency_cancel(self):
        c, player, vision, client = self.coordinator()
        client.send_goal.side_effect = lambda _: player.rotation_deployed.set()
        client.wait_for_result.side_effect = [False, True]
        client.get_goal_status_text.return_value = 'released'
        vision.control_failed.return_value = True
        vision.latest_cube.return_value = cube(player.rotation_target)
        vision.face.return_value = (0., 1.)
        with patch.object(flow.rospy, 'is_shutdown', return_value=False):
            with self.assertRaisesRegex(RuntimeError, '指尖位置异常'):
                c._rotate('A', 1., .2)
            self.assertTrue(c.active)
            c.abort_active()
        client.cancel_goal.assert_called_once()
        self.assertFalse(player.normal_rotation_stop.is_set())

    def test_lost_face_waits_then_rechecks_target_without_release(self):
        c, player, vision, client = self.coordinator()
        valid_cube = cube(player.rotation_target)
        client.send_goal.side_effect = lambda _: player.rotation_deployed.set()
        client.wait_for_result.side_effect = [False, False, False, True]
        client.get_state.return_value = GoalStatus.PREEMPTED
        client.get_goal_status_text.return_value = ''
        vision.latest_cube.side_effect = [None, None, valid_cube, valid_cube]
        vision.face.return_value = (1., 1.)
        vision.control_failed.return_value = False
        with patch.object(flow.rospy, 'is_shutdown', return_value=False):
            self.assertTrue(c._rotate('A', 1., .2))
        self.assertEqual([call.kwargs.get('decision', call.args[2] if len(call.args) > 2 else '')
                          for call in player._record.call_args_list], ['waiting', 'restored', 'reached'])
        client.cancel_goal.assert_called_once()
        player._request_guard_release.assert_not_called()

    def test_camera_wait_does_not_consume_rotation_timeout(self):
        c, player, vision, client = self.coordinator()
        valid_cube = cube(player.rotation_target)
        client.send_goal.side_effect = lambda _: player.rotation_deployed.set()
        polls = []
        def wait_result(_):
            polls.append(None)
            time.sleep(.03)
            return len(polls) > 9
        client.wait_for_result.side_effect = wait_result
        client.get_state.return_value = GoalStatus.PREEMPTED
        client.get_goal_status_text.return_value = ''
        vision.latest_cube.side_effect = [None] * 8 + [valid_cube, valid_cube]
        vision.face.return_value = (1., 1.)
        with patch.object(flow.rospy, 'is_shutdown', return_value=False), patch.object(flow, 'ROTATION_TIMEOUT_S', .1):
            self.assertTrue(c._rotate('A', 1., .2))
        player._request_guard_release.assert_not_called()

    def test_rotation_timeout_still_stops_active_goal(self):
        c, player, vision, client = self.coordinator()
        client.send_goal.side_effect = lambda _: player.rotation_deployed.set()
        client.wait_for_result.return_value = False
        with patch.object(flow.rospy, 'is_shutdown', return_value=False), patch.object(flow, 'ROTATION_TIMEOUT_S', -1.):
            with self.assertRaisesRegex(RuntimeError, '超过'):
                c._rotate('A', 1., .2)
        self.assertTrue(c.active)

    def test_original_face_up_after_flip_retries_target(self):
        c, _, vision, _ = self.coordinator()
        desired = flow.DESIRED_YAW_DICT['A']['B']
        vision.wait_cube.return_value = cube((0., 0., 0.))
        vision.wait_face.return_value = (desired, 1.)
        vision.face_after_flip.side_effect = ['A', 'B']
        c._run_action = Mock(return_value=(GoalStatus.SUCCEEDED, ''))
        with patch.object(flow.rospy, 'is_shutdown', return_value=False):
            c.execute_target('A', 'B')
        self.assertEqual([call.args[0] for call in c._run_action.call_args_list],
                         ['RESET_HAND', flow.FLIP, flow.FLIP])

    def test_plan_failure_aborts_before_flip(self):
        c, _, vision, _ = self.coordinator()
        vision.wait_cube.return_value = cube((0., 0., 0.))
        vision.wait_face.return_value = (0., 1.)
        c._run_action = Mock(side_effect=[(GoalStatus.SUCCEEDED, ''), (GoalStatus.ABORTED, 'no plan')])
        with patch.object(flow.rospy, 'is_shutdown', return_value=False):
            with self.assertRaisesRegex(RuntimeError, '旋转复位未完成'):
                c.execute_target('A', 'B')
        self.assertEqual([call.args[0] for call in c._run_action.call_args_list], ['RESET_HAND', flow.ROTATION_RESET])

    def test_exhausted_reset_is_reported_to_manual_wait(self):
        c, _, vision, _ = self.coordinator()
        vision.wait_cube.return_value = cube((0., 0., 0.))
        vision.wait_face.return_value = (0., 1.)
        c._run_action = Mock(side_effect=[(GoalStatus.SUCCEEDED, ''),
                                          (GoalStatus.ABORTED, flow.WAIT_FOR_ADJUSTMENT + 'none')])
        with patch.object(flow.rospy, 'is_shutdown', return_value=False):
            with self.assertRaises(flow.ManualResetNeeded):
                c.execute_target('A', 'B')

    def test_enter_after_manual_adjustment_restarts_without_release(self):
        player = Mock()
        player._full_flow_excluded_methods = {'middle'}
        player._ineffective_edge_cube = cube((-80., 0., 0.))
        coordinator = Mock()
        coordinator.run.side_effect = [flow.ManualResetNeeded('none'), None]
        with patch.object(flow.rospy, 'is_shutdown', return_value=False), \
             patch('builtins.input', return_value=''):
            flow.run_with_manual_retry(coordinator, player)
        self.assertEqual(coordinator.run.call_count, 2)
        self.assertEqual(player._full_flow_excluded_methods, set())
        self.assertIsNone(player._ineffective_edge_cube)
        player._request_guard_release.assert_not_called()
        self.assertEqual([call.kwargs['decision'] for call in player._record.call_args_list],
                         ['holding', 'restart'])


if __name__ == '__main__':
    unittest.main()
