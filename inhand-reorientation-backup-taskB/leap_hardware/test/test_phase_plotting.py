#!/usr/bin/env python3
"""Check phase boundaries and carried-forward commands with synthetic data."""

import importlib.util
import math
import os
from pathlib import Path
import tempfile
import unittest


script = os.path.join(os.path.dirname(__file__), '..', 'scripts', 'plot_motor_session.py')
spec = importlib.util.spec_from_file_location('phase_plot_test', script)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class PhasePlotTest(unittest.TestCase):
    def test_centered_reset_fixed_flip_has_separate_phases(self):
        times = [float(i) for i in range(8)]
        feedback = {i: [times[:], [0.0] * len(times), [0.0] * len(times)] for i in range(16)}
        commands = {i: [times[:], [0.0] * len(times)] for i in range(16)}
        events = [
            (1., 'action', '动作开始: RESET_OBJECT_CENTERED_FIXED_FLIP - 双指复位后执行固定翻转'),
            (2., 'action', '方块复位(双指): 步骤 2/6，手指到达方块两侧'),
            (3., 'action', '固定翻转: 手指移动到轨迹起始姿态'),
            (4., 'action', '策略运行: FIXED_FLIP，开始按原时间发送固定翻转轨迹'),
            (5., 'action', '手部复位: 正在发送抓取准备姿态'),
            (6., 'action', '动作分支结束: RESET_OBJECT_CENTERED_FIXED_FLIP，正在报告动作结果'),
        ]
        phases = module.find_phases(events, feedback, commands)
        self.assertEqual([phase['name'] for phase in phases], [
            'STARTUP', 'RESET_OBJECT_CENTERED_FIXED_FLIP_STEP_1', 'RESET_OBJECT_CENTERED_FIXED_FLIP_STEP_2',
            'FIXED_FLIP_PREPARE', 'FIXED_FLIP', 'FIXED_FLIP_RETURN',
        ])

    def test_splits_action_grasp_policy_return_and_reset_steps(self):
        times = [0.0, 1.0, 10.0, 11.0, 12.0, 13.0, 15.0, 18.0,
                 20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 27.0, 29.0, 30.0]
        feedback = {i: [times[:], [0.0] * len(times), [0.0] * len(times)] for i in range(16)}
        commands = {i: [times[:], [0.0] * len(times)] for i in range(16)}
        events = [
            (10.0, 'action', '动作开始: RESET_HAND - 手部回到抓取准备姿态'),
            (12.0, 'action', '动作分支结束: RESET_HAND，正在报告动作结果'),
            (13.0, 'action', '动作开始: ROT_CW - 顺时针旋转方块'),
            (15.0, 'action', '策略运行: ROT_CW 抓取目标已发送，开始神经网络控制'),
            (18.0, 'action', '手部复位: 正在发送抓取准备姿态'),
            (20.0, 'action', '动作开始: RESET_OBJECT_ROT - 为旋转调整方块位置'),
            (20.01, 'action', '方块复位(ROT): 步骤 1/4，手部回到准备姿态'),
            (21.0, 'action', '方块复位(ROT): 步骤 2/4，向当前方块位置移动'),
            (22.0, 'action', '方块复位(ROT): 步骤 3/4，向目标位置发送抓取姿态'),
            (23.0, 'action', '方块复位(ROT): 步骤 4/4，手部回到准备姿态'),
            (24.0, 'action', '动作分支结束: RESET_OBJECT_ROT，正在报告动作结果'),
            (25.0, 'action', '动作开始: FLIP_OUT - 向外翻转方块'),
            (27.0, 'action', '策略运行: FLIP_OUT 抓取目标已发送，开始神经网络控制'),
            (29.0, 'guard_stop', 'test stop'),
        ]
        phases = module.find_phases(events, feedback, commands)
        self.assertEqual([phase['name'] for phase in phases], [
            'STARTUP', 'RESET_HAND', 'ROT_CW_GRASP', 'ROT_CW', 'ROT_CW_RETURN',
            'RESET_OBJECT_ROT_STEP_1', 'RESET_OBJECT_ROT_STEP_2',
            'RESET_OBJECT_ROT_STEP_3', 'RESET_OBJECT_ROT_STEP_4', 'FLIP_OUT_GRASP', 'FLIP_OUT',
        ])
        self.assertEqual((phases[1]['start'], phases[1]['end']), (10.0, 12.0))
        self.assertEqual((phases[-1]['start'], phases[-1]['end']), (27.0, 29.0))

    def test_previous_target_is_carried_across_phase_boundary(self):
        times, values = module.clip_commands([[0.0, 2.0, 4.0], [10, 20, 30]], 3.0, 5.0)
        self.assertEqual(times, [0.0, 1.0, 2.0])
        self.assertEqual(values, [20, 30, 30])
        times, values = module.clip_commands([[4.0], [30]], 3.0, 5.0)
        self.assertEqual(times, [1.0, 2.0])
        self.assertEqual(values, [30, 30])

    def test_missing_phase_events_do_not_guess(self):
        feedback = {i: [[0.0, 10.0], [0, 0], [0, 0]] for i in range(16)}
        commands = {i: [[1.0, 9.0], [0, 0]] for i in range(16)}
        self.assertEqual(module.find_phases([], feedback, commands), [])

    def test_acceleration_uses_elapsed_time_and_does_not_bridge_gaps(self):
        times, values = module.estimate_acceleration([0.0, 0.05, 0.10, 0.8, 0.85],
                                                     [0.0, 10.0, 20.0, 100.0, 110.0])
        self.assertAlmostEqual(times[0], 0.025)
        self.assertAlmostEqual(values[0], 200.0)
        self.assertAlmostEqual(values[1], 200.0)
        self.assertTrue(math.isnan(values[2]))
        self.assertAlmostEqual(values[3], 200.0)

    def test_target_velocity_and_acceleration_from_irregular_position_samples(self):
        times = [0.0, 0.08, 0.21, 0.36]
        positions = [2 * t * t + 3 * t + 1 for t in times]
        (v_times, velocities), (a_times, accelerations) = module.position_dynamics(times, positions)
        for time, velocity in zip(v_times, velocities):
            self.assertAlmostEqual(velocity, 4 * time + 3)
        self.assertEqual(len(a_times), 2)
        for acceleration in accelerations:
            self.assertAlmostEqual(acceleration, 4.0)

    def test_derivative_does_not_use_synthetic_held_command_points(self):
        commands = [[0.0, 0.2, 0.4, 0.6], [0.0, 2.0, 4.0, 6.0]]
        real_times, real_positions = module.clip_feedback(commands, 0.1, 0.5)
        velocity, acceleration = module.position_dynamics(real_times, real_positions)
        self.assertEqual(len(velocity[0]), 1)
        self.assertAlmostEqual(velocity[1][0], 10.0)
        self.assertEqual(acceleration, ([], []))

    def test_windowed_derivative_preserves_slope_and_does_not_cross_gap(self):
        times = [0.0, 0.05, 0.1, 0.2, 0.9, 1.0]
        values = [3.0 + 10 * t for t in times]
        result_times, derivatives = module.windowed_difference(times, values, window_s=0.2)
        self.assertEqual(result_times, times)
        for derivative in derivatives:
            self.assertAlmostEqual(derivative, 10.0)
        raw = module.windowed_difference(times, values, window_s=0)
        expected = module.finite_difference(times, values)
        self.assertEqual(raw[0], expected[0])
        self.assertTrue(math.isnan(raw[1][3]))
        self.assertAlmostEqual(raw[1][0], expected[1][0])

    def test_three_curves_have_the_correct_source_for_speed_and_acceleration(self):
        times = [0.0, 0.1, 0.2, 0.3, 0.4]
        host_position = [4 * t * t for t in times]
        internal_position = [t * t for t in times]
        actual_speed = [6 * t for t in times]
        result = module.dynamics_series(times, internal_position, actual_speed,
                                        times, host_position, window_s=0)
        host_v, internal_v, actual_v = result['velocity']
        for time, value in zip(*host_v):
            self.assertAlmostEqual(value, 8 * time)
        for time, value in zip(*internal_v):
            self.assertAlmostEqual(value, 2 * time)
        self.assertEqual(actual_v, (times, actual_speed))
        host_a, internal_a, actual_a = result['acceleration']
        for value in host_a[1]:
            self.assertAlmostEqual(value, 8.0)
        for value in internal_a[1]:
            self.assertAlmostEqual(value, 2.0)
        for value in actual_a[1]:
            self.assertAlmostEqual(value, 6.0)

    def test_setting_changes_and_special_zero_acceleration(self):
        changes = module.observed_changes([0.1, 0.2, 0.3, 0.4], [50, 50, 100, 100], [5, 5, 5, 0])
        self.assertEqual(changes, [(0.1, 50, 5), (0.3, 100, 5), (0.4, 100, 0)])
        self.assertIn('raw=50/100', module.describe_limit(changes, 1))
        self.assertIn('最大加速度', module.describe_limit([(0.1, 50, 0)], 2))
        self.assertIn('219.6', module.describe_limit([(0.1, 50, 5)], 1))
        self.assertIn('43.95', module.describe_limit([(0.1, 50, 5)], 2))
        self.assertEqual(module.describe_limit([], 1), '未记录')

    def test_old_feedback_without_dynamics_keeps_position(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'motors.csv'
            path.write_text('motor_id,elapsed_s,position_deg\n0,1.0,42.0\n', encoding='utf-8')
            columns = ['elapsed_s', 'position_deg', 'velocity_deg_s', 'speed_raw', 'accel_raw']
            series = module.read_series(path, columns, optional_columns=columns[2:])[0]
        self.assertEqual(series[0], [1.0])
        self.assertEqual(series[1], [42.0])
        self.assertTrue(all(math.isnan(values[0]) for values in series[2:]))


if __name__ == '__main__':
    unittest.main()
