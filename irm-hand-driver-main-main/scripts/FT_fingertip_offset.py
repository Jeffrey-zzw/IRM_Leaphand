#!/usr/bin/env python3
"""Generate a fixed trajectory with world XYZ fingertip offsets without motor I/O."""
import argparse
import copy
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import rospkg
from scipy.optimize import least_squares
from leap_hardware.leaphand_pinocchio import LeapHandPinocchio

from FT_flip_replay_test import FINGERTIP_OFFSET_DEFAULTS, load_trajectory, resolve_fingertip_offsets
from FT_sine_test import DEFAULT_LIMITS, load_limits


RAD_PER_TICK = 2 * math.pi / 4096
DEG_PER_TICK = 360. / 4096
ZERO_OFFSET = 3.14159  # Same conversion as the hardware/RViz controller.


def compensate(source, output, index_y_mm, ring_y_mm, limits_path, *,
               index_x_mm=0., index_z_mm=0., ring_x_mm=0., ring_z_mm=0.,
               thumb_x_mm=0., thumb_y_mm=0., thumb_z_mm=0.):
    source, output = Path(source).expanduser().resolve(), Path(output).expanduser().resolve()
    if output == source or output.with_suffix('.json') == source.with_suffix('.json'):
        raise ValueError('输出文件不能覆盖原始轨迹')
    offsets = (('index', 'finger0', (index_x_mm, index_y_mm, index_z_mm)),
               ('ring', 'finger2', (ring_x_mm, ring_y_mm, ring_z_mm)),
               ('thumb', 'thumb', (thumb_x_mm, thumb_y_mm, thumb_z_mm)))
    if not all(math.isfinite(value) for _, _, xyz_mm in offsets for value in xyz_mm):
        raise ValueError('补偿值必须是有限数值')
    frames, metadata, initial = load_trajectory(source)
    if metadata['motor_ids'] != list(range(16)):
        raise ValueError('指尖补偿需要按 0–15 排列的完整 16 电机轨迹')
    limits = load_limits(limits_path)
    model_path = Path(rospkg.RosPack().get_path('my_robot_description')) / 'urdf/leaphand.urdf'
    kin = LeapHandPinocchio(str(model_path))
    try:
        order = np.array([int(name.split('_')[-1]) for name in list(kin.model.names)[1:]])
    except ValueError as exc:
        raise ValueError('机械手模型的关节名称无效') from exc
    if len(order) != 16 or set(order.tolist()) != set(range(16)):
        raise ValueError('机械手模型不是预期的 16 电机关节')

    original = np.array([[initial[i] for i in range(16)]] +
                        [[frame['targets'][i] for i in range(16)] for frame in frames], dtype=int)
    adjusted = original.copy()
    diagnostics = {}
    for label, finger, xyz_mm in offsets:
        diagnostic = {'requested_xyz_mm': list(xyz_mm), 'requested_y_mm': xyz_mm[1]}
        diagnostics[label] = diagnostic
        if not any(xyz_mm):
            diagnostic.update(achieved_xyz_mm_range=[[0., 0.] for _ in xyz_mm], achieved_y_mm_range=[0., 0.],
                              max_xyz_error_mm=0., max_xz_drift_mm=[0., 0.], max_adjacent_joint_change_deg=0.)
            continue
        offset = np.asarray(xyz_mm, dtype=float) / 1000.
        indices = np.asarray(kin.part_joints_id[finger], dtype=int)
        ids = order[indices]
        low_ticks = np.array([max(0, math.ceil(2048 + limits[int(i)][0] / DEG_PER_TICK)) for i in ids])
        high_ticks = np.array([min(4095, math.floor(2048 + limits[int(i)][1] / DEG_PER_TICK)) for i in ids])
        lower = low_ticks * RAD_PER_TICK - ZERO_OFFSET
        upper = high_ticks * RAD_PER_TICK - ZERO_OFFSET
        if np.any(upper - lower <= 1e-7):
            raise ValueError('{} 的电机范围无效'.format(label))
        previous = None
        achieved, errors, steps = [], [], []
        for index, ticks in enumerate(original):
            # Keep a stationary thumb at one compensated target across successive frames.
            if finger == 'thumb' and index > 0 and np.array_equal(ticks[ids], original[index - 1, ids]):
                adjusted[index, ids] = adjusted[index - 1, ids]
                continue
            raw = ticks[order] * RAD_PER_TICK - ZERO_OFFSET
            baseline = raw[indices]
            origin = kin.getTcpGlobalPose(finger, baseline)[0].copy()
            target = origin + offset
            last = baseline if previous is None else previous

            def residual(q):
                position = kin.getTcpGlobalPose(finger, q)[0].copy()
                # Millimeters for position; also limit the largest joint change.
                return np.r_[(position - target) * 1000., 4. * (q - baseline),
                             2. * (q - last), 6. * np.max(np.abs(q - baseline))]

            candidates = []
            for seed in (baseline, last):
                result = least_squares(residual, np.clip(seed, lower + 1e-8, upper - 1e-8),
                                       bounds=(lower, upper), max_nfev=80,
                                       ftol=1e-6, xtol=1e-6, gtol=1e-6)
                if np.isfinite(result.x).all() and np.isfinite(result.cost):
                    candidates.append(result)
            if not candidates:
                raise ValueError('{} 无法计算有限的补偿关节值'.format(label))
            best = min(candidates, key=lambda result: result.cost)
            new_ticks = np.rint((best.x + ZERO_OFFSET) / RAD_PER_TICK).astype(int)
            new_ticks = np.clip(new_ticks, low_ticks, high_ticks)
            quantized = new_ticks * RAD_PER_TICK - ZERO_OFFSET
            position = kin.getTcpGlobalPose(finger, quantized)[0].copy()
            adjusted[index, ids] = new_ticks
            achieved.append((position - origin) * 1000.)
            errors.append(float(np.linalg.norm(position - target) * 1000.))
            if previous is not None:
                steps.append(float(np.max(np.abs(quantized - previous)) * 180. / math.pi))
            previous = quantized
        achieved = np.asarray(achieved)
        ranges = np.column_stack((achieved.min(axis=0), achieved.max(axis=0))).tolist()
        diagnostic.update({
            'achieved_xyz_mm_range': ranges,
            'achieved_y_mm_range': ranges[1],
            'max_xyz_error_mm': max(errors),
            'max_xz_drift_mm': [float(np.max(np.abs(achieved[:, i] - xyz_mm[i]))) for i in (0, 2)],
            'max_adjacent_joint_change_deg': max(steps, default=0.),
        })

    output.parent.mkdir(parents=True, exist_ok=True)
    with source.open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        rows, fields = list(reader), reader.fieldnames
    for row, ticks in zip(rows, adjusted[1:]):
        for i in range(16):
            row['id{}_target_ticks'.format(i)] = int(ticks[i])
            degree_column = 'id{}_target_deg'.format(i)
            if degree_column in row:
                row[degree_column] = '{:.6f}'.format((ticks[i] - 2048) * DEG_PER_TICK)
    with output.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    metadata = copy.deepcopy(metadata)
    for i, ticks in enumerate(adjusted[0]):
        metadata['initial_feedback'][str(i)]['position_ticks'] = int(ticks)
        if ticks != original[0, i]:
            metadata['initial_feedback'][str(i)]['position_source'] = 'original nominal start with fingertip compensation'
    metadata['command_range_deg'] = {
        str(i): [float((adjusted[:, i].min() - 2048) * DEG_PER_TICK),
                 float((adjusted[:, i].max() - 2048) * DEG_PER_TICK)] for i in range(16)}
    metadata['fingertip_offset_compensation'] = {
        'frame': 'world', 'source_file': str(source),
        'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'fingers': diagnostics,
    }
    output.with_suffix('.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    delta = np.max(np.abs(adjusted - original), axis=0) * DEG_PER_TICK
    motor_id = int(np.argmax(delta))
    for label, name in (('index', '食指'), ('ring', '无名指'), ('thumb', '拇指')):
        item = diagnostics[label]
        requested = '，'.join('{} {:+.2f}'.format(axis, value) for axis, value in zip('XYZ', item['requested_xyz_mm']))
        achieved = '，'.join('{} {:+.2f}～{:+.2f}'.format(axis, *bounds)
                           for axis, bounds in zip('XYZ', item['achieved_xyz_mm_range']))
        print('{}世界坐标偏置目标 {} mm。模型实际 {} mm，最大空间误差 {:.2f} mm。'.format(
            name, requested, achieved, item['max_xyz_error_mm']), flush=True)
    print('相对原轨迹最大关节目标变化：ID {}，{:.1f}°。'.format(motor_id, delta[motor_id]), flush=True)
    return diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trajectory', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    for name in FINGERTIP_OFFSET_DEFAULTS:
        parser.add_argument('--' + name.replace('_', '-'), type=float, metavar='MM')
    parser.add_argument('--limits', type=Path, default=DEFAULT_LIMITS)
    args = parser.parse_args()
    offsets = resolve_fingertip_offsets(args) or FINGERTIP_OFFSET_DEFAULTS
    compensate(args.trajectory, args.output, limits_path=args.limits, **offsets)


if __name__ == '__main__':
    main()
