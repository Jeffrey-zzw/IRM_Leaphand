"""Load the previously selected 16-motor fixed-flip trajectory."""

import csv
import json
import math
from pathlib import Path


DEFAULT_TRAJECTORY = (Path.home() / "irm-hand-driver-main/scripts/trajectories/"
                      "fixed_flip_candidate7_thumb_hold_20261126_224920.csv")


def load_fixed_flip(path=DEFAULT_TRAJECTORY, limits=None):
    """Return the nominal starting ticks and original timestamped frames."""
    path = Path(path).expanduser()
    with path.with_suffix(".json").open(encoding="utf-8") as handle:
        metadata = json.load(handle)
    if metadata.get("motor_ids") != list(range(16)):
        raise ValueError("固定翻转轨迹必须包含按 0–15 排列的全部电机")
    initial = [int(metadata["initial_feedback"][str(i)]["position_ticks"]) for i in range(16)]
    frames = []
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            timestamp = float(row["relative_s"])
            ticks = [int(row["id{}_target_ticks".format(i)]) for i in range(16)]
            if (not math.isfinite(timestamp) or timestamp < 0 or
                    (frames and timestamp <= frames[-1][0])):
                raise ValueError("固定翻转轨迹的时间戳无效")
            frames.append((timestamp, ticks))
    if (len(frames) < 2 or abs(frames[0][0]) > 1e-6 or
            len(frames) != int(metadata["frame_count"]) or
            abs(frames[-1][0] - float(metadata["duration_s"])) > 1e-6):
        raise ValueError("固定翻转轨迹与元数据不一致")
    for ticks in [initial] + [frame[1] for frame in frames]:
        for motor_id, tick in enumerate(ticks):
            if not 0 <= tick <= 4095:
                raise ValueError("固定翻转轨迹中 {} 号电机目标无效".format(motor_id))
            if limits is not None:
                angle = (tick - 2048) * 360. / 4096.
                if not limits[motor_id][0] <= angle <= limits[motor_id][1]:
                    raise ValueError("固定翻转轨迹中 {} 号电机目标超出当前范围".format(motor_id))
    return initial, frames
