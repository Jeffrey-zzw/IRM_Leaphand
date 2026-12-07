"""Track sustained low fingertip centers using the policy's hand model."""

import math

import numpy as np

from leap_hardware.leaphand_pinocchio import LeapHandPinocchio


HEIGHT_LIMIT_M = 0.060
HEIGHT_LIMIT_DURATION = 0.5
FINGERTIPS = ("finger1_tip_center", "finger2_tip_center",
              "finger3_tip_center", "thumb_tip_center")

# The same conversion and joint ordering used by LeapHand.poll_joint_position
# and LeapHand.poll_fingertip_state in hardware_controller.py.
_REAL_TO_SIM = [1, 0, 2, 3, 12, 13, 14, 15, 5, 4, 6, 7, 9, 8, 10, 11]
_SIM_TO_FK = [0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15, 4, 5, 6, 7]


class FingertipHeightGuard:
    def __init__(self, model_path):
        self.kin = LeapHandPinocchio(model_path)
        self.frame_ids = [self.kin.model.getFrameId(name) for name in FINGERTIPS]
        if any(i >= len(self.kin.model.frames) for i in self.frame_ids):
            raise ValueError("手部模型缺少指尖中心坐标系")
        self.reset()

    def reset(self):
        self.below_since = [None] * len(FINGERTIPS)
        self.last_time = None

    def heights(self, motor_positions):
        positions = np.asarray(motor_positions, dtype=float)
        if positions.shape != (16,) or not np.all(np.isfinite(positions)):
            raise ValueError("指尖高度保护需要 16 个有效电机位置")
        sim = (positions - 3.14)[_REAL_TO_SIM]
        self.kin.updateFK("hand", sim[_SIM_TO_FK])
        heights = np.array([self.kin.data.oMf[i].translation[2] for i in self.frame_ids])
        if not np.all(np.isfinite(heights)):
            raise ValueError("指尖高度计算结果无效")
        return heights

    def update(self, motor_positions, sample_time):
        if not math.isfinite(sample_time) or (self.last_time is not None and sample_time < self.last_time):
            raise ValueError("指尖高度保护采样时间无效")
        heights = self.heights(motor_positions)
        self.last_time = sample_time
        violations = []
        for i, height in enumerate(heights):
            if height < HEIGHT_LIMIT_M:
                if self.below_since[i] is None:
                    self.below_since[i] = sample_time
                elapsed = sample_time - self.below_since[i]
                if elapsed >= HEIGHT_LIMIT_DURATION:
                    violations.append((FINGERTIPS[i], float(height), elapsed))
            else:
                self.below_since[i] = None
        return violations
