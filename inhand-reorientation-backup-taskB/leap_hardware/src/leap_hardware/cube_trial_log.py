"""Log cube positions and operator ratings for interactive hand trials."""

import csv
from datetime import datetime
import math
from pathlib import Path
import sys
import time


CUBE_POSE_TIMEOUT = 3.0
CUBE_LOG_FIELDS = ("round", "phase", "status", "timestamp", "source_stamp_ros_s", "frame_id",
                   "x_mm", "y_mm", "z_mm", "manual_score")


def wait_for_cube_position(rospy, message_type):
    """Wait for a new world-frame cube center and return its stamp and XYZ in mm."""
    after = rospy.get_time()
    deadline = time.monotonic() + CUBE_POSE_TIMEOUT
    while not rospy.is_shutdown():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        try:
            message = rospy.wait_for_message("/object_transform", message_type, timeout=remaining)
        except rospy.ROSInterruptException:
            raise
        except rospy.ROSException:
            break
        stamp = message.header.stamp.to_sec()
        age = rospy.get_time() - stamp
        position = message.transform.translation
        xyz_mm = (position.x * 1000., position.y * 1000., position.z * 1000.)
        if (message.header.frame_id.lstrip("/") == "world" and stamp > 0 and stamp >= after and
                -.1 <= age <= .5 and all(math.isfinite(value) for value in xyz_mm)):
            return stamp, *xyz_mm
    return None


class CubeTrialLog:
    def __init__(self, directory, filename_prefix, rospy, message_type):
        self.rospy = rospy
        self.message_type = message_type
        self.round_number = 0
        self._awaiting_end = False
        self._rating_round = None
        directory = Path(directory).expanduser()
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / "{}_{:%Y%m%d_%H%M%S_%f}.csv".format(filename_prefix, datetime.now())
        self._file = self.path.open("x", encoding="utf-8", newline="")
        try:
            self._writer = csv.writer(self._file)
            self._writer.writerow(CUBE_LOG_FIELDS)
            self._file.flush()
        except OSError:
            self._file.close()
            raise
        print("方块起止位置和评分将记录到 {}。".format(self.path), flush=True)

    def _record(self, phase, sample=None, status="ok", manual_score=""):
        stamp, x, y, z = sample if sample is not None else ("", "", "", "")
        timestamp = datetime.now().astimezone().isoformat(timespec="milliseconds")
        self._writer.writerow((self.round_number, phase, status, timestamp, stamp,
                               "world" if sample is not None else "", x, y, z, manual_score))
        self._file.flush()

    def wait_for_next_round(self, prompt):
        """Start on Enter, with an optional rating for the completed round."""
        while not self.rospy.is_shutdown():
            options = "，输入 q 退出："
            if self._rating_round is not None:
                options = "，输入 1 再回车标记本轮效果很好，输入 q 退出："
            try:
                answer = input("\n" + prompt + options).strip().lower()
            except EOFError:
                return False
            if answer == "q":
                return False
            if answer == "1" and self._rating_round is not None:
                self._record("rating", manual_score=1)
                print("已将第 {} 轮标记为效果很好。".format(self._rating_round), flush=True)
                self._rating_round = None
                continue
            if answer:
                continue
            self._rating_round = None
            return True
        return False

    def start_round(self):
        self.round_number += 1
        sample = wait_for_cube_position(self.rospy, self.message_type)
        self._record("start", sample, status="ok" if sample is not None else "camera_unavailable")
        if sample is None:
            print("第 {} 轮在 {:g} 秒内未识别到方块起始位置，已跳过。".format(
                self.round_number, CUBE_POSE_TIMEOUT), flush=True)
            return False
        self._awaiting_end = True
        print("第 {} 轮方块起始 XYZ ({:.2f}, {:.2f}, {:.2f}) mm。".format(
            self.round_number, *sample[1:]), flush=True)
        return True

    def finish_round(self):
        sample = wait_for_cube_position(self.rospy, self.message_type)
        self._record("end", sample, status="ok" if sample is not None else "camera_unavailable")
        self._awaiting_end = False
        self._rating_round = self.round_number
        if sample is None:
            print("第 {} 轮结束后 {:g} 秒内未识别到方块，结束位置已留空。".format(
                self.round_number, CUBE_POSE_TIMEOUT), flush=True)
        else:
            print("第 {} 轮方块结束 XYZ ({:.2f}, {:.2f}, {:.2f}) mm。".format(
                self.round_number, *sample[1:]), flush=True)

    def abort_round(self, status):
        if self._awaiting_end:
            self._awaiting_end = False
            try:
                self._record("end", status=status)
            except OSError as exc:
                print("无法记录本轮结束状态 {}。".format(exc), file=sys.stderr, flush=True)

    def close(self):
        self._file.close()
