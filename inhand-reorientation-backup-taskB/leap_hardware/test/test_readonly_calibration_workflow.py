#!/usr/bin/env python3
"""Check calibration math, joint recordings and backups without hardware."""

import importlib.util
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from geometry_msgs.msg import TransformStamped
from leap_hardware.calibration_quality import evaluate_eye_on_base


SCRIPTS = Path(__file__).parents[1] / "scripts"


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, str(SCRIPTS / (name + ".py")))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


server = load_script("readonly_handeye_server")
finger = load_script("readonly_finger_joint_state")
reader = load_script("readonly_leap_position")


def pose(x=0.0, degrees=0.0):
    value = TransformStamped()
    value.transform.translation.x = x
    value.transform.rotation.z = math.sin(math.radians(degrees) / 2)
    value.transform.rotation.w = math.cos(math.radians(degrees) / 2)
    return value


class CalibrationWorkflowTest(unittest.TestCase):
    def test_consistency_reports_known_position_and_angle_scatter(self):
        samples = [{"robot": pose(), "optical": pose()} for _ in range(3)]
        samples.append({"robot": pose(), "optical": pose(0.008, 4.0)})
        result = evaluate_eye_on_base(samples, pose().transform)
        self.assertAlmostEqual(result["position_rms_mm"], math.sqrt(12), places=6)
        self.assertAlmostEqual(result["position_max_mm"], 6, places=6)
        self.assertAlmostEqual(result["orientation_rms_deg"], math.sqrt(3), places=6)
        # The SVD rotation mean is chordal, so it is only approximately 1°.
        self.assertAlmostEqual(result["orientation_max_deg"], 3, places=3)
        with self.assertRaises(ValueError):
            evaluate_eye_on_base(samples[:2], pose().transform)

    def test_motor_positions_are_recorded_with_timestamp_and_age(self):
        rad_per_tick = 2 * math.pi / 4096
        q = [tick * rad_per_tick - finger.LEAP_ZERO for tick in [1700, 1800, 1900, 2000]]
        record = server._joint_record([(9.80, q), (10.02, q)], 10.0)
        self.assertEqual(record["motor_ids"], [8, 9, 10, 11])
        self.assertEqual(record["encoder_ticks"], [1700, 1800, 1900, 2000])
        self.assertAlmostEqual(record["offset_from_robot_sample_ms"], 20)
        self.assertIsNone(server._joint_record([(9.0, q)], 10.0))

    def test_four_motor_reader_never_queries_other_motors_and_rejects_errors(self):
        class FakePacket:
            def __init__(self):
                self.ids = []
                self.error_id = None

            def readTxRx(self, motor_id, address, length):
                self.ids.append(motor_id)
                if motor_id == self.error_id:
                    return [0] * length, 0, 2
                data = [0] * length
                if address == 30:
                    data[0] = 1
                return data, 0, 0

        packet = FakePacket()
        packet.error_id = 1
        instance = reader.PositionReader(packet, [8, 9, 10, 11])
        self.assertEqual(len(instance.read()), 4)
        self.assertEqual(set(packet.ids), {8, 9, 10, 11})
        packet.error_id = 9
        with self.assertRaisesRegex(reader.ReadOnlyError, "magnetic encoder"):
            instance.read()

    def test_backup_contains_paired_transforms_and_joint_values(self):
        with tempfile.TemporaryDirectory() as directory:
            instance = object.__new__(server.BackedUpHandeyeServer)
            instance.started = "test"
            instance.parameters = SimpleNamespace(eye_on_hand=False, robot_base_frame="palm_lower")
            instance.sampler = SimpleNamespace(get_samples=lambda: [{"robot": pose(), "optical": pose(0.01)}])
            instance.joint_records = [{"motor_ids": [8, 9, 10, 11], "encoder_ticks": [1, 2, 3, 4]}]
            instance.computation = None
            instance.restored_from = None
            instance.backup_path = Path(directory) / "samples.json"
            instance._save_backup()
            data = json.loads(instance.backup_path.read_text())
            self.assertEqual(len(data["fingertip_from_palm"]), 1)
            self.assertEqual(data["camera_from_tag"][0]["translation"][0], 0.01)
            self.assertEqual(data["motor_positions"][0]["encoder_ticks"], [1, 2, 3, 4])
            self.assertIsNone(data["computed_candidate_not_applied"])

    def test_compute_display_labels_internal_scatter(self):
        from rqt_easy_handeye.rqt_easy_handeye import RqtHandeyeCalibration

        class Box:
            def __init__(self):
                self.value = None
            def setEnabled(self, value):
                self.value = value
            def setPlainText(self, value):
                self.value = value

        widget = SimpleNamespace(computeButton=Box(), saveButton=Box(), outputBox=Box())
        result = SimpleNamespace(valid=True, calibration=SimpleNamespace(transform=pose()))
        fake = SimpleNamespace(_widget=widget, client=SimpleNamespace(compute_calibration=lambda: result))
        quality = {"algorithm": "OpenCV/Park", "sample_count": 4,
                   "position_rms_mm": 4.2, "position_max_mm": 7.1,
                   "orientation_rms_deg": 2.8, "orientation_max_deg": 5.0,
                   "task_center_xy_mm": 5.0, "task_center_yaw_deg": 5.7}
        with patch("rospy.get_param", return_value=quality), patch("rospy.get_namespace", return_value="/test/"):
            RqtHandeyeCalibration.handle_compute_calibration(fake)
        self.assertIn("4.2 mm", widget.outputBox.value)
        self.assertIn("不是独立绝对误差", widget.outputBox.value)
        self.assertIn("XY 居中阈值 5.0 mm", widget.outputBox.value)
        self.assertIn("不是标定合格线", widget.outputBox.value)
        self.assertTrue(widget.saveButton.value)

    def test_missing_camera_tag_is_shown_as_sampling_failure(self):
        import rospy
        from rqt_easy_handeye.rqt_easy_handeye import RqtHandeyeCalibration

        class Box:
            value = ""
            def setPlainText(self, value):
                self.value = value

        def fail():
            raise rospy.ServiceException("missing tag TF")

        output = Box()
        fake = SimpleNamespace(_widget=SimpleNamespace(outputBox=output),
                               client=SimpleNamespace(take_sample=fail))
        RqtHandeyeCalibration.handle_take_sample(fake)
        self.assertIn("目标标签持续可见", output.value)
        self.assertIn("missing tag TF", output.value)


if __name__ == "__main__":
    unittest.main()
