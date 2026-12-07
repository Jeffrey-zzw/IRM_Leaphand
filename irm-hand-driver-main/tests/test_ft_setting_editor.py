import os
from pathlib import Path
import pty
import subprocess
import sys
import threading
import unittest
from unittest import mock

from test_ft_motor_test import SerialEmulator

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import FT_setting_editor as editor


class SettingEditorTest(unittest.TestCase):
    def test_selection_accepts_multiple_ids_and_all(self):
        with mock.patch("builtins.input", side_effect=["20,20", "20 99", "20, 22"]), \
             mock.patch("builtins.print"):
            self.assertEqual(editor.select_motors_from_list([20, 21, 22]), [20, 22])
        with mock.patch("builtins.input", return_value="all"), mock.patch("builtins.print"):
            self.assertEqual(editor.select_motors_from_list([20, 21, 22]), [20, 21, 22])
        with mock.patch("builtins.input", return_value="q"), mock.patch("builtins.print"):
            self.assertIsNone(editor.select_motors_from_list([20]))

    def test_failed_release_aborts_before_calibration(self):
        packet = mock.Mock()
        packet.syncWriteTxOnly.return_value = editor.COMM_SUCCESS
        packet.read1ByteTxRx.side_effect = [(0, editor.COMM_SUCCESS, 0), (1, editor.COMM_SUCCESS, 0)]
        with mock.patch.object(editor, "check_secondary_ids"), \
             mock.patch("builtins.input") as input_mock, mock.patch("builtins.print"):
            editor.calibrate_motors(packet, [20, 21], [20, 21])
        input_mock.assert_not_called()
        packet.unLockEprom.assert_not_called()
        packet.txRxPacket.assert_not_called()

    def test_secondary_id_collision_aborts_before_release(self):
        packet = mock.Mock()
        packet.read1ByteTxRx.side_effect = [(20, editor.COMM_SUCCESS, 0),
                                          (20, editor.COMM_SUCCESS, 0)]
        with mock.patch("builtins.input") as input_mock, mock.patch("builtins.print") as output:
            editor.calibrate_motors(packet, [20], [20, 21])
        self.assertTrue(any("secondary ID 20 conflicts" in str(call) for call in output.call_args_list))
        input_mock.assert_not_called()
        packet.syncWriteTxOnly.assert_not_called()
        packet.unLockEprom.assert_not_called()

    def test_recenter_failure_attempts_relock_without_retry(self):
        packet = mock.Mock()
        packet.unLockEprom.return_value = (editor.COMM_SUCCESS, 0)
        packet.read1ByteTxRx.side_effect = [(0, editor.COMM_SUCCESS, 0), (1, editor.COMM_SUCCESS, 0)]
        packet.txRxPacket.return_value = ([], -6, 0)
        packet.LockEprom.return_value = (editor.COMM_SUCCESS, 0)
        with mock.patch.object(editor.time, "sleep"), mock.patch("builtins.print"):
            self.assertFalse(editor.calibrate_one_motor(packet, 20))
        packet.txRxPacket.assert_called_once()
        packet.LockEprom.assert_called_once_with(20)

    def test_uncertain_unlock_still_attempts_relock(self):
        packet = mock.Mock()
        packet.unLockEprom.return_value = (-6, 0)
        packet.LockEprom.return_value = (editor.COMM_SUCCESS, 0)
        packet.read1ByteTxRx.return_value = (1, editor.COMM_SUCCESS, 0)
        with mock.patch("builtins.print"):
            self.assertFalse(editor.calibrate_one_motor(packet, 20))
        packet.LockEprom.assert_called_once_with(20)
        packet.txRxPacket.assert_not_called()

    def test_moving_motor_aborts_batch_before_unlock(self):
        packet = mock.Mock()
        packet.ReadPosSpeed.side_effect = [(2000, 0, editor.COMM_SUCCESS, 0),
                                          (2100, 1, editor.COMM_SUCCESS, 0)]
        packet.read1ByteTxRx.return_value = (0, editor.COMM_SUCCESS, 0)
        packet.ReadMoving.return_value = (0, editor.COMM_SUCCESS, 0)
        with mock.patch.object(editor, "release_calibration_motors"), \
             mock.patch.object(editor, "position_reader_thread"), \
             mock.patch("builtins.input", return_value=""), mock.patch("builtins.print"):
            editor.calibrate_motors(packet, [20, 21], [20, 21])
        packet.unLockEprom.assert_not_called()
        packet.txRxPacket.assert_not_called()

    def test_batch_stops_after_a_calibration_failure(self):
        packet = mock.Mock()
        packet.ReadPosSpeed.return_value = (2000, 0, editor.COMM_SUCCESS, 0)
        packet.read1ByteTxRx.return_value = (0, editor.COMM_SUCCESS, 0)
        packet.ReadMoving.return_value = (0, editor.COMM_SUCCESS, 0)
        with mock.patch.object(editor, "check_secondary_ids"), \
             mock.patch.object(editor, "release_calibration_motors"), \
             mock.patch.object(editor, "position_reader_thread"), \
             mock.patch.object(editor, "calibrate_one_motor", side_effect=[True, False]) as calibrate, \
             mock.patch("builtins.input", return_value=""), mock.patch("builtins.print") as output:
            editor.calibrate_motors(packet, [20, 21, 22], [20, 21, 22])
        self.assertEqual(calibrate.call_args_list, [mock.call(packet, 20), mock.call(packet, 21)])
        self.assertTrue(any("Remaining IDs not calibrated: [22]" in str(call) for call in output.call_args_list))

    def test_menu_releases_and_calibrates_only_selected_ids(self):
        ids = (20, 21, 22)
        with SerialEmulator(ids) as servo:
            for motor_id in ids:
                servo.memories[motor_id][40] = 1
                servo.memories[motor_id][56:58] = (1800 + motor_id).to_bytes(2, "little")
            input_master, input_slave = pty.openpty()
            code = ("import sys; sys.path.insert(0, 'scripts'); import FT_setting_editor as e; "
                    "e.PORT_NAME = sys.argv[1]; e.MIN_ID = 20; e.MAX_ID = 22; e.main()")
            process = subprocess.Popen(
                [sys.executable, "-B", "-u", "-c", code, os.ttyname(servo.slave)],
                stdin=input_slave, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, cwd=Path(__file__).resolve().parents[1],
                env={**os.environ, "TERM": "dumb"},
            )
            try:
                os.write(input_master, b"0\n")
                self.assertTrue(servo.saw_feedback.wait(0.1) or process.poll() is None)
                os.write(input_master, b"20,22\n")
                self.assertTrue(servo.saw_release.wait(3), "selected motors were not released")
                self.assertEqual([servo.memories[motor_id][40] for motor_id in ids], [0, 1, 0])
                os.write(input_master, b"\n")
                for _ in range(300):
                    if len(servo.calibrations) == 2:
                        break
                    threading.Event().wait(0.01)
                self.assertEqual(servo.calibrations, [20, 22])
                os.write(input_master, b"\nq\n")
                output, errors = process.communicate(timeout=4)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.communicate()
                os.close(input_master)
                os.close(input_slave)
            self.assertEqual(process.returncode, 0, errors)
            self.assertIn("calibration acknowledged", output)
            self.assertEqual(servo.sync_frames, [(40, [(20, b"\x00"), (22, b"\x00")])])
            self.assertEqual([int.from_bytes(servo.memories[m][56:58], "little") for m in ids],
                             [2048, 1821, 2048])
            self.assertEqual([servo.memories[m][55] for m in ids], [1, 1, 1])
            self.assertEqual([servo.memories[m][40] for m in ids], [0, 1, 0])


if __name__ == "__main__":
    unittest.main()
