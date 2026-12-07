#!/usr/bin/python3
"""Edit the camera-to-palm transform and preview it live in RViz."""

import math
import os
from pathlib import Path
import sys
import threading
import time

import numpy as np
from python_qt_binding import QtCore, QtWidgets
import rospkg
import rospy
import tf2_ros
from geometry_msgs.msg import TransformStamped
from tf.transformations import quaternion_from_euler, quaternion_multiply
from tf2_msgs.msg import TFMessage

from leap_hardware.extrinsic_editor import load_calibration, save_calibration


class ExtrinsicEditor(QtWidgets.QWidget):
    def __init__(self, path, child_frame):
        super().__init__()
        self.path = Path(path).expanduser()
        self.child_frame = child_frame.lstrip("/")
        self.file_text = self.path.read_text(encoding="utf-8")
        self.parent_frame, file_child, pose = load_calibration(self.file_text)
        if file_child != self.child_frame:
            raise ValueError("文件坐标系 {} 与相机坐标系 {} 不一致".format(file_child, self.child_frame))
        self._reference_quaternion = self._quaternion(pose)
        self._saved_pose = pose.copy()
        self._conflict = None
        self._lock = threading.Lock()
        self._widgets = {}
        self._sliders = {}
        self._updating = False

        # Refuse to publish a competing transform. Robot and camera fixed-link
        # transforms have other children and are unaffected by this check.
        self._static_sub = rospy.Subscriber("/tf_static", TFMessage, self._observe_tf, queue_size=20)
        self._dynamic_sub = rospy.Subscriber("/tf", TFMessage, self._observe_tf, queue_size=20)
        time.sleep(0.8)  # Allow existing latched static transforms to arrive.
        if self._conflict:
            raise RuntimeError("已有节点 {} 发布相机外参；请先退出原来的外参发布程序".format(self._conflict))

        self.broadcaster = tf2_ros.StaticTransformBroadcaster()
        self.setWindowTitle("相机外参调节")
        self.resize(760, 420)
        layout = QtWidgets.QVBoxLayout(self)
        title = QtWidgets.QLabel("相机外参实时预览  |  {} → {}".format(self.parent_frame, self.child_frame))
        title.setStyleSheet("font-weight: bold; font-size: 16px;")
        layout.addWidget(title)
        layout.addWidget(QtWidgets.QLabel("平移单位：毫米；旋转单位：度。旋转相对最近一次载入或保存的姿态，按手掌坐标轴调整。"))
        grid = QtWidgets.QGridLayout()
        layout.addLayout(grid)
        self._add_control(grid, 0, "x", "X 平移 (mm)", -1000, 1000, pose["x"] * 1000, 0.5)
        self._add_control(grid, 1, "y", "Y 平移 (mm)", -1000, 1000, pose["y"] * 1000, 0.5)
        self._add_control(grid, 2, "z", "Z 平移 (mm)", -1000, 1000, pose["z"] * 1000, 0.5)
        self._add_control(grid, 3, "roll", "X 旋转 (°)", -180, 180, 0, 0.5)
        self._add_control(grid, 4, "pitch", "Y 旋转 (°)", -180, 180, 0, 0.5)
        self._add_control(grid, 5, "yaw", "Z 旋转 (°)", -180, 180, 0, 0.5)

        self.quaternion_label = QtWidgets.QLabel()
        self.quaternion_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        layout.addWidget(self.quaternion_label)
        self.status = QtWidgets.QLabel("拖动滑块或输入数值后，RViz 会实时更新；保存才会写入 YAML。手动调整后，原标定误差不再代表当前结果。")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        buttons = QtWidgets.QHBoxLayout()
        layout.addLayout(buttons)
        self.restore_button = QtWidgets.QPushButton("恢复上次载入/保存")
        self.restore_button.clicked.connect(self._restore_saved)
        buttons.addWidget(self.restore_button)
        self.reload_button = QtWidgets.QPushButton("重新载入文件")
        self.reload_button.clicked.connect(self._reload)
        buttons.addWidget(self.reload_button)
        buttons.addStretch(1)
        self.save_button = QtWidgets.QPushButton("保存到 YAML")
        self.save_button.clicked.connect(self._save)
        buttons.addWidget(self.save_button)

        self._apply_timer = QtCore.QTimer(self)
        self._apply_timer.setSingleShot(True)
        self._apply_timer.timeout.connect(self._apply)
        self._status_timer = QtCore.QTimer(self)
        self._status_timer.timeout.connect(self._check_status)
        self._status_timer.start(300)
        self._apply()

    @staticmethod
    def _quaternion(pose):
        return np.array([pose["qx"], pose["qy"], pose["qz"], pose["qw"]], dtype=float)

    def _add_control(self, grid, row, key, label, low, high, value, step):
        if not low <= value <= high:
            raise ValueError("{} 超出工具的显示范围".format(label))
        grid.addWidget(QtWidgets.QLabel(label), row, 0)
        slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        slider.setRange(int(low * 10), int(high * 10))
        slider.setValue(int(round(value * 10)))
        grid.addWidget(slider, row, 1)
        spin = QtWidgets.QDoubleSpinBox()
        spin.setDecimals(3 if key in ("x", "y", "z") else 2)
        spin.setRange(low, high)
        spin.setSingleStep(step)
        spin.setKeyboardTracking(False)
        spin.setValue(value)
        grid.addWidget(spin, row, 2)
        self._widgets[key] = spin
        self._sliders[key] = slider
        slider.valueChanged.connect(lambda v, field=key: self._widgets[field].setValue(v / 10.0))
        spin.valueChanged.connect(lambda v, field=key: self._spin_changed(field, v))

    def _spin_changed(self, field, value):
        slider = self._sliders[field]
        slider.blockSignals(True)
        slider.setValue(int(round(value * 10)))
        slider.blockSignals(False)
        if not self._updating:
            self._apply_timer.start(40)

    def _current_pose(self):
        xyz = {key: self._widgets[key].value() / 1000.0 for key in ("x", "y", "z")}
        rpy = [math.radians(self._widgets[key].value()) for key in ("roll", "pitch", "yaw")]
        delta = quaternion_from_euler(*rpy, axes="sxyz")
        quat = quaternion_multiply(delta, self._reference_quaternion)
        quat = quat / np.linalg.norm(quat)
        xyz.update(zip(("qx", "qy", "qz", "qw"), map(float, quat)))
        return xyz

    def _observe_tf(self, message):
        publisher = (getattr(message, "_connection_header", None) or {}).get("callerid", "")
        if publisher == rospy.get_name():
            return
        for transform in message.transforms:
            if transform.child_frame_id.lstrip("/") == self.child_frame:
                with self._lock:
                    self._conflict = publisher or "其他节点"
                return

    def _apply(self):
        with self._lock:
            conflict = self._conflict
        if conflict:
            self._check_status()
            return
        pose = self._current_pose()
        transform = TransformStamped()
        transform.header.stamp = rospy.Time.now()
        transform.header.frame_id = self.parent_frame
        transform.child_frame_id = self.child_frame
        transform.transform.translation.x = pose["x"]
        transform.transform.translation.y = pose["y"]
        transform.transform.translation.z = pose["z"]
        transform.transform.rotation.x = pose["qx"]
        transform.transform.rotation.y = pose["qy"]
        transform.transform.rotation.z = pose["qz"]
        transform.transform.rotation.w = pose["qw"]
        self.broadcaster.sendTransform(transform)
        self.quaternion_label.setText("四元数 (qx, qy, qz, qw)：  " +
                                      "  ".join("{:.6f}".format(pose[k]) for k in ("qx", "qy", "qz", "qw")))

    def _set_pose(self, pose):
        self._reference_quaternion = self._quaternion(pose)
        self._updating = True
        try:
            for key in ("x", "y", "z"):
                self._widgets[key].setValue(pose[key] * 1000.0)
            for key in ("roll", "pitch", "yaw"):
                self._widgets[key].setValue(0.0)
        finally:
            self._updating = False
        self._apply()

    def _restore_saved(self):
        self._set_pose(self._saved_pose)
        self.status.setText("已恢复上次载入或保存的参数，并更新 RViz。")

    def _reload(self):
        try:
            text = self.path.read_text(encoding="utf-8")
            parent, child, pose = load_calibration(text)
            if (parent, child) != (self.parent_frame, self.child_frame):
                raise ValueError("文件坐标系已改变，请退出工具后重新启动")
            if any(abs(pose[key] * 1000.0) > 1000 for key in ("x", "y", "z")):
                raise ValueError("平移参数超出工具显示范围（±1000 mm）")
            self.file_text, self._saved_pose = text, pose.copy()
            self._set_pose(pose)
            self.status.setText("已重新载入 YAML 并更新 RViz。")
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "重新载入失败", str(exc))

    def _save(self):
        try:
            self._apply_timer.stop()
            self._apply()
            with self._lock:
                if self._conflict:
                    raise RuntimeError("存在其他外参发布节点，请先解决冲突")
            pose = self._current_pose()
            self.file_text, backup = save_calibration(self.path, self.file_text, pose)
            self._saved_pose = pose.copy()
            self._set_pose(pose)
            self.status.setText("已保存：{}\n备份：{}".format(self.path, backup))
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "保存失败", str(exc))

    def _check_status(self):
        with self._lock:
            conflict = self._conflict
        if conflict:
            self._status_timer.stop()
            self._apply_timer.stop()
            self.setEnabled(False)
            QtWidgets.QMessageBox.critical(
                None, "外参发布冲突", "节点 {} 也在发布相机坐标系。请退出原外参程序后重新启动本工具。".format(conflict))
            self.close()
        elif rospy.is_shutdown():
            self.close()

    def closeEvent(self, event):
        rospy.signal_shutdown("extrinsic editor closed")
        event.accept()


def main():
    rospy.init_node("camera_extrinsic_editor")
    app = QtWidgets.QApplication(sys.argv)
    try:
        # This program changes the pose estimate used by policy execution.
        import rosnode
        active = set(rosnode.get_node_names()) & {"/hardware_agent_node", "/taskB_highlevel"}
        if active:
            raise RuntimeError("请先退出自动动作程序：{}".format(", ".join(sorted(active))))
        default_file = os.path.join(rospkg.RosPack().get_path("leap_hardware"), "config", "rgmc_d405_calib.yaml")
        path = rospy.get_param("~calibration_file", default_file)
        frame = rospy.get_param("~tracking_base_frame", "camera_d405_link")
        editor = ExtrinsicEditor(path, frame)
        editor.show()
        return app.exec_()
    except Exception as exc:
        rospy.logerr("无法启动相机外参调节工具: %s", exc)
        QtWidgets.QMessageBox.critical(None, "无法启动相机外参调节工具", str(exc))
        return 1


if __name__ == "__main__":
    sys.exit(main())
