#!/usr/bin/env python3
"""Run the read-only hand preview with an isolated ROS master."""

import argparse
import os
import socket
import subprocess
import sys
import tempfile
import time
import xmlrpc.client
from pathlib import Path


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def stop(process):
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def run_isolated(command):
    env = os.environ.copy()
    workspace = Path(__file__).resolve().parents[4]
    log_root = workspace / "calibration_checks" / "readonly_ros_logs"
    log_root.mkdir(parents=True, exist_ok=True)
    env["ROS_LOG_DIR"] = tempfile.mkdtemp(prefix="session_", dir=str(log_root))
    port = free_port()
    env["ROS_MASTER_URI"] = "http://127.0.0.1:{}/".format(port)
    env["ROS_HOSTNAME"] = "127.0.0.1"
    core = launch = None
    try:
        core = subprocess.Popen(["roscore", "-p", str(port)], env=env)
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if core.poll() is not None:
                raise RuntimeError("独立 ROS master 启动失败")
            try:
                xmlrpc.client.ServerProxy(env["ROS_MASTER_URI"]).getPid("/readonly_probe")
                break
            except (OSError, xmlrpc.client.Error):
                time.sleep(0.1)
        else:
            raise RuntimeError("等待独立 ROS master 超时")
        print("只读预览使用独立 ROS master: {}".format(env["ROS_MASTER_URI"]), flush=True)
        launch = subprocess.Popen(command, env=env)
        return launch.wait()
    except KeyboardInterrupt:
        return 130
    finally:
        stop(launch)
        stop(core)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="/dev/serial/by-id/usb-1a86_USB_Single_Serial_5C84289212-if00")
    parser.add_argument("--baudrate", type=int, default=1000000)
    parser.add_argument("--no-rviz", action="store_true", help="read positions without opening RViz")
    args = parser.parse_args()
    if not args.port.startswith("/dev/") or args.baudrate <= 0:
        parser.error("port must be under /dev and baudrate must be positive")
    command = ["roslaunch", "leap_hardware", "readonly_hand_preview.launch",
               "port:=" + args.port, "baudrate:=" + str(args.baudrate)]
    if args.no_rviz:
        command.append("show_rviz:=false")
    return run_isolated(command)


if __name__ == "__main__":
    sys.exit(main())
