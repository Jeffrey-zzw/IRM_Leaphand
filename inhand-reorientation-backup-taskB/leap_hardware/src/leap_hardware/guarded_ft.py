"""Bounded, supervised HLS control for an initial real-hand trial.

The complete feedback and all target positions are checked using the same
serial connection. Any fault is latched and causes an attempted torque release.
"""

import json
import math
import threading
import time

from .scservo_sdk import COMM_SUCCESS, GroupSyncWrite, PortHandler, sms_sts


SCALE = 360.0 / 4096.0
RAD_SCALE = 2.0 * math.pi / 4096.0
VEL_SCALE = 0.732 * 2.0 * math.pi / 60.0
RELEASE_ATTEMPTS = 2
RELEASE_RETRY_DELAY = 0.05
LOAD_LIMIT_PERCENT = 96.0
LOAD_LIMIT_DURATION = 0.5


class GuardError(RuntimeError):
    pass


def word(data, offset=0):
    return data[offset] | data[offset + 1] << 8


def signed(value):
    return -(value & 0x7fff) if value & 0x8000 else value


def load_limits(path):
    with open(path, encoding="utf-8") as f:
        document = json.load(f)
    limits = document["limits_deg"]
    if set(limits) != {str(i) for i in range(16)}:
        raise GuardError("Joint limit file must define exactly IDs 0–15")
    result = {}
    for key, pair in limits.items():
        if (not isinstance(pair, list) or len(pair) != 2 or
                any(isinstance(v, bool) or not isinstance(v, (int, float))
                    or not math.isfinite(v) for v in pair) or not pair[0] < 0 < pair[1]):
            raise GuardError("Invalid joint limits for ID {}".format(key))
        result[int(key)] = tuple(pair)
    return result


class GuardedFT:
    IDS = tuple(range(16))

    def __init__(self, port, baudrate, limits, *, current_limit_a=0.5,
                 current_duration=3.0, peak_current_a=1.2, max_temp_c=55,
                 speed_raw=1, accel_raw=1, recorder=None, height_guard=None):
        if isinstance(speed_raw, bool) or not isinstance(speed_raw, int) or not 0 <= speed_raw <= 32767:
            raise GuardError("speed_raw must be an integer from 0 to 32767")
        if isinstance(accel_raw, bool) or not isinstance(accel_raw, int) or not 0 <= accel_raw <= 254:
            raise GuardError("accel_raw must be an integer from 0 to 254")
        if isinstance(max_temp_c, bool) or not isinstance(max_temp_c, int) or not 1 <= max_temp_c <= 255:
            raise GuardError("max_temp_c must be an integer from 1 to 255")
        self.port_name = port
        self.baudrate = baudrate
        self.limits = limits
        self.current_limit_a = current_limit_a
        self.current_duration = current_duration
        self.peak_current_a = peak_current_a
        self.max_temp_c = max_temp_c
        self.speed_raw = speed_raw
        self.accel_raw = accel_raw
        self.port = PortHandler(port)
        self.packet = None
        self.lock = threading.RLock()
        self.active = set()
        self.config = {}
        self.overcurrent_since = {}
        self.overload_since = {}
        self.latest = None
        self.latest_time = 0.0
        self.fault = None
        self.closed = False
        self.release_failure_reasons = {}
        self.close_error = None
        self.recorder = recorder
        self.height_guard = height_guard
        self.height_guard_enabled = False
        self.last_command = {}

    def _record(self, method, *args):
        # Recording must never interrupt the control or torque-release path.
        if self.recorder is not None:
            try:
                getattr(self.recorder, method)(*args)
            except Exception:
                pass

    def connect(self):
        if not self.port.setBaudRate(self.baudrate):
            raise GuardError("Cannot open serial port {}".format(self.port_name))
        # Prevent another process from opening the same device while we control it.
        self.port.ser.exclusive = True
        self.packet = sms_sts(self.port)

    def _read(self, motor_id, address, length):
        data, result, error = self.packet.readTxRx(motor_id, address, length)
        if address == 40 and length == 31 and result == COMM_SUCCESS and len(data) == length:
            # Record even a motor error response, before the guard rejects it.
            self._record("feedback", motor_id, data, error, self.last_command.get(motor_id))
        if result != COMM_SUCCESS or error or len(data) != length:
            self._record("event", "read_error", motor_id,
                         "address={} comm={} response={} bytes={}".format(
                             address, result, error, len(data)))
            raise GuardError("ID {} read {} failed: comm={}, response={}, bytes={}".format(
                motor_id, address, result, error, len(data)))
        return data

    def _write_one(self, motor_id, address, value):
        result, error = self.packet.write1ByteTxRx(motor_id, address, value)
        if result != COMM_SUCCESS or error:
            raise GuardError("ID {} write {} failed: comm={}, response={}".format(
                motor_id, address, result, error))
        if self._read(motor_id, address, 1)[0] != value:
            raise GuardError("ID {} write {} did not read back".format(motor_id, address))

    def _broadcast(self, address, size, values):
        group = GroupSyncWrite(self.packet, address, size)
        for motor_id, value in values.items():
            data = [(value >> (8 * k)) & 0xff for k in range(size)]
            if not group.addParam(motor_id, data):
                raise GuardError("Unable to add ID {} to sync write".format(motor_id))
        if group.txPacket() != COMM_SUCCESS:
            raise GuardError("Sync write at {} failed".format(address))

    def _check_position(self, motor_id, ticks, source="position"):
        if not 0 <= ticks <= 4095:
            raise GuardError("ID {} {} {} is not single-revolution".format(motor_id, source, ticks))
        low, high = self.limits[motor_id]
        deg = (ticks - 2048) * SCALE
        if not low <= deg <= high:
            raise GuardError("ID {} {} {:.2f}° outside {:.2f}..{:.2f}°".format(
                motor_id, source, deg, low, high))
        firmware_low, firmware_high, phase = self.config[motor_id]
        if firmware_low == firmware_high == 0:
            if not phase & 0x10:
                raise GuardError("ID {} multi-turn feedback incomplete".format(motor_id))
        elif not firmware_low <= ticks <= firmware_high:
            raise GuardError("ID {} {} {} outside motor limit {}..{}".format(
                motor_id, source, ticks, firmware_low, firmware_high))

    def preflight(self):
        with self.lock:
            for motor_id in self.IDS:
                lim = self._read(motor_id, 9, 4)
                phase = self._read(motor_id, 18, 1)[0]
                state = self._read(motor_id, 30, 11)
                low, high = word(lim), word(lim, 2)
                if not ((low == high == 0) or 0 <= low < high <= 4095):
                    raise GuardError("ID {} invalid motor position limits".format(motor_id))
                if state[0] != 1 or state[3] != 0 or state[10] != 0:
                    raise GuardError("ID {} requires resolution 1, position mode, torque off".format(motor_id))
                self.config[motor_id] = (low, high, phase)
            return self.read_feedback()

    def set_height_guard_enabled(self, enabled):
        with self.lock:
            if enabled and (self.closed or self.fault):
                raise GuardError(self.fault or "Hand controller stopped")
            if self.height_guard is None:
                raise GuardError("指尖高度保护不可用")
            enabled = bool(enabled)
            if enabled != self.height_guard_enabled:
                self.height_guard.reset()
                self.height_guard_enabled = enabled
                self._record("event", "rotation_height_guard", None,
                             "enabled" if enabled else "disabled")

    def read_feedback(self):
        with self.lock:
            if self.fault:
                raise GuardError(self.fault)
            now = time.monotonic()
            samples = {}
            for motor_id in self.IDS:
                # One extended read captures both feedback and current runtime
                # parameters without adding another transaction per motor.
                data = self._read(motor_id, 40, 31)[16:] if self.recorder else self._read(motor_id, 56, 15)
                ticks = signed(word(data))
                speed = signed(word(data, 2))
                load_word = word(data, 4)
                load = (load_word & 0x03ff) * 0.1
                if load_word & 0x0400:
                    load = -load
                status, moving = data[9], data[10]
                current = signed(word(data, 13)) * 0.0065
                temp = data[7]
                if status:
                    raise GuardError("ID {} status 0x{:02x}".format(motor_id, status))
                self._check_position(motor_id, ticks, "feedback")
                if motor_id in self.active:
                    sample_time = time.monotonic()
                    if abs(load) >= LOAD_LIMIT_PERCENT:
                        first = self.overload_since.setdefault(motor_id, sample_time)
                        elapsed = sample_time - first
                        if elapsed >= LOAD_LIMIT_DURATION:
                            message = ("ID {} 负载 {:.1f}% 持续 {:.2f} 秒，达到 "
                                       "|负载| ≥ {:.1f}% 持续 {:.1f} 秒的保护阈值".format(
                                           motor_id, load, elapsed, LOAD_LIMIT_PERCENT,
                                           LOAD_LIMIT_DURATION))
                            # Latch while holding the motor lock so no queued
                            # command can be sent before shutdown releases torque.
                            self.fault = message
                            self._record("event", "load_limit", motor_id, message)
                            raise GuardError(message)
                    else:
                        self.overload_since.pop(motor_id, None)
                    if temp >= self.max_temp_c:
                        raise GuardError("ID {} temperature {}°C".format(motor_id, temp))
                    if self.peak_current_a is not None and abs(current) >= self.peak_current_a:
                        raise GuardError("ID {} peak current {:.3f} A".format(motor_id, current))
                    if self.current_limit_a is not None and abs(current) > self.current_limit_a:
                        self.overcurrent_since.setdefault(motor_id, now)
                        if now - self.overcurrent_since[motor_id] >= self.current_duration:
                            raise GuardError("ID {} current {:.3f} A above {:.3f} A for {:.1f} s".format(
                                motor_id, current, self.current_limit_a, self.current_duration))
                    else:
                        self.overcurrent_since.pop(motor_id, None)
                samples[motor_id] = {"ticks": ticks, "speed": speed, "moving": moving,
                                     "current": current, "temperature": temp}
            if self.height_guard_enabled:
                try:
                    positions = [samples[i]["ticks"] * RAD_SCALE for i in self.IDS]
                    violations = self.height_guard.update(positions, time.monotonic())
                except Exception as exc:
                    message = "指尖高度保护计算失败: {}".format(exc)
                    self.fault = message
                    self._record("event", "fingertip_height_error", None, message)
                    raise GuardError(message) from exc
                if violations:
                    name, height, elapsed = violations[0]
                    message = ("{} 指尖高度 {:.1f} mm 低于 60 mm，持续 {:.2f} 秒".format(
                        name, height * 1000, elapsed))
                    # Latch before releasing the motor lock, preventing queued
                    # commands from re-enabling torque while shutdown proceeds.
                    self.fault = message
                    self._record("event", "fingertip_height_limit", None, message)
                    raise GuardError(message)
            self.latest = samples
            self.latest_time = time.monotonic()
            return samples

    def _write_positions(self, targets, set_motion_parameters=False):
        if not targets:
            raise GuardError("Empty motor command")
        for motor_id, ticks in targets.items():
            self._check_position(motor_id, ticks, "target")
        if set_motion_parameters:
            self._broadcast(41, 1, {i: self.accel_raw for i in targets})
            self._broadcast(46, 2, {i: self.speed_raw for i in targets})
            for motor_id in targets:
                if self._read(motor_id, 41, 1)[0] != self.accel_raw:
                    raise GuardError("ID {} acceleration was not confirmed".format(motor_id))
                if word(self._read(motor_id, 46, 2)) != self.speed_raw:
                    raise GuardError("ID {} speed was not confirmed".format(motor_id))
        # HLS may enable torque as soon as goal position is written.
        self.active.update(targets)
        self._broadcast(42, 2, targets)
        # A successful broadcast means transmitted by the host, not acknowledged
        # by each motor; the separately read motor targets show what took effect.
        self.last_command.update(targets)
        self._record("commands", targets)

    def start_group(self, targets):
        with self.lock:
            feedback = self.read_feedback()
            for motor_id, target in targets.items():
                self._check_position(motor_id, target, "startup target")
            self._write_positions({i: feedback[i]["ticks"] for i in targets}, True)
            for motor_id, old in targets.items():
                goal = word(self._read(motor_id, 42, 2))
                if goal != feedback[motor_id]["ticks"]:
                    raise GuardError("ID {} preload was not confirmed".format(motor_id))
                state = self._read(motor_id, 40, 1)[0]
                if state == 0:
                    self._write_one(motor_id, 40, 1)
                elif state != 1:
                    raise GuardError("ID {} unexpected torque state {}".format(motor_id, state))
            self.read_feedback()
            self._write_positions(targets)
            for motor_id, target in targets.items():
                if word(self._read(motor_id, 42, 2)) != target:
                    raise GuardError("ID {} startup target was not confirmed".format(motor_id))

    def wait_for(self, targets, timeout):
        start = time.monotonic()
        stable = 0
        while time.monotonic() - start < timeout:
            samples = self.read_feedback()
            reached = all(abs(samples[i]["ticks"] - target) * SCALE <= 1.5 and
                          samples[i]["moving"] == 0 for i, target in targets.items())
            stable = stable + 1 if reached else 0
            if stable >= 2:
                return samples
            time.sleep(0.1)
        raise GuardError("Timed out waiting for motor targets: {}".format(
            {i: round((samples[i]["ticks"] - 2048) * SCALE, 2) for i in targets}))

    def command(self, radians):
        if len(radians) != len(self.IDS):
            raise GuardError("Expected 16 positions")
        targets = {}
        for motor_id, position in enumerate(radians):
            if not math.isfinite(position):
                raise GuardError("ID {} target is not finite".format(motor_id))
            targets[motor_id] = int(position / RAD_SCALE)
        with self.lock:
            if self.fault:
                raise GuardError(self.fault)
            if self.latest is None or time.monotonic() - self.latest_time > 0.4:
                raise GuardError("Motor feedback is stale; refusing command")
            self._write_positions(targets)

    def get_latest(self):
        with self.lock:
            if self.fault:
                raise GuardError(self.fault)
            if self.latest is None or time.monotonic() - self.latest_time > 0.4:
                raise GuardError("Motor feedback is stale")
            return dict(self.latest)

    def _reset_release_transport(self):
        """Clear stale I/O state only while holding the hand's exclusive lock."""
        # An interrupted SDK serial operation can leave is_using set even
        # though no transaction is running. All driver I/O holds self.lock.
        self.port.is_using = False
        try:
            self.port.ser.reset_input_buffer()
        except Exception:
            pass  # A disconnected device may not permit buffer cleanup.

    def stop(self):
        """Attempt release on the current port; report only read-back confirmations.

        Retrying cannot release a servo which is electrically unreachable. A
        successful broadcast transmission is not an acknowledgment from any
        motor, and no motion command is sent during this procedure.
        """
        with self.lock:
            if self.closed:
                return {}
            # Prevent queued callbacks from issuing a new goal while releasing.
            self.fault = self.fault or "Hand controller stopped"
            targets = sorted(self.active)
            result = {i: False for i in targets}
            self.release_failure_reasons = {i: "serial port not open" for i in targets}
            if self.port.is_open and targets:
                # Bound pySerial writes during cleanup; SDK flush and device
                # operations can still depend on the operating system.
                try:
                    self.port.ser.write_timeout = 0.25
                except Exception:
                    pass
                for attempt in range(RELEASE_ATTEMPTS):
                    pending = [i for i in targets if not result[i]]
                    if not pending:
                        break
                    if attempt:
                        time.sleep(RELEASE_RETRY_DELAY)
                    self._reset_release_transport()
                    try:
                        self._broadcast(40, 1, {i: 0 for i in pending})
                    except Exception:
                        self._reset_release_transport()
                    for motor_id in pending:
                        try:
                            self._write_one(motor_id, 40, 0)
                            result[motor_id] = True
                            self.release_failure_reasons.pop(motor_id, None)
                        except Exception as write_error:
                            # A write ACK can be lost even if the write took
                            # effect. A separate clean read of zero confirms it.
                            self._reset_release_transport()
                            try:
                                torque = self._read(motor_id, 40, 1)[0]
                                result[motor_id] = torque == 0
                                if result[motor_id]:
                                    self.release_failure_reasons.pop(motor_id, None)
                                else:
                                    self.release_failure_reasons[motor_id] = (
                                        "write: {}; read-back torque={}".format(write_error, torque))
                            except Exception as read_error:
                                self.release_failure_reasons[motor_id] = (
                                    "write: {}; read-back: {}".format(write_error, read_error))
                                self._reset_release_transport()
            try:
                if self.port.is_open:
                    self.port.closePort()
            except Exception as exc:
                self.close_error = str(exc)
            finally:
                self.closed = True
            return result
