"""Cartesian target post-processing; no ROS, serial, or actuator writes."""
import numpy as np
from scipy.optimize import least_squares
from leap_hardware.leap_hand_utils import LEAPsim_limits, sim_ones_to_LEAPhand


class CartesianTipLift:
    """Lift each raw target TCP once in world Z, preserving XY as far as feasible.

    Four-joint fingers cannot generally preserve all position/orientation DOFs.
    This solve prioritizes TCP position and a nearby joint solution; it does not
    promise unchanged fingertip orientation or an exactly reachable lift.
    """

    def __init__(self, kinematics):
        self.kin = kinematics
        low, high = LEAPsim_limits()
        self.low = low + (3.14159 - 3.14)
        self.high = high + (3.14159 - 3.14)

    def apply_sim_target(self, commands, lift_m, lower, upper, sim_to_real, real_to_sim,
                         finger_lifts_m=None, finger_min_z_m=None):
        """Use the same joint order, normalization and zero as the live driver.

        The returned array is a new command, never the network's target/history.
        """
        commands = np.asarray(commands, dtype=float)
        lower, upper = np.asarray(lower), np.asarray(upper)
        if lift_m == 0 and not finger_lifts_m and not finger_min_z_m:
            return commands.copy(), []
        normalized = np.clip(((2 * commands - lower - upper) /
                              (upper - lower))[sim_to_real], -1, 1)
        model_q = sim_ones_to_LEAPhand(normalized) - 3.14
        lifted, diagnostics = self.apply(model_q, lift_m, finger_lifts_m=finger_lifts_m,
                                         finger_min_z_m=finger_min_z_m)
        motor_low, motor_high = LEAPsim_limits()
        motor_q = lifted - (3.14159 - 3.14)
        normalized = np.clip((2 * motor_q - motor_low - motor_high) /
                             (motor_high - motor_low), -1, 1)[real_to_sim]
        corrected = .5 * (normalized + 1) * (upper - lower) + lower
        return corrected, diagnostics

    def apply(self, raw_model_q, lift_m, finger_lifts_m=None, finger_min_z_m=None):
        raw = np.asarray(raw_model_q, dtype=float)
        if raw.shape != (16,) or not np.isfinite(raw).all() or not np.isfinite(lift_m):
            raise ValueError('Finite 16-joint target and lift required')
        finger_lifts = dict(finger_lifts_m or {})
        finger_min_z = dict(finger_min_z_m or {})
        fingers = ('finger0', 'finger1', 'finger2', 'thumb')
        if ((set(finger_lifts) | set(finger_min_z)) - set(fingers) or
                not all(np.isfinite(v) for v in (*finger_lifts.values(), *finger_min_z.values()))):
            raise ValueError('Finger lifts and minimum heights must use known fingers and finite values')
        if lift_m == 0 and not finger_lifts and not finger_min_z:
            return raw.copy(), []
        output = raw.copy(); diagnostics = []
        for finger in fingers:
            finger_lift_m = finger_lifts.get(finger, lift_m)
            ids = np.array([int(i) for i in self.kin.part_joints_name[finger]])
            q0 = raw[ids].copy()
            position, _ = self.kin.getTcpGlobalPose(finger, q0)
            position = position.copy()
            target = position + np.array([0., 0., finger_lift_m])
            if finger in finger_min_z:
                target[2] = max(target[2], finger_min_z[finger])
                finger_lift_m = target[2] - position[2]

            def residual(q):
                p, _ = self.kin.getTcpGlobalPose(finger, q)
                return np.r_[(p - target) * 1000, .01 * (q - q0)]

            def jacobian(q):
                j = self.kin.getGlobalJacobian(finger, q, joint_part_name=finger)
                return np.r_[j[:3] * 1000, np.eye(4) * .01]

            result = least_squares(residual, np.clip(q0, self.low[ids] + 1e-8, self.high[ids] - 1e-8),
                                   jac=jacobian, bounds=(self.low[ids], self.high[ids]),
                                   max_nfev=45, ftol=1e-7, xtol=1e-7, gtol=1e-7)
            output[ids] = result.x
            p, _ = self.kin.getTcpGlobalPose(finger, result.x); p = p.copy()
            diagnostics.append({'finger': finger, 'requested_lift_mm': finger_lift_m * 1000,
                                'achieved_lift_mm': float((p[2] - position[2]) * 1000),
                                'requested_z_mm': float(target[2] * 1000),
                                'achieved_z_mm': float(p[2] * 1000),
                                'xyz_error_mm': ((p - target) * 1000).tolist(),
                                'xy_shift_mm': float(np.linalg.norm(p[:2] - position[:2]) * 1000),
                                'solver_success': bool(result.success)})
        return output, diagnostics
