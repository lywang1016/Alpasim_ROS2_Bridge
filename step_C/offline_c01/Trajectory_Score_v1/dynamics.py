"""Inverse kinematic screening of rear-axle plans. All quantities are SI.
No simulator state queries, closed-loop predictions or corrective control.
"""
from dataclasses import dataclass
from typing import Optional
import math
import numpy as np

DT = 0.1
N = 64


@dataclass(frozen=True)
class Vehicle:
    # AlpaSim E4 audit, native commit 0fceec9e. Bounds are planning proxies.
    wheelbase: float = 2.85
    drive: float = 6.0
    brake: float = 9.0
    lateral: float = 6.0
    speed: float = 45.0
    steering: float = min(.785, math.atan(.35 * 2.85))
    tau_steer: float = .1
    tau_accel: float = .1
    # Research settings. These three tolerances are not MPC parameters.
    lateral_step_tol: float = .020      # m per step
    yaw_step_tol: float = .001          # rad per step
    backward_tol: float = .020          # m/s
    combined: bool = True

    def __post_init__(self):
        if any(not math.isfinite(v) or v <= 0 for k, v in vars(self).items()
               if k != 'combined') or self.steering >= math.pi/2:
            raise ValueError("Expect positive finite SI parameters and steering < pi/2")


@dataclass(frozen=True)
class Initial:
    speed: float                        # t0 longitudinal rear-axle speed
    steer: Optional[float] = None        # actual road-wheel angle, not command
    accel: Optional[float] = None        # actual longitudinal actuator state

    def __post_init__(self):
        if self.speed is None or any(v is not None and not math.isfinite(v)
                                     for v in vars(self).values()):
            raise ValueError("Need finite initial speed and valid supplied states")


@dataclass(frozen=True)
class Dynamics:
    feasible: np.ndarray
    violation: np.ndarray
    comfort: np.ndarray
    peaks: dict                         # max ratios by constraint, per plan
    traces: dict                        # [K,64] reconstructed quantities
    initial_steer_known: bool
    initial_accel_known: bool


def sdk_to_rig(xyz, rot):
    """Edge SDK future rear-axle poses in the frozen t0 rig frame."""
    xyz, rot = np.asarray(xyz, float), np.asarray(rot, float)
    if xyz.shape != (6, N, 3) or rot.shape != (6, N, 3, 3):
        raise ValueError("Need xyz [6,64,3], rot [6,64,3,3]")
    if not np.isfinite(xyz).all() or not np.isfinite(rot).all():
        raise ValueError("Nonfinite SDK pose")
    if (np.max(np.abs(rot.swapaxes(-1, -2) @ rot - np.eye(3))) > .03
            or np.min(np.linalg.det(rot)) < .97):
        raise ValueError("Invalid SDK rotations")
    yaw = np.arctan2(rot[..., 1, 0], rot[..., 0, 0])
    return np.dstack((xyz[..., :2], yaw))


def _steering(ds, dyaw, initial, car):
    """Check interval reachability, avoiding division by nearly zero speed.

    A one-step yaw tolerance induces an admissible interval of steer angles.
    A stationary rear axle with zero yaw change does not identify steering.
    Treat segment steering as a midpoint sample. Intersect with reachable
    angles under first-order steering dynamics. Failed steps remain logged.
    """
    limit = car.steering
    lower, upper = dyaw - car.yaw_step_tol, dyaw + car.yaw_step_tol
    lo = np.arctan2(car.wheelbase*lower, np.abs(ds))
    hi = np.arctan2(car.wheelbase*upper, np.abs(ds))
    # atan2(0,0) is zero. At exactly the tolerance a stopped car has free steer.
    free = (np.abs(ds) < 1e-12) & (np.abs(dyaw) <= car.yaw_step_tol)
    lo[free], hi[free] = -math.pi/2, math.pi/2
    # For small negative quantization errors reverse the interval appropriately.
    rev = ds < 0
    lo, hi = np.where(rev, -hi, lo), np.where(rev, -lo, hi)
    angle = np.maximum(np.maximum(lo, -hi), 0.) / limit
    a = np.full(len(ds), -limit if initial is None else initial, float)
    b = np.full(len(ds), limit if initial is None else initial, float)
    demand = np.zeros_like(ds)
    for k in range(N):
        decay = math.exp(-(DT/2 if k == 0 else DT) / car.tau_steer)
        span = (1-decay)*limit
        # Smallest magnitude command compatible with the previous interval.
        demand[:, k] = np.maximum(0., np.maximum(lo[:, k]-decay*b,
                                                decay*a-hi[:, k])) / span
        low, high = decay*a-span, decay*b+span
        # After a miss keep the nearest reachable state for diagnostics.
        # The maximum over all steps never forgets the earlier failure.
        a, b = np.clip(lo[:, k], low, high), np.clip(hi[:, k], low, high)
    return angle, demand


def _comfort(ax, ay, yaw_rate):
    """Continuous research score using nuPlan comfort scales, not its binary metric."""
    # max channels within a time bin, mean square over time. No t0 padding.
    ratio = np.maximum.reduce([ax / 2.40, -ax / 4.05, np.abs(ay) / 4.89,
                               np.abs(yaw_rate) / .95])
    jx, jy, alpha = (np.diff(z, axis=1) / DT for z in (ax, ay, yaw_rate))
    ratio[:, 1:] = np.maximum.reduce([ratio[:, 1:], np.abs(jx)/4.13,
                                      np.hypot(jx, jy)/8.37, np.abs(alpha)/1.93])
    return 1. / (1. + np.mean(ratio**2, axis=1)), ratio


def evaluate(poses, state: Initial, car=Vehicle()):
    """Input [K,64,3] = x,y,yaw in the t0 rear-axle frame, excluding t0.
    A pass is a proxy for feasibility under available states, not a proof.
    """
    p = np.asarray(poses, dtype=float)
    if p.ndim != 3 or p.shape[1:] != (N, 3) or len(p) < 1 or not np.isfinite(p).all():
        raise ValueError("Need finite rear-axle poses [K,64,3]")
    if state.steer is not None and abs(state.steer) > car.steering + 1e-8:
        raise ValueError("Check initial steering units and vehicle calibration")
    p = np.concatenate((np.zeros((len(p), 1, 3)), p), axis=1)
    yaw = np.unwrap(p[..., 2], axis=1)
    dyaw = np.diff(yaw, axis=1)
    mid = yaw[:, :-1] + .5*dyaw
    dx, dy = np.diff(p[..., :2], axis=1).transpose(2, 0, 1)
    along = dx*np.cos(mid) + dy*np.sin(mid)
    cross = -dx*np.sin(mid) + dy*np.cos(mid)
    # Chord to signed arc length. np.sinc(x)=sin(pi*x)/(pi*x).
    ds = along / np.sinc(dyaw / (2*math.pi))
    v, omega = ds / DT, dyaw / DT
    ax = np.empty_like(v)
    ax[:, 0] = 2*(v[:, 0]-state.speed)/DT
    ax[:, 1:] = np.diff(v, axis=1)/DT
    ay = v * omega
    ax_ratio = np.maximum(ax/car.drive, -ax/car.brake)
    ay_ratio = np.abs(ay)/car.lateral
    angle, steer_cmd = _steering(ds, dyaw, state.steer, car)
    ratios = dict(forward=-v/car.backward_tol, speed=v/car.speed,
                  lateral_slip=np.abs(cross)/car.lateral_step_tol,
                  yaw_arc=np.abs(dyaw)/(car.yaw_step_tol +
                       np.abs(ds)*math.tan(car.steering)/car.wheelbase),
                  steering=angle, steering_cmd=steer_cmd,
                  accel=ax_ratio, lateral_accel=ay_ratio)
    if car.combined:
        # Conservative bin-wise proxy. Not an identified tire friction model.
        ratios['combined'] = np.hypot(ax_ratio, ay_ratio)
    # Averages of a first-order bounded actuator inherit the same reach bound
    # for identical triangular time windows one sample apart (k >= 2).
    decay = math.exp(-DT/car.tau_accel)
    command = (ax[:, 2:] - decay*ax[:, 1:-1]) / (1-decay)
    ratios['accel_cmd'] = np.maximum(command/car.drive, -command/car.brake)
    if state.accel is not None:
        # Segment 1: integrate acceleration twice to constrain s1 from (v0,a0).
        r = car.tau_accel/DT
        gain = 1 - 2*r + 2*r*r*(1-decay)
        u_first = state.accel + (ax[:, 0]-state.accel)/gain
        # Second difference of position samples at 0,h,2h.
        g2 = 1 - (r*(1-decay))**2
        u_next = state.accel + (ax[:, 1]-state.accel)/g2
        u = np.stack([u_first, u_next], axis=1)
        ratios['accel_start'] = np.maximum(u/car.drive, -u/car.brake)
    peaks = {k: np.maximum(0., np.max(z, axis=1)) for k, z in ratios.items()}
    violation = np.maximum(0., np.maximum.reduce(list(peaks.values()))-1.)
    violation[violation <= 1e-9] = 0.
    comfort, normalized = _comfort(ax, ay, omega)
    if not np.isfinite([violation, comfort]).all():
        raise ValueError("Invalid numerical result")
    # Nominal values for plots only. Hard checks above do not divide by ds.
    kappa = np.divide(dyaw, ds, out=np.full_like(ds, np.nan), where=np.abs(ds) >= .02)
    traces = dict(v_mid=v, ax=ax, ay=ay, yaw_rate=omega, lateral_residual=cross,
                  curvature=kappa, steering=np.arctan(car.wheelbase*kappa),
                  comfort_ratio=normalized)
    return Dynamics(violation == 0., violation, comfort, peaks, traces,
                    state.steer is not None, state.accel is not None)

