"""Post-seal continuous diagnostics. No candidate ranking or replacement."""

import numpy as np
from scipy.interpolate import CubicSpline

from ..path_cost.spatial import spline_knots
from .geometry import angles

TIME = np.arange(65) * 0.1
DELTA = np.arctan(2.85 * 0.35)


class Clock:
    def __init__(self, y, z):
        self.s = np.r_[0.0, y["s"]]
        self.v = np.r_[z["state"][0], y["v"]]
        self.a = np.r_[z["state"][2], y["a"]]
        self.b = y["b"]
        self.commanded = np.isfinite(self.b).all()
        if not self.commanded:
            self.spline = CubicSpline(TIME, self.s, bc_type=((1, self.v[0]), (2, 0.0)))

    def at(self, t):
        if not self.commanded:
            return tuple(self.spline(t, j) for j in (0, 1, 2))
        i = np.minimum((t * 10).astype(int), 63)
        d = t - TIME[i]
        b = self.b[i]
        e = self.a[i] - b
        f = -np.expm1(-10 * d)
        return (
            self.s[i] + self.v[i] * d + b * d * d * 0.5 + 0.1 * e * (d - 0.1 * f),
            self.v[i] + b * d + 0.1 * e * f,
            self.a[i] + (b - self.a[i]) * f,
        )

    def invert(self, s):
        s = np.asarray(s)
        j = np.minimum(64, np.maximum(1, np.searchsorted(self.s, s)))
        lo = TIME[j - 1]
        hi = TIME[j]
        for _ in range(30):
            mid = (lo + hi) / 2
            better = self.at(mid)[0] < s
            lo = np.where(better, mid, lo)
            hi = np.where(better, hi, mid)
        return np.where(s <= 0, 0.0, (hi + lo) / 2)

    def extrema(self):
        if self.commanded:
            ix = np.flatnonzero(self.a[:-1] * self.a[1:] < 0)
            return TIME[ix] - 0.1 * np.log(-self.b[ix] / (self.a[ix] - self.b[ix]))
        x = self.spline.derivative(2).roots(extrapolate=False)
        return x[np.isfinite(x)]


def inspect(y, z, axis, clock):
    measured = z["state"]
    grid = np.linspace(0, 6.4, 6401)
    extra = [clock.extrema()]
    if axis is not None:
        p, base, arc, t = axis.fit
        knots = np.r_[spline_knots(p.u[-1], axis.near), np.interp(base.x, t, arc)]
        idx = np.flatnonzero(np.diff(np.sign(np.diff(axis.k))) != 0) + 1
        critical = np.interp(
            np.r_[knots, knots + 1e-7, knots - 1e-7, axis.u[idx]], axis.u, axis.s
        )
        extra.append(
            clock.invert(critical[(critical >= 0) & (critical <= clock.s[-1])])
        )
    tt = np.unique(np.concatenate([grid] + extra))
    s, v, a = clock.at(tt)
    ids = np.searchsorted(tt, grid)
    outside = s.min() < -1e-8 or s.max() > clock.s[-1] + 1e-8
    if axis is None:
        # Midpoint chord curvature is unobservable below 2 cm displacement.
        ok = np.isfinite(y["k"])
        k = (
            np.interp(tt, (TIME[1:] - 0.05)[ok], y["k"][ok])
            if ok.any()
            else np.zeros_like(tt)
        )
        missing = int((~ok).sum())
    else:
        # Extrapolation of a reference spline is a diagnostic failure.
        k = axis.pose_at(np.interp(s, axis.s, axis.u))[2]
        missing = 0
    lat = np.abs(k) * v * v
    joint = np.hypot(np.maximum(a / 6, -a / 9), lat / 6)
    steer = np.arctan(2.85 * k)
    # Inverse response over each 1 ms, and an independent test against the
    # measured angle with 1 mrad yaw uncertainty over each traversed segment.
    decay = np.exp(-0.001 / 0.1)
    req = (steer[ids[1:]] - decay * steer[ids[:-1]]) / (1 - decay)
    turn_rate = abs(np.diff(steer[ids])) * 1000
    t = tt[ids[1:]]
    margin = np.abs(steer[ids[1:]] - measured[1] * np.exp(-t / 0.1)) - DELTA * (
        1 - np.exp(-t / 0.1)
    )
    near = margin * np.abs(np.diff(s[ids])) / 2.85
    excess = np.maximum(0, np.abs(req) - DELTA)
    # Upper bound on yaw discrepancy if the inverse request is saturated,
    # accumulated over 0.1 s. Also retain exact pointwise demands.
    err = np.abs(np.diff(s[ids])) * excess * (1 - decay) * 2 / 2.85
    yaw_budget = float(np.max(err.reshape(-1, 100).sum(1)))
    issues = []
    if v.min() < -1e-8 or v.max() > 45 + 1e-8 or outside:
        issues.append("speed_or_s")
    if lat.max() > 6 + 1e-8:
        issues.append("lateral")
    if joint.max() > 1 + 1e-8:
        issues.append("joint")
    if np.max(abs(steer)) > DELTA + 1e-8:
        issues.append("angle")
    if np.max(abs(req)) > DELTA + 1e-8:
        issues.append("inverse_steer")
    if near.max() > 0.001 or yaw_budget > 0.001:
        issues.append("steer_response")
    if missing:
        issues.append("undefined_k")
    det = dict(
        dense_review=int(bool(issues)),
        flags="+".join(issues),
        method="lag_exact"
        if clock.commanded
        else ("chord_spline" if axis is None else "reference_spline"),
        n=len(tt),
        missing_k=missing,
        vmin=v.min(),
        vmax=v.max(),
        ax_abs=abs(a).max(),
        lat=lat.max(),
        lat10=lat[ids[::10]].max(),
        joint=joint.max(),
        joint10=joint[ids[::10]].max(),
        delta_lat=lat.max() - lat[ids[::10]].max(),
        delta_joint=joint.max() - joint[ids[::10]].max(),
        t_lat=tt[lat.argmax()],
        t_joint=tt[joint.argmax()],
        kmax=abs(k).max(),
        t_k=tt[abs(k).argmax()],
        v_at_k=v[abs(k).argmax()],
        cap_at_k=np.sqrt(6 / max(abs(k).max(), 1e-15)),
        delta0_error=abs(steer[0] - measured[1]),
        steer_angle=abs(steer).max(),
        steer_rate=turn_rate.max(),
        inverse=abs(req).max(),
        reach_margin=margin.max(),
        yaw_error=near.max(),
        yaw_budget=yaw_budget,
        a0_error=abs(a[0] - measured[2]),
        v0_error=abs(v[0] - measured[0]),
        max_k_fit_gap=float(np.max(abs(np.diff(angles(y["r"]))))),
        terminal_v=v[-1],
        stopped_ms=int(np.sum(abs(v[ids[1:]]) < 0.05)),
        max_jerk=abs(np.diff(y["ax"])).max() * 10.0,
    )
    dense = np.column_stack((tt, s, v, a, k))
    return det, dense
