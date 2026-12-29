"""Station-domain evaluation of the original cubic and its displaced curve."""

import numpy as np
from scipy.interpolate import BSpline

from ..path_cost.spatial import K_MAX, Path, require, spline_knots
from ..stomp_e01.search import matrices


def frames(fit, u):
    _, spline, arc, t = fit
    v = np.interp(u, arc, t)
    d, e, j = (spline(v, n) for n in (1, 2, 3))
    speed = np.hypot(*d.T)
    k = (d[:, 0] * e[:, 1] - e[:, 0] * d[:, 1]) / speed**3
    dk = (d[:, 0] * j[:, 1] - d[:, 1] * j[:, 0]) / speed**4 - 3 * k * (d * e).sum(axis=1) / speed**3
    return spline(v), np.unwrap(np.arctan2(d[:, 1], d[:, 0])), k, dk


def stations(fit, near, step):
    p, base, arc, t = fit
    knots = spline_knots(p.u[-1], near)
    turns = np.interp(base.x, t, arc)
    # Include both one-sided derivatives at all third-derivative jumps.
    breaks = np.unique(np.r_[turns, knots])
    return np.unique(
        np.r_[
            p.u,
            p.at,
            breaks,
            np.clip(breaks - 1e-7, 0, p.u[-1]),
            np.clip(breaks + 1e-7, 0, p.u[-1]),
            np.linspace(0, p.u[-1], int(np.ceil(p.u[-1] / step)) + 1),
        ]
    )


def actual(fit, c, near, u):
    p = fit[0]
    xy, yaw, k, dk = frames(fit, u)
    b = BSpline(spline_knots(p.u[-1], near), np.r_[0.0, 0.0, 0.0, c, c[-1]], 3)
    d, v, w = (b(u, i) for i in range(3))
    a = 1 - k * d
    speed = np.hypot(a, v)
    curv = (k + (a * w + v * (dk * d + k * v)) / speed**2) / speed
    s = np.r_[0.0, np.cumsum(np.diff(u) * (speed[1:] + speed[:-1]) / 2)]
    return Path(
        u, xy + np.c_[-np.sin(yaw), np.cos(yaw)] * d[:, None], yaw + np.arctan2(v, a), curv, s, d
    )


class Curvature:
    def __init__(self, fit, near):
        p = fit[0]
        u = stations(fit, near, 0.025)
        _, _, self.k, self.dk = frames(fit, u)
        b = BSpline(spline_knots(p.u[-1], near), matrices()[0], 3)
        self.basis = np.array([b(u, i) for i in range(3)])

    def check(self, c):
        d, v, w = self.basis @ c
        k = self.k
        a = 1 - k * d
        jac2 = a * a + v * v
        maximum = np.max(np.abs(k + (a * w + v * (self.dk * d + k * v)) / jac2) / np.sqrt(jac2))
        require(maximum <= K_MAX + 1.0e-10, "direct curvature")
        return float(maximum)


def original(z, p, u):
    rear = np.vstack(([0.0, 0.0], z["xyz"][:, :2]))
    yaw = np.unwrap(np.r_[0.0, np.arctan2(z["rot"][:, 1, 0], z["rot"][:, 0, 0])])
    return np.column_stack([np.interp(u, p.at, a) for a in (*rear.T, yaw)])
