"""Deterministic multi-label beam and lag-aware time propagation. No world files."""

import ctypes as ct

import numpy as np

from .geometry import f64, kernel

CONFIG = dict(
    version="E02.2-Sv2",
    width=192,
    finalists=32,
    strong_width=768,
    strong_finalists=96,
    actions=[-9.0, -6.0, -4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0, 6.0],
    bucket=[0.25, 0.25, 0.5],
    per_bucket=3,
    guide_spacing=0.004,
    lag=0.1,
    trigger="no acceptable new speed or best new touches a buffer",
    resolution=0.25,
    margin=0.5,
    clock_sec=0.1,
    steps=64,
)
LABELS = "s v a b parent first_c first_r obs road steer_lo steer_hi ax ay omega effort ratio estimated_S b1 b2 early".split()
STATS = "attempted duplicate negative_or_fast length insufficient_braking unknown dominated pruned kept guide_F".split()


def propagate(v0, a0, b):
    b = np.atleast_2d(b)
    n, h = b.shape
    s = np.zeros((n, h + 1))
    v = np.zeros_like(s)
    a = np.zeros_like(s)
    v[:, 0] = v0
    a[:, 0] = a0
    lo = np.full(n, v0, dtype=float)
    hi = lo.copy()
    rho = np.exp(-1.0)
    for i in range(h):
        cmd = b[:, i]
        delta = a[:, i] - cmd
        v[:, i + 1] = v[:, i] + 0.1 * (cmd + (1 - rho) * delta)
        a[:, i + 1] = cmd + rho * delta
        s[:, i + 1] = s[:, i] + 0.1 * v[:, i] + 0.005 * cmd + 0.01 * rho * delta
        ix = a[:, i] * a[:, i + 1] < 0
        if ix.any():
            mid = (
                v[ix, i] - 0.1 * cmd[ix] * np.log(-cmd[ix] / delta[ix]) + 0.1 * a[ix, i]
            )
            lo[ix] = np.minimum(lo[ix], mid)
            hi[ix] = np.maximum(hi[ix], mid)
    low = np.minimum(lo, v.min(1))
    high = np.maximum(hi, v.max(1))
    ok = (
        (low >= -1e-9)
        & (high <= 45 + 1e-9)
        & (np.diff(s, axis=1).min(1) >= -1e-10)
        & (b.min(1) >= -9 - 1e-10)
        & (b.max(1) <= 6 + 1e-10)
    )
    return s[:, 1:], v[:, 1:], a[:, 1:], ok, low, high


def guide(axis):
    s = np.linspace(0, axis.L, int(np.ceil(axis.L / CONFIG["guide_spacing"])) + 1)
    k = np.abs(np.interp(s, axis.s, axis.k))
    cap = np.minimum(45.0, np.sqrt(5.8 / np.maximum(1e-10, k)))
    v = np.sqrt(
        np.maximum(0.0, np.minimum.accumulate((cap**2 + 10 * s)[::-1])[::-1] - 10 * s)
    )
    return f64(np.c_[np.interp(s, axis.s, axis.yaw), k, v])


def beam(axis, graph, state, width, rich=False, commands=None, nt=64, exhaustive=False):
    ptr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    func = kernel().solve_de05
    i = ct.c_int
    func.argtypes = [i, i, i, ptr, ptr, ptr, ptr, ptr, ptr, i, ptr, ptr, ptr, i, i, i, ptr, ptr]
    func.restype = i
    profile = guide(axis)
    acts = f64(CONFIG["actions"] if commands is None else commands)
    labels = np.zeros((nt, width, len(LABELS)))
    stats = np.zeros((nt, len(STATS)))
    obstacle = np.where(graph["om"] == 0, graph["obs"], np.nan)
    road = np.where(graph["rm"] == 0, graph["road"], np.nan)
    n = func(
        nt,
        width,
        len(graph["st"]),
        f64(graph["st"]),
        np.ascontiguousarray(obstacle),
        np.ascontiguousarray(road),
        f64(np.where(graph["om"] == 0, graph["obj"], 0.)),
        f64(np.where(graph["rm"] == 0, graph["body"], 0.)),
        f64(axis.ref),
        len(profile),
        profile,
        f64(state),
        acts,
        len(acts),
        int(rich),
        int(exhaustive),
        labels,
        stats,
    )
    return labels, stats.astype(np.int64), n


def unwind(labels, ids):
    out = np.empty((len(ids), len(labels)))
    ix = np.array(ids, int)
    for t in range(len(labels) - 1, -1, -1):
        out[:, t] = labels[t, ix, 3]
        ix = labels[t, ix, 4].astype(int)
    return out


def shortlist(labels, stats, n, limit):
    if n != len(labels):
        return [], np.empty((0, len(labels)))
    terminal = labels[-1, : stats[-1, 8]]
    rank = terminal[:, 16]
    best = np.argsort(-rank, kind="stable")
    by_ratio = np.argsort(terminal[:, 15], kind="stable")
    least = np.argsort(terminal[:, 14], kind="stable")
    chosen = []

    def push(i):
        if i not in chosen and len(chosen) < limit:
            chosen.append(int(i))

    for i in best[: limit // 3]:
        push(i)
    for field in [0, 19, 1, 8, 7]:
        push(np.argmin(terminal[:, field]))
        push(np.argmax(terminal[:, field]))
    for group in (by_ratio, least):
        for i in group[:3]:
            push(i)
    distinct = set()
    for i in best:
        point = terminal[i]
        key = (round(point[0] * 2), round(point[19] * 2), int(point[5]), int(point[6]))
        if key not in distinct:
            push(i)
            distinct.add(key)
    for i in best:
        push(i)
    return chosen, unwind(labels, chosen)


def stop_pair(v, a):
    r = np.exp(-1.0)
    g = 1 - r
    x = (-v - 0.1 * g * (1 + r) * a + 0.1 * r**3 * a / g) / (0.1 * g)
    return np.array([x, -r * x - r * r * a / g])


def smooth_profiles(axis, state):
    # Deterministic independent longitudinal rollouts complement retained labels.
    v0, _, a0 = state
    profiles = []
    for goal in (0.0, 1.0, -0.9, 2.0, -3.0, 4.0, -6.0, -8.7, -4.5):
        for duration in [64] if goal == 0 else [3, 8, 16]:
            b = np.zeros(64)
            b[:duration] = goal
            profiles.append(b)
    return np.array(profiles)
