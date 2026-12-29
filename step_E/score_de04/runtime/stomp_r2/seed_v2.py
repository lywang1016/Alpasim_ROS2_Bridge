"""A seed for STOMP, never an executable fallback or a relabelled parent."""
import numpy as np
from ..path_cost import Rejected
from .prepare import rebuild


def geometry_seed(x, rot, repair=False):
    try:
        fit, fix = rebuild(x, rot)
        return fit, fix, x, rot
    except Rejected as err:
        if not repair or str(err) != "reverse segment":
            raise
    # For an all-F=0 seed only. Collapse a tiny terminal reverse cluster
    # to its last forward point. No trimming of the 64 evaluation instants.
    xy = np.vstack(([0., 0.], x[:, :2]))
    yaw = np.unwrap(np.r_[0., np.arctan2(rot[:, 1, 0], rot[:, 0, 0])])
    heading = (yaw[1:] + yaw[:-1]) / 2
    forward = (np.diff(xy, axis=0) *
               np.column_stack([np.cos(heading), np.sin(heading)])).sum(1)
    first = int(np.flatnonzero(forward < -.002 - 1e-9)[0])
    distance = np.linalg.norm(np.diff(xy[first:], axis=0), axis=1).sum()
    if (first < 2 or np.any(forward[first:] > .002 + 1e-9) or
            distance > .25 or np.max(abs(yaw[first:] - yaw[first])) > .04):
        raise Rejected("reverse outside a terminal one-cell cluster")
    xx, rr = x.copy(), rot.copy()
    xx[first:], rr[first:] = x[first - 1], rot[first - 1]
    fit, fix = rebuild(xx, rr)
    reason = f"terminal_reverse_seed:{len(x)-first}:{distance:.6f}m"
    return fit, reason + ("+" + fix if fix else ""), xx, rr
