"""Build the native reference before runtime corrects the estimated frame.

The native original and samples are already in the driver's estimated frame.
The Edge cache is read-only. Do not send a plan on the terminal diagnostic.
"""
from __future__ import annotations
import hashlib
import numpy as np
from scipy.spatial.transform import Rotation


def local_arrays(t0, times, vectors, expected_hash):
    t = np.asarray(times)
    x = np.asarray(vectors["x"])
    r = np.asarray(vectors["r"])
    if (t.dtype.kind not in "iu" or t.shape != (64,) or
            not np.array_equal(t, int(t0) + 100000*np.arange(1,65))):
        raise ValueError("unexpected timebase")
    if x.shape != (64,3) or r.shape != (64,3,3) or not np.isfinite(x).all() or not np.isfinite(r).all():
        raise ValueError("invalid plan arrays")
    if not np.allclose(r.swapaxes(-2,-1) @ r, np.eye(3), rtol=0, atol=1e-5) or np.any(np.linalg.det(r)<=0):
        raise ValueError("invalid rotation")
    h = hashlib.sha256()
    for a, typ in ((t,"<i8"), (x,"<f8"), (r,"<f8")):
        h.update(np.ascontiguousarray(a, dtype=typ).tobytes())
    if h.hexdigest() != expected_hash:
        raise ValueError("wrong OUT array or stale plan")
    return (np.r_[int(t0), t.astype(np.int64)].astype(np.uint64),
            np.vstack((np.zeros(3), x)), Rotation.from_matrix(np.concatenate((np.eye(3)[None], r))).as_quat())


def compare_local(plan, expected):
    t, x, q = expected
    if not np.array_equal(t, plan.timestamps_us) or len(t)!=65:
        raise ValueError("reference clock")
    dp = np.linalg.norm(x - plan.positions, axis=1).max()
    dr = (Rotation.from_quat(q).inv() * Rotation.from_quat(plan.quaternions)).magnitude().max()
    if not (0 <= dp < .001 and 0 <= dr < .001):
        raise ValueError(("reference pose", dp, dr))
    return float(dp), float(dr)


def for_policy(decision, *, t0, times, parent_idx, edge_idx, samples, original, estimated_pose):
    """Return a Trajectory, never a candidate index. Caller handles terminal nodes."""
    from alpasim_utils.geometry import Trajectory, trajectory_from_grpc
    if decision.output is None:
        raise ValueError("NO_VALID_OUTPUT")
    if len(samples) != 6 or parent_idx not in range(6) or edge_idx not in range(6):
        raise ValueError("invalid original proposals")
    arrays = local_arrays(t0, times, decision.vectors, decision.output["plan_hash"])
    if decision.method == "P":
        plan = original if parent_idx == edge_idx else trajectory_from_grpc(samples[parent_idx])
    else:
        # Inverse of the extraction used by online_b02.live.select.
        plan = Trajectory(*arrays).transform(estimated_pose)
    errors = compare_local(plan.transform(estimated_pose.inverse()), arrays)
    return plan, errors
