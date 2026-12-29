"""C01 route projection and map extraction, isolated from historical data readers."""
from common import check, np
from progress_score import from_waypoints, freeze


def route_progress(waypoints, now, centers):
    finite = np.isfinite(waypoints).all(1)
    n = int(finite.sum())
    if not np.array_equal(finite, np.arange(len(finite)) < n):
        why = "route_gap"
    elif n < 2:
        why = "short_route"
    elif np.any(
        (np.linalg.norm(np.diff(waypoints[:n], axis=0), axis=1) < 3.49)
        | (np.linalg.norm(np.diff(waypoints[:n], axis=0), axis=1) > 4.51)
    ):
        why = "bad_spacing"
    elif waypoints[1, 0] <= waypoints[0, 0]:
        why = "direction_not_forward"
    else:
        return from_waypoints(waypoints[:n, :2], now[:2], centers[..., :2])
    return freeze([None] * 6, [why] * 6)


def polylines(lines):
    xyz = [a.points[:, :3].astype(float) for a in lines]
    check(all(np.isfinite(p).all() and len(p) >= 2 for p in xyz), "line data")
    return np.vstack(xyz), np.cumsum([0] + [len(p) for p in xyz])


