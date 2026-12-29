"""Progress term for one Edge decision. SI units. No model or log dependencies.

The six original signed route advances determine one immutable reference.
Methods accepting positions expect vehicle-box centers, never raw rig origins.
"""
from dataclasses import dataclass
from math import isfinite
from statistics import median
from typing import Optional, Sequence, Tuple

K = 6
N = 64
MIN_DENOMINATOR_M = 1.0


@dataclass(frozen=True)
class Progress:
    """One decision only. An unavailable term contributes equally to all six."""
    advances_m: Tuple[Optional[float], ...]
    issues: Tuple[str, ...]
    reference_m: Optional[float]

    @property
    def available(self):
        return self.reference_m is not None

    def score(self, advance_m: Optional[float]) -> Optional[float]:
        """Score one original or retimed candidate with the original reference."""
        ref = self.reference_m
        if ref is None or advance_m is None:
            return None
        p = float(advance_m)
        if not isfinite(p):
            return None
        loss = max(0.0, ref - p) / max(ref, MIN_DENOMINATOR_M)
        return min(1.0, max(0.0, 1.0 - loss))

    @property
    def scores(self):
        """Preserve missingness for logging. Never use missing values as meters."""
        return tuple(self.score(p) for p in self.advances_m)

    @property
    def ranking_terms(self):
        """If unavailable for this decision, add zero to every weighted sum."""
        return self.scores if self.available else (0.0,) * K


def freeze(advances_m: Sequence[Optional[float]], issues=None) -> Progress:
    """Call once before filtering, sorting or optimizing the original proposals."""
    if len(advances_m) != K or (issues is not None and len(issues) != K):
        raise ValueError("Expected the six original proposals in SDK order")
    p, flags = [], []
    for j, raw in enumerate(advances_m):
        x = None if raw is None else float(raw)
        issue = "" if issues is None else str(issues[j] or "")
        if x is None or not isfinite(x):
            issue = issue or "unavailable_projection"
        flags.append(issue)
        p.append(None if issue else x)
    ref = None if any(flags) else max(0.0, median(p))
    return Progress(tuple(p), tuple(flags), ref)


def net_progress(route_xy, center_now_xy, future_center_xy):
    """Project the start and all 64 centers onto an ordered, local XY polyline.

    Inputs share a metric Cartesian frame. The caller resolves route branches
    and coordinate transforms upstream. No forced monotonicity or extrapolation.
    Returns (signed net advance in meters or None, reason).
    """
    import numpy as np

    if route_xy is None:
        return None, "no_route"
    line = np.asarray(route_xy, dtype=float)
    if line.size == 0:
        return None, "no_route"
    if line.ndim != 2 or line.shape[1] != 2:
        raise ValueError("Expected ordered route XY pairs, shape [M, 2]")
    start = np.asarray(center_now_xy, dtype=float)
    future = np.asarray(future_center_xy, dtype=float)
    if start.shape != (2,) or future.shape != (N, 2):
        raise ValueError("Expected [2] start and [64, 2] future vehicle centers")
    path = np.vstack((start, future))
    if not np.isfinite(line).all() or not np.isfinite(path).all():
        return None, "nonfinite_geometry"
    edges = np.diff(line, axis=0)
    lengths = np.linalg.norm(edges, axis=1)
    keep = lengths > 1e-7
    if not np.any(keep):
        return None, "degenerate_route"
    origins = line[:-1][keep]
    edges, lengths = edges[keep], lengths[keep]
    prefix = np.r_[0., np.cumsum(lengths)]
    along = edges / lengths[:, None]
    delta = path[:, None, :] - origins[None, :, :]
    raw = np.sum(delta * along, axis=-1)
    part = np.clip(raw, 0., lengths)
    d2 = np.sum((delta - part[:, :, None] * along) ** 2, axis=-1)
    station = prefix[:-1] + part
    best = d2.argmin(axis=1)
    row = np.arange(len(path))
    s = station[row, best]
    tied = np.isclose(d2, d2[row, best, None], rtol=1e-10, atol=1e-10)
    if np.any(tied & (np.abs(station - s[:, None]) > 1e-5)):
        return None, "ambiguous_station"
    if np.any((best == 0) & (raw[:, 0] < -1e-7)):
        return None, "before_route_start"
    if np.any((best == len(lengths) - 1) & (raw[:, -1] > lengths[-1] + 1e-7)):
        return None, "beyond_route_end"
    return float(s[-1] - s[0]), ""


def from_waypoints(route_xy, center_now_xy, proposals_center_xy) -> Progress:
    """Route comes from a single navigation snapshot for all six candidates."""
    if len(proposals_center_xy) != K:
        raise ValueError("Expected six candidates")
    results = [net_progress(route_xy, center_now_xy, p) for p in proposals_center_xy]
    values, flags = zip(*results)
    return freeze(values, flags)
