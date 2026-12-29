"""S for a single Edge decision. Inputs must share a complete, known horizon.
Generate signed footprint distances from raw BEV upstream (outside this package).
"""
from dataclasses import dataclass
import numpy as np
from dynamics import N, DT, Vehicle, Initial, Dynamics, evaluate
from progress_score import Progress, freeze, K

MARGIN = 0.50
WEIGHTS = (6., 7., 4.)  # provisional, rescaled from .30, .35, .20


def _first(flag):
    present = np.any(flag, axis=1)
    tick = np.where(present, np.argmax(flag, axis=1) + 1, 0)
    return present, tick, np.where(present, tick/N, 1.)


def _clearance(d, saturation):
    x = np.clip((np.min(d, axis=1)-MARGIN)/(saturation-MARGIN), 0., 1.)
    return x*(2.-x)


def _distances(data, k):
    d = np.asarray(data, dtype=float)
    if d.shape != (k, N) or np.any(np.isnan(d)) or np.any(np.isneginf(d)):
        raise ValueError("Need known signed raw clearance [K,64]. +inf only for confirmed empty.")
    return d


def _flags(data, d):
    if data is None:
        return d <= MARGIN
    flags = np.asarray(data)
    if flags.shape != d.shape or flags.dtype != np.bool_:
        raise ValueError("Supply boolean [K,64] hits for the existing 0.5 m layer")
    if np.any((d <= 0.) & ~flags):
        raise ValueError("Inflated hit mask misses raw violations; check frames and signs")
    return flags


@dataclass(frozen=True)
class Scores:
    s: np.ndarray
    q: np.ndarray
    quality: np.ndarray
    first_collision_tick: np.ndarray   # 0 for none, 1..64 otherwise
    first_road_tick: np.ndarray
    safety: np.ndarray
    progress_term: np.ndarray
    dynamics: Dynamics


def score(poses, state: Initial, obstacle_m, road_m, progress: Progress,
          *, advances_m=None, car=Vehicle(), weights=WEIGHTS,
          obstacle_hits=None, road_hits=None):
    """Score six originals, or rescore one or more variants with the SAME
    original Progress object by supplying their own signed route advances.
    Distances are footprint-to-raw-boundary, positive inside the permitted area.
    Optional masks refer to actual overlapped safety layers, never inflate twice.
    """
    dyn = evaluate(poses, state, car)
    k = len(dyn.feasible)
    obs, edge = _distances(obstacle_m, k), _distances(road_m, k)
    collision, tc, sc = _first(_flags(obstacle_hits, obs))
    road, tr, sr = _first(_flags(road_hits, edge))
    safe = np.minimum(_clearance(obs, 10.), _clearance(edge, 2.))
    if advances_m is None:
        if k != K:
            raise ValueError("Expected six original trajectories or advances for variants")
        prog = np.array(progress.ranking_terms)
    elif len(advances_m) != k:
        raise ValueError("Expected one route advance per variant")
    elif progress.available:
        values = [progress.score(a) for a in advances_m]
        if None in values:
            raise ValueError("Variant leaves the common valid route support")
        prog = np.array(values)
    else:
        prog = np.zeros(k)
    w = np.asarray(weights, dtype=float)
    if (w.shape != (3,) or not np.isfinite(w).all() or np.any(w < 0.)
            or not np.isfinite(w.sum()) or w.sum() <= 0.):
        raise ValueError("Expected three non-negative weights with positive finite sum")
    quality = np.clip((w[0]*safe + w[1]*prog + w[2]*dyn.comfort)/w.sum(), 0., 1.)
    q = np.where(dyn.feasible, (1.+quality)/2., .5/(1.+dyn.violation))
    s = np.where(collision, np.where(road, 5*sc, 5+5*sc),
                 np.where(road, 20+40*sr, 80+20*q))
    return Scores(s, q, quality, tc, tr, safe, prog, dyn)


def choose(scores: Scores, edge_index=None):
    """Always choose one of the six. No repair, fallback or extra proposal."""
    if scores.s.shape != (K,) or not np.isfinite([scores.s, scores.q]).all():
        raise ValueError("Need six complete scores")
    if edge_index is not None and edge_index not in range(K):
        raise ValueError("Expected original zero-based Edge index, or None")
    return max(range(K), key=lambda i: (scores.s[i], scores.q[i], i == edge_index, -i))

