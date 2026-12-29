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
class Exposure:
    first: np.ndarray
    ticks: np.ndarray
    peak_m: np.ndarray
    integral_m_sec: np.ndarray  # metre * second, not milliseconds
    risk: np.ndarray


def exposure(hit, signed):
    """[batch,64], no t0. Events use the respective layer. Signed planning geometry
    distinguishes shallow and deep penetration, even past the raw boundary.
    """
    hit = np.asarray(hit)
    if hit.ndim != 2 or hit.shape[1] != N or hit.dtype != np.bool_:
        raise ValueError("need 64 future hit flags")
    signed = _distances(signed, len(hit))
    if np.any((signed <= 0.) & ~hit):
        raise ValueError("physical contact missing from planning layer")
    any_hit, first, _ = _first(hit)
    count = hit.sum(axis=1)
    depth = np.where(hit, np.maximum(0., MARGIN - signed), 0.)
    z = depth / (depth + MARGIN)
    early = np.where(any_hit, (N + 1 - first) / N, 0.)
    penalty = .25 * (early + count / N + z.max(axis=1) + z.mean(axis=1))
    return Exposure(first, count, depth.max(axis=1), DT * depth.sum(axis=1), penalty)


def road_exposure(signed_r, k, road_hits=None):
    """Valid future positions only. Supplied road events must match signed geometry."""
    d = _distances(signed_r, k)
    hits = _flags(road_hits, d)
    if road_hits is not None and not np.array_equal(hits, d <= MARGIN):
        raise ValueError("road hit disagrees with signed body clearance")
    return exposure(hits, d)


def total(c, r, q):
    # All four v1 risk tiers are strictly separated, including hit on tick 64.
    oc, rd = c.first > 0, r.first > 0
    joint = (2 * c.risk + r.risk) / 3
    return np.where(oc, np.where(rd, 5 * (1 - joint), 5 + 5 * (1 - c.risk)),
                    np.where(rd, 20 + 40 * (1 - r.risk), 80 + 20 * q))


def rank_index(feasible, s, q, edge_index=None):
    """If all six fail, the winner is a repair seed, not an executable D/E plan."""
    f, s, q = map(np.asarray, (feasible, s, q))
    if (any(a.shape != (K,) for a in (f, s, q)) or
            not np.isfinite([s, q]).all() or not np.isin(f, [0, 1]).all()):
        raise ValueError("Need six valid feasibility bits and complete scores")
    if edge_index is not None and edge_index not in range(K):
        raise ValueError("Expected original zero-based Edge index, or None")
    return max(range(K), key=lambda i: (bool(f[i]), s[i], q[i], i == edge_index, -i))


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
    obstacle: Exposure
    road: Exposure


def score(poses, state: Initial, obstacle_m, road_m, progress: Progress,
          *, signed_o, signed_r, advances_m=None, car=Vehicle(), weights=WEIGHTS,
          obstacle_hits=None, road_hits=None):
    """Score six originals, or rescore one or more variants with the SAME
    original Progress object by supplying their own signed route advances.
    obstacle_m / road_m are raw raster clearances. signed_o / signed_r
    come from the same planning snapshot, using full-body signed geometry.
    Optional masks refer to actual overlapped safety layers, never inflate twice.
    """
    dyn = evaluate(poses, state, car)
    k = len(dyn.feasible)
    obs, edge = _distances(obstacle_m, k), _distances(road_m, k)
    c = exposure(_flags(obstacle_hits, obs), _distances(signed_o, k))
    r = road_exposure(signed_r, k, road_hits)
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
    return Scores(total(c, r, q), q, quality, c.first, r.first, safe, prog, dyn, c, r)


def choose(scores: Scores, edge_index=None):
    return rank_index(scores.dynamics.feasible, scores.s, scores.q, edge_index)
