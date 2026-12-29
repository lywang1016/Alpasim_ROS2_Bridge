"""Construct a plan from a single verified B02/C02 snapshot and live SDK data.

The per-session B02/C02 code remains responsible for completeness of traffic
frames, identity and selection. This layer imports neither log readers nor eval.
"""
from __future__ import annotations
import numpy as np
from .conditional import refine


def _frozen(a, shape, name, *, finite=True):
    value = np.array(a, copy=True, order="C")
    if value.shape != shape or (finite and not np.isfinite(value).all()):
        raise ValueError("invalid "+name)
    value.setflags(write=False)
    return value


def make_feed(*, group, scope, t0, snapshot, winner, xyz, rot, route, state,
              history_count=None, observed_through_us=None):
    """Adapt the B02/C02 Snapshot to the in-memory E02 Planner contract."""
    if group not in ("D","E") or snapshot.current.scope != scope or snapshot.current.t_us != t0:
        raise ValueError("wrong method, frame or session")
    if isinstance(winner, (bool,np.bool_)) or not isinstance(winner,(int,np.integer)) or winner not in range(6):
        raise ValueError("winner missing")
    if group == "D" and (history_count != 21 or observed_through_us != t0):
        raise ValueError("D must consume exactly the committed prefix")
    times = _frozen(snapshot.times, (64,), "times")
    if times.dtype.kind not in "iu" or not np.array_equal(times, int(t0)+np.arange(1,65)*100000):
        raise ValueError("future clock")
    keys = tuple(snapshot.keys)
    n = len(keys)
    if len(set(keys)) != n or any(not k or k.upper()=="EGO" for k in keys):
        raise ValueError("actor keys")
    actors = _frozen(snapshot.poses, (64,n,7), "actors", finite=False)
    exists = np.isfinite(actors).all(axis=-1)
    if (not np.all(exists | np.isnan(actors).all(axis=-1))) or (group=="D" and not exists.all()):
        raise ValueError("incomplete pose or unexplained D disappearance")
    sizes = _frozen(snapshot.sizes, (n,3), "sizes")
    if not np.all(sizes>0):
        raise ValueError("actor size")
    nav = np.asarray(route)
    if nav.ndim != 2 or nav.shape[1]!=3:
        raise ValueError("route must be Nx3, possibly empty")
    # Some SciPy quaternion memoryviews need a writable private input.
    return dict(t0=int(t0),sent=int(winner),rig=_frozen(snapshot.current.pose_w_rig,(7,),"rig").copy(),
                xyz=_frozen(xyz,(6,64,3),"xyz"),rot=_frozen(rot,(6,64,3,3),"rot"),
                route=_frozen(nav,nav.shape,"route",finite=False),
                state=_frozen(state,(3,),"v0/steer/accel"),times=times,
                keys=_frozen(keys,(n,),"keys",finite=False),sizes=sizes, actors=actors,
                channels=_frozen(snapshot.channels,(n,),"channels"))


def optimize_current(feed, static, solve_r27, *, scores, clock, planner_factory=None, final_fn=None):
    """Call after selection for a nonterminal step. Return decision and live planner diagnostics."""
    if not clock.issue_control(feed["t0"]):
        raise ValueError("terminal node is diagnostics only")
    if planner_factory is None:
        from step_E.st_e02.planner import Planner as planner_factory
    k = feed["sent"]
    feasible = np.asarray(scores.dynamics.feasible)
    if (feasible.shape != (6,) or feasible.dtype != np.bool_ or
            (feasible.any() and not feasible[k])):
        raise ValueError("S v2 requires a feasible parent whenever one exists")
    # Only the local planner input gets this flag. The parent data are read-only.
    feed["repair_seed"] = not bool(feasible.any())
    planner = planner_factory(feed, static)
    decision = refine(planner, solve_r27, final_fn=final_fn)
    p = decision.parent
    if (p["first_r"] != int(scores.first_road_tick[k]) or
            p["first_c"] != int(scores.first_collision_tick[k]) or
            p["F"] != int(scores.dynamics.feasible[k]) or
            not np.allclose([p["S"],p["Q"]],[scores.s[k],scores.q[k]],atol=1e-7,rtol=0)):
        raise ValueError("S v2 parent changed between selection and optimization")
    return decision, planner
