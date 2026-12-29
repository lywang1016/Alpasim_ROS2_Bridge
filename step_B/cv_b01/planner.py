"""C01 grid and S v1 bridge. Create once with static map and calibration only."""
from dataclasses import dataclass
import numpy as np

from step_C.online_c02.bridge import C01Adapter, rank_for_shadow
from step_C.online_c02.clock import ProtocolError
from .cv import Forecast, History


@dataclass(frozen=True)
class Decision:
    forecast: Forecast
    winner: int
    scores: object
    progress: object
    query: dict


class Planner:
    def __init__(self, scope, clock, backend: C01Adapter):
        if backend.scope != scope:
            raise ProtocolError("map identity mismatch")
        self.history = History(scope, clock)
        self.backend = backend

    @classmethod
    def from_map(cls, scope, clock, *, edge, split, lane, extent, vehicle_size, rig_to_box):
        import grid
        from dynamics import sdk_to_rig
        backend = C01Adapter(scope, grid, sdk_to_rig, edge=edge, split=split, lane=lane,
                             extent=extent, vehicle_size=vehicle_size, rig_to_box=rig_to_box,
                             road_source="road_edge_proxy")
        return cls(scope, clock, backend)

    def observe(self, frame):
        self.history.observe(frame)

    def choose(self, current, xyz, rot, edge_idx, v0, delta, a0, route):
        from step_C.online_c02.navigation import route_progress
        from dynamics import Initial
        import scoring
        f = self.history.forecast(current)
        t = current.t_us
        out = self.backend.query(f.snapshot, scope=current.scope, t_us=t, xyz=xyz, rot=rot)
        if not out["known"]:
            masks = {k: np.unique(out["layers"][k], return_counts=True) for k in ("om", "rm")}
            raise ProtocolError(f"unknown geometry at {t}, masks={masks}")
        ctx = route_progress(route, self.backend.offset, out["centers"])
        winner, scores = rank_for_shadow(out, scope=current.scope, t_us=t, edge_idx=edge_idx,
                                         initial=Initial(v0, delta, a0), progress=ctx, scoring=scoring)
        return Decision(f, winner, scores, ctx, out)
