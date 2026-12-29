"""Adapter to the pre-existing C01 grid module and S v2, injected by the host.

No logging paths, monkey patches, SDK import, or calls to the controller.
The host provides the current six SDK plans, not ASL or a future ego state.
"""
import numpy as np
from .clock import N, ProtocolError, us
from .world import LOW, HIGH, RES, Snapshot, immutable, positive_size, pose7


def candidate_geometry(xyz, rot, offset, sdk_to_rig):
    x, r = np.asarray(xyz, float), np.asarray(rot, float)
    # sdk_to_rig validates the six original plans [6,64] and matrix handedness.
    poses = sdk_to_rig(x, r)
    if poses.shape != (6,N,3):
        raise ProtocolError("expected 6 SDK rear-axle plans with 64 future points")
    return poses, x + r @ offset


def require_time_and_scope(snapshot, scope, t_us):
    if not isinstance(snapshot, Snapshot) or snapshot.current.scope != scope:
        raise ProtocolError("world and request identity disagree")
    if snapshot.current.t_us != us(t_us):
        raise ProtocolError("stale snapshot")


class C01Adapter:
    """C01 road-edge proxy only. Align the static map once per session.

    A new map type, new box orientation or a new rig convention must be
    validated explicitly. Do not silently substitute a different footprint.
    """
    def __init__(self, scope, grid, sdk_to_rig, *, edge, split, lane, extent,
                 vehicle_size, rig_to_box, road_source):
        if road_source != "road_edge_proxy":
            raise ProtocolError("needs a separate verified surface backend")
        if grid.RES != RES or not np.array_equal(grid.LOW, LOW) or not np.array_equal(grid.HIGH, HIGH):
            raise ProtocolError("C01 grid mismatch")
        self.scope, self.grid = scope, grid
        self.sdk_to_rig = sdk_to_rig
        self.dims = positive_size(vehicle_size)
        b = pose7(rig_to_box)
        if np.linalg.norm(b[3:6]) > 1e-6:
            raise ProtocolError("C01 box rotation differs from identity")
        self.offset = b[:3]
        self.extent = immutable(extent, (6,))
        if (self.extent[3:5] <= self.extent[:2]).any():
            raise ProtocolError("invalid map bounds")
        rail = immutable(edge)
        line = immutable(lane)
        cut = np.asarray(split)
        if any(a.ndim != 2 or a.shape[1]!=3 for a in [rail,line]):
            raise ProtocolError("map arrays must be [M,3]")
        if (cut.dtype.kind not in "iu" or cut.ndim != 1 or len(cut)<2 or
            cut[0]!=0 or cut[-1]!=len(rail) or np.any(np.diff(cut.astype(np.int64))<2)):
            raise ProtocolError("invalid road edge splits")
        self.mp = grid.map_info(dict(edge=rail, split=cut.astype(np.int64), lane=line))

    def query(self, snapshot, *, scope, t_us, xyz, rot):
        require_time_and_scope(snapshot, self.scope, t_us)
        require_time_and_scope(snapshot, scope, t_us)
        poses, centers = candidate_geometry(xyz,rot,self.offset,self.sdk_to_rig)
        # C01's time_mask samples indices 1..64. Position 0 is deliberately
        # unavailable. Only ONE ego rig exists in this minimal view.
        a = np.full((N+1,len(snapshot.keys),7), np.nan)
        a[1:] = snapshot.poses
        d = dict(actors=a, rig=snapshot.current.pose_w_rig[None,:].copy(),
                 valid=np.r_[False,np.ones(N,dtype=bool)], poses=poses[None],
                 centers=centers[None], dims=self.dims, offset=self.offset,
                 extent=self.extent, sizes=snapshot.sizes, channel=snapshot.channels)
        # World coordinates enter here. Do not pass projected_boxes() to grid.
        shared = self.grid.environment(d,0,self.mp)
        layers, meta = self.grid.evaluate_grid(shared)
        for field in ("obs","road","om","rm"):
            if np.shape(layers[field]) != (6,N):
                raise ProtocolError("bad grid shape: "+field)
        ok = (np.isfinite(layers["obs"]).all() and np.isfinite(layers["road"]).all()
              and not layers["om"].any() and not layers["rm"].any())
        return dict(scope=scope,t_us=us(t_us),poses=poses,centers=centers,
                    layers=layers,meta=meta,known=bool(ok))


def rank_for_shadow(batch, *, scope, t_us, edge_idx, initial, progress, scoring):
    """Return the frozen selection, never publish it or change any control."""
    if batch['scope'] != scope or batch['t_us'] != us(t_us):
        raise ProtocolError("stale scoring inputs")
    if not batch["known"]:
        raise ProtocolError("unknown geometry inside the window; retain masks")
    if isinstance(edge_idx,bool) or not isinstance(edge_idx,(int,np.integer)) or not 0<=edge_idx<6:
        raise ProtocolError("invalid Edge index")
    z = batch["layers"]
    scores = scoring.score(batch["poses"],initial,z["obs"],z["road"],progress,
                           signed_o=z["signed_o"], signed_r=z["signed_r"])
    return scoring.choose(scores,int(edge_idx)), scores
