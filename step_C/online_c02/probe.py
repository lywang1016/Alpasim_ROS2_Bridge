"""Independent on-demand raster diagnostic, using C01's span.cpp via cells().

No mapping of unknown regions to safe space. These sparse occupancy samples
contain no road-interior classification. Never pass dilated cells to S v1.
"""
from dataclasses import dataclass
import numpy as np
from .clock import ProtocolError
from .world import LOW, HIGH, MARGIN, RES

SHAPE = np.rint((HIGH-LOW)/RES).astype(int)
DISK = np.array([(dx,dy) for dx in range(-2,3) for dy in range(-2,3)
                 if (dx*dx+dy*dy)*RES*RES <= MARGIN*MARGIN],dtype=np.int32)


def expand(ij):
    if not len(ij):
        return np.empty((0,2),dtype=np.int32)
    points = (np.asarray(ij)[:,None,:] + DISK[None]).reshape(-1,2)
    inside = ((points >= 0) & (points < SHAPE)).all(1)
    return np.unique(points[inside],axis=0)


@dataclass(frozen=True)
class Feature:
    tick: int  # 1..64, constant roads use tick 0
    kind: str
    object_index: int
    channel: int
    z_world: tuple
    raw: np.ndarray
    margin: np.ndarray


def raster(snapshot, road_segments_w, cells):
    """Yield one feature per visible footprint or road segment, for testing.

    cells is the existing C01 grid.cells callable. Keep z and per-object
    identities. Empty cells on a small visible shape remain explicit.
    """
    boxes = snapshot.projected_boxes()
    for i, p in enumerate(boxes["corners"]):
        if (p.max(0)<LOW).any() or (p.min(0)>=HIGH).any():
            continue
        ij = cells(np.vstack([p,p[0]]))
        h,z = boxes["height"][i]*.5,boxes["z_world"][i]
        yield Feature(int(boxes["tick"][i]),"object",int(boxes["actor"][i]),
                      int(boxes["channel"][i]),(z-h,z+h),ij,expand(ij))
    seg = np.asarray(road_segments_w,float)
    if seg.ndim!=3 or seg.shape[1:]!=(2,3) or not np.isfinite(seg).all():
        raise ProtocolError("need world segments [E,2,3]")
    local = snapshot.local(seg)[...,:2]
    for i,p in enumerate(local):
        if (p.max(0)<LOW).any() or (p.min(0)>=HIGH).any():
            continue
        ij = cells(p)
        yield Feature(0,"road",i,-1,tuple(seg[i,:,2]),ij,expand(ij))
