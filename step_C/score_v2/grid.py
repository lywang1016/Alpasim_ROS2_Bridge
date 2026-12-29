"""One time-aligned, height-aware environment per decision. No outcome data."""

import ctypes as ct
from scipy.spatial import cKDTree
import shapely as sh
from common import *
from footprint_depth import signed_min

# BEV01 span kernel. Only closed rectangles and two-point segments are passed.
lib = ct.CDLL(str(Path(os.environ["T"]) / "span.so"))
F = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
I = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
ci = ct.c_int
lib.pairs.argtypes = [F, I, ci, I, ci, ct.c_double, ct.c_double, ct.c_double, ci, F]
lib.pairs.restype = None
lib.occupied.argtypes = [F, ci, ct.c_double, ct.c_double, ct.c_double, ci, I, ci]
lib.occupied.restype = ci
M = 384


def closed(a):
    return np.concatenate([a, a[..., :1, :]], axis=-2)


def cells(x):
    a = np.ascontiguousarray(x, dtype=float)
    size = int(np.prod(np.ceil(np.ptp(a, axis=0) / RES) + 4))
    out = np.empty((size, 2), np.int32)
    n = lib.occupied(a, len(a), RES, 0.0, 0.0, 0, out, size)
    check(n >= 0, "span capacity")
    return out[:n]


def distances(ego, objects, edges, ij):
    e = closed(ego)
    q = closed(objects)
    lengths = np.repeat([5, 2], [len(e) + len(q), len(edges)])
    offsets = np.cumsum(np.r_[0, lengths], dtype=np.int32)
    coords = np.ascontiguousarray(np.concatenate([a.reshape(-1, 2) for a in [e, q, edges]]), dtype=float)
    links = np.ascontiguousarray(ij, dtype=np.int32).reshape(-1, 2)
    check(links.size == 0 or (links.min() >= 0 and links.max() < len(lengths)), "pair bounds")
    out = np.empty(len(links))
    lib.pairs(coords, offsets, len(lengths), links, len(links), RES, 0.0, 0.0, 0, out)
    return out


def nearest(indices, entity, dist):
    a = np.full(M, np.inf)
    id0 = np.full(M, -1, np.int32)
    np.minimum.at(a, indices, dist)
    ok = (dist == a[indices]) & np.isfinite(dist)
    # Stable attribution when several entities touch simultaneously.
    ix = np.flatnonzero(ok)
    idx, first = np.unique(indices[ix], return_index=True)
    id0[idx] = entity[ix[first]]
    return a, id0


def segment_data(xyz, split):
    keep = np.ones(len(xyz) - 1, bool)
    keep[split[1:-1] - 1] = False
    keep &= np.linalg.norm(np.diff(xyz[:, :2], axis=0), axis=1) > 1e-7
    u = np.flatnonzero(keep)
    return np.stack([xyz[u], xyz[u + 1]], axis=1), np.searchsorted(split, u, side="right") - 1


def endpoint_mask(seg):
    pts = seg.reshape(-1, 3)
    tree = cKDTree(pts)
    return (tree.query(pts, k=2)[0][:, 1] > 0.25).reshape(-1, 2)


def map_info(d):
    seg, ids = segment_data(d["edge"], d["split"])
    # Measured map support uses lane or road-rail samples, never lane as road boundary.
    anchors = np.vstack([d["lane"], d["edge"]])
    return seg, ids, endpoint_mask(seg), anchors, cKDTree(anchors)


def time_mask(d, i):
    seq = i + np.arange(1, 65)
    covered = seq < len(d["valid"])
    good = covered.copy()
    good[covered] = d["valid"][seq[covered]]
    return seq, covered, good


def environment(d, i, mp):
    # Only the current rig is accessible here, and only non-ego future poses.
    rig = d["rig"][i]
    o = rig[:3]
    rot = Rotation.from_quat(rig[3:]).as_matrix()
    c = d["centers"][i].reshape(M, 3)
    ego = xy_corners(c, d["poses"][i, :, :, 2].ravel(), d["dims"])
    world = c @ rot.T + o
    seq, covered, good = time_mask(d, i)
    actor = d["actors"][seq[covered]]
    t, j = np.nonzero(np.isfinite(actor[..., 0]))
    a = actor[t, j]
    pos = (a[:, :3] - o) @ rot
    orient = rot.T @ Rotation.from_quat(a[:, 3:]).as_matrix()
    body = xy_corners(pos, np.arctan2(orient[:, 1, 0], orient[:, 0, 0]), d["sizes"][j])
    low = body.min(1)
    high = body.max(1)
    possible = np.flatnonzero(((low < HIGH) & (high >= LOW)).all(1))
    # Intersect full outlines, including objects with a centre outside the image.
    border = ((low[possible] < LOW) | (high[possible] >= HIGH)).any(1)
    keep = ~border
    if border.any():
        keep[border] = sh.intersects(
            sh.polygons(body[possible[border]]), sh.box(*LOW, *np.nextafter(HIGH, -np.inf))
        )
    ind = possible[keep]
    partial = border[keep]
    # A rectangle containing a disk of radius >= half a pixel diagonal has a centre.
    small = d["sizes"][j[ind], :2].min(1) < np.sqrt(2) * RES
    empty = np.zeros(len(ind), bool)
    for f in np.flatnonzero(partial | small):
        empty[f] = len(cells(closed(body[ind[f]]))) == 0
    raw, edge_id, ends, anchors, tree = mp
    # Every road segment, including segments with outside endpoints.
    seg = (raw - o) @ rot
    near = ((seg.min(1)[:, :2] < HIGH) & (seg.max(1)[:, :2] >= LOW)).all(1)
    v = np.flatnonzero(near)
    # Confirm map vicinity at body centre and all four corners, in 3-D.
    corners = np.dstack((ego, np.broadcast_to(c[:, None, 2:3], (M, 4, 1)))) @ rot.T + o
    points = np.concatenate([world[:, None, :], corners], 1)
    k, idx = tree.query(points, k=1)
    local = (k <= 6.0) & (np.abs(anchors[idx, 2] - points[..., 2]) <= 3.0)
    extent = d["extent"]
    interior = ((corners[:, :, :2] >= extent[:2] + 2.25) & (corners[:, :, :2] < extent[3:5] - 2.25)).all(
        (1, 2)
    )
    proof = interior & local.all(1)
    return dict(
        start=d["offset"],
        ego=ego,
        world=world,
        centers=c,
        seq=seq,
        covered=covered,
        good=good,
        vehicle_height=d["dims"][2],
        t=t[ind],
        j=j[ind],
        body=body[ind],
        actor_z=a[ind, 2],
        height=d["sizes"][j[ind], 2],
        partial=partial,
        empty=empty,
        types=d["channel"][j[ind]],
        actor_count=len(t),
        edge=seg[v, :, :2],
        edge_id=edge_id[v],
        edge_world=raw[v],
        ends=ends[v],
        support=proof,
        extent=interior,
        anchor=k.max(1),
        local=local.all(1),
    )


def links(g):
    ego = g["ego"]
    lo = ego.min(1)
    hi = ego.max(1)
    # Minima are exact up to saturation. A skipped segment can save at most
    # sqrt(2)*r/2 by being represented at the centre of a touched cell.
    body = g["body"]
    a = g["t"][None] + 64 * np.arange(6)[:, None]
    ab = body.min(1)
    bb = body.max(1)
    near = ((lo[a] - 10.25 <= bb) & (hi[a] + 10.25 >= ab)).all(2)
    z = np.abs(g["world"][a, 2] - g["actor_z"]) <= (g["vehicle_height"] + g["height"]) / 2
    u, v = np.nonzero(near & z)
    q = a[u, v]
    edge = g["edge"]
    tree = sh.STRtree(sh.linestrings(edge))
    h, e = tree.query(sh.box(*(lo - 2.25).T, *(hi + 2.25).T))
    s = g["edge_world"][e]
    seg = s[:, 1] - s[:, 0]
    dseg = g["world"][h] - s[:, 0]
    frac = np.sum(dseg[:, :2] * seg[:, :2], axis=1) / np.sum(seg[:, :2] ** 2, axis=1)
    dz = np.abs(s[:, 0, 2] + np.clip(frac, 0, 1) * seg[:, 2] - g["world"][h, 2])
    ok = dz <= 3.0
    dz_end = np.abs(g["world"][h, None, 2] - s[:, :, 2])
    ambiguous = (dz_end.min(1) <= 3) & (dz_end.max(1) > 3)
    endpoints = g["ends"][e]
    beyond = ((frac < 0) & endpoints[:, 0]) | ((frac > 1) & endpoints[:, 1])
    return dict(
        q=q,
        v=v,
        h=h[ok],
        e=e[ok],
        beyond=beyond[ok],
        ambig=h[ambiguous],
        z_skip=int((near & ~z).sum()),
        edge_skip=int((~ok).sum()),
    )


def evaluate_grid(g):
    k = links(g)
    q, v, h, e = k["q"], k["v"], k["h"], k["e"]
    pair = np.vstack([np.c_[q, M + v], np.c_[h, M + len(g["body"]) + e]])
    d = distances(g["ego"], g["body"], g["edge"], pair)
    obj, who = nearest(q, g["j"][v], d[: len(v)])
    edge = d[len(v) :]
    road, which = nearest(h, g["edge_id"][e], edge)
    o_roi = ((g["ego"] >= LOW + 10.25) & (g["ego"] < HIGH - 10.25)).all((1, 2))
    r_roi = ((g["ego"] >= LOW + 2.25) & (g["ego"] < HIGH - 2.25)).all((1, 2))
    # Reason codes apply only to their own layer. Unknown never receives a cap.
    om = np.zeros(M, np.int8)
    rm = np.zeros(M, np.int8)
    om[~o_roi] = 3
    om[q[g["empty"][v]]] = 4
    om[~np.tile(g["good"], 6)] = 2
    om[~np.tile(g["covered"], 6)] = 1
    rm[~r_roi] = 3
    rm[~g["extent"]] = 5
    rm[~g["local"]] = 6
    rm[k["ambig"]] = 7
    # End of an unconnected chain is not evidence of a boundary beyond its tip.
    tip = np.zeros(M, bool)
    closest_tip = np.zeros(M, bool)
    tip[h[k["beyond"] & (edge <= 2.25)]] = True
    closest_tip[h[k["beyond"] & (edge == road[h])]] = True
    # Preserve observed rail contacts. Do not infer a missing continuation.
    rm[tip & closest_tip & (road > 2)] = 8
    rpoly = sh.polygons(g["ego"])
    line = sh.linestrings(g["edge"])
    gap_o = sh.distance(rpoly[q], sh.polygons(g["body"])[v])
    gap_r = sh.distance(rpoly[h], line[e])
    physical, physical_who = nearest(q, g["j"][v], gap_o)
    physical_r, physical_edge = nearest(h, g["edge_id"][e], gap_r)
    # With no oriented drivable surface, a centre crossing followed by loss
    # of footprint overlap is an outside warning only, not an exterior label.
    center = g["centers"].reshape(6, 64, 3)[:, :, :2]
    origin = np.broadcast_to(np.array(g["start"])[:2], (6, 1, 2))
    start = np.concatenate([origin, center[:, :-1]], axis=1)
    move = sh.linestrings(np.stack([start, center], axis=2).reshape(M, 2, 2))
    cross = np.zeros(M, bool)
    cross[h[sh.intersects(move[h], line[e])]] = True
    outside = np.maximum.accumulate(cross.reshape(6, 64), axis=1).ravel() & (physical_r > 0)

    def limit(d, s, missing):
        return np.where(missing != 0, np.nan, np.minimum(d, s))

    # For this line-only proxy there is no topological road exterior.
    v = dict(
        obs=limit(obj, 10, om),
        road=limit(road, 2, rm),
        om=om,
        rm=rm,
        obs_cap=(obj > 10) & (om == 0),
        road_cap=(road > 2) & (rm == 0),
        obs_id=np.where((obj <= 10) & (om == 0), who, -1),
        road_id=np.where((road <= 2) & (rm == 0), which, -1),
        signed_o=limit(signed_min(g["ego"], g["body"], q, v, gap_o, physical), 10, om),
        signed_r=limit(signed_min(g["ego"], g["edge"], h, e, gap_r, physical_r), 2, rm),
        box_o=limit(physical, 10, om),
        box_r=limit(physical_r, 2, rm),
        box_edge=np.where(physical_r <= 2, physical_edge, -1),
        box_who=np.where(physical <= 10, physical_who, -1),
        tip=tip,
        center_cross=cross,
        suspect_outside=outside,
        anchor=g["anchor"],
    )
    info = dict(
        target_slots=g["actor_count"],
        retained_slots=len(g["j"]),
        partial=int(g["partial"].sum()),
        degenerate=int(g["empty"].sum()),
        z_rejected=k["z_skip"],
        edge_z_rejected=k["edge_skip"],
        map_samples=len(g["edge"]),
        **dict(zip(CHANNELS, np.bincount(g["types"], minlength=5))),
    )
    return {name: x.reshape(6, 64) for name, x in v.items()}, info
