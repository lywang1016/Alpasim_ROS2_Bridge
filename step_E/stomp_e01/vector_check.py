"""Independent geometry for reporting only. Uses GEOS and segment clipping."""

import numpy as np
import shapely as sh


def body_corners(center, yaw, dims):
    unit = np.exp(1j * yaw)
    offsets = (dims[0] * np.array([-1, 1, 1, -1]) + 1j * dims[1] * np.array([-1, -1, 1, 1])) / 2
    p = center[:, 0, None] + 1j * center[:, 1, None] + unit[:, None] * offsets
    return np.stack([p.real, p.imag], axis=-1)


def rail_depth(lines, center, yaw, dims):
    """Max of lower envelope of four affine insets over a segment."""
    z = (
        (lines[:, :, 0] - center[:, 0, None]) + 1j * (lines[:, :, 1] - center[:, 1, None])
    ) * np.exp(-1j * yaw[:, None])
    h = dims[:2] * 0.5
    d = np.stack([h[0] - z.real, h[0] + z.real, h[1] - z.imag, h[1] + z.imag], axis=1)
    a, b = d[:, :, 0], d[:, :, 1]
    v = b - a
    ans = np.maximum(a.min(axis=1), b.min(axis=1))
    for i in range(4):
        for j in range(i):
            slope = v[:, i] - v[:, j]
            t = np.divide(a[:, j] - a[:, i], slope, out=np.zeros(len(a)), where=slope != 0)
            ans = np.maximum(ans, (a + v * np.clip(t, 0, 1)[:, None]).min(axis=1))
    return np.maximum(0.0, ans)


def static_gap(polys, obj, dims):
    """Erode rectangles with square corners for the overlap branch."""
    d = sh.distance(polys, obj)
    hit = d == 0
    l = np.zeros(hit.sum())
    h = l + min(dims[:2]) * 0.5
    for _ in range(36 if hit.any() else 0):
        mid = (l + h) / 2
        yes = sh.intersects(sh.buffer(polys[hit], -mid, join_style="mitre"), obj)
        l = np.where(yes, mid, l)
        h = np.where(yes, h, mid)
    d[hit] = -l
    return np.minimum(10, d)


class VectorCheck:
    def __init__(self, mp, rig, rot, dims):
        self.dims = dims
        self.xyz = rig[:3]
        self.rot = rot
        # Project the original map, without using the active set of the planner.
        self.world = mp.edges
        local = rot.inv().apply((mp.edges - self.xyz).reshape(-1, 3)).reshape(-1, 2, 3)
        self.xy = local[:, :, :2]
        self.segments = sh.linestrings(self.xy)
        self.tree = sh.STRtree(self.segments)

    def evaluate(self, center, yaw):
        body = body_corners(center, yaw, self.dims)
        p = sh.polygons(body)
        world = self.rot.apply(center) + self.xyz
        # Intersect expanded bounding boxes, then enforce the 3 m layer rule.
        lo = body.min(axis=1) - 2.25
        hi = body.max(axis=1) + 2.25
        i, j = self.tree.query(sh.box(*lo.T, *hi.T))
        a, b = self.world[j, 0], self.world[j, 1]
        d = b[:, :2] - a[:, :2]
        t = np.sum((world[i, :2] - a[:, :2]) * d, axis=1) / np.sum(d * d, axis=1)
        valid = np.abs(a[:, 2] + np.clip(t, 0, 1) * (b[:, 2] - a[:, 2]) - world[i, 2]) <= 3.0
        mixed = (np.abs(a[:, 2] - world[i, 2]) <= 3) != (np.abs(b[:, 2] - world[i, 2]) <= 3)
        i, j = i[valid], j[valid]
        gap = sh.distance(p[i], self.segments[j])
        hit = gap == 0
        if hit.any():
            k = i[hit]
            gap[hit] = -rail_depth(self.xy[j[hit]], center[k], yaw[k], self.dims)
        out = np.full(len(center), 2.0)
        np.minimum.at(out, i, gap)
        edges = np.unique(j)
        return body, out, edges, int(mixed.sum())
