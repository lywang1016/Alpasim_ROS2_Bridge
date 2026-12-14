# SPDX-License-Identifier: Apache-2.0
"""JEPA V2.1 local static map. NumPy only. Inputs in the recorded map frame."""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from auto_annotation.grid import local_xy

N, M = 256, 0.5
CHANNELS = (
    "road_area",
    "road_known",
    "lane_boundary",
    "lane_center",
    "road_edge",
    "wait_line",
    "lane_cos",
    "lane_sin",
    "lane_dir_valid",
)
Z_TOL = 2.5  # conservative pilot heuristic, metres
DIR_COS = math.cos(math.radians(30.0))


def points(poly):
    pts = np.array(
        [[v["x"], v["y"], v["z"]] for v in poly["points"]], np.float64
    ).reshape(-1, 3)
    if not np.isfinite(pts).all() or np.max(np.abs(pts), initial=0) > 1e8:
        raise ValueError("Bad map coordinate")
    keep = np.any(np.diff(pts[:, :2], axis=0) != 0, axis=1)
    pts = pts[np.r_[True, keep]] if len(pts) else pts
    if len(pts) < 2:
        raise ValueError("Empty or degenerate polyline")
    return pts


def local(pts, ref):
    return np.column_stack((*local_xy(pts[:, 0], pts[:, 1], ref), pts[:, 2] - ref[2]))


def oriented(rail, center):
    ends = rail[[0, -1], :2]
    axis = center[[0, -1], :2]

    def cost(a):
        return np.linalg.norm(a - axis, axis=1).sum()

    return rail[::-1] if cost(ends[::-1]) < cost(ends) else rail


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def polygon(left, right):
    """Reject self-intersections, including nonadjacent contacts. Never invent rails."""
    v = np.concatenate([left, right[::-1]])
    v = v[np.any(np.diff(v[:, :2], axis=0, prepend=v[None, -1, :2]) != 0, axis=1)]
    p = v[:, :2] - v[0, :2] if len(v) else v[:, :2]
    n = len(p)
    q = np.roll(p, -1, 0)
    if n < 3 or n > 4096 or abs(cross(p, q).sum()) < 1e-7:
        raise ValueError("Invalid lane polygon size or area")
    d = q - p
    prev = np.roll(d, 1, axis=0)
    if np.any((abs(cross(d, prev)) < 1e-11) & ((d * prev).sum(1) < 0)):
        raise ValueError("Backtracking polygon edge")
    lo, hi = np.minimum(p, q), np.maximum(p, q)
    for start in range(0, n, 128):
        stop = min(start + 128, n)
        i, j = np.nonzero(
            np.all((lo[start:stop, None] <= hi) & (hi[start:stop, None] >= lo), axis=2)
        )
        i += start
        keep = (j > i + 1) & (j - i < n - 1)
        i, j = i[keep], j[keep]

        def touches(i, j):
            a = cross(d[i], p[j] - p[i])
            b = cross(d[i], q[j] - p[i])
            return (np.minimum(a, b) <= 1e-10) & (np.maximum(a, b) >= -1e-10)

        if np.any(touches(i, j) & touches(j, i)):
            raise ValueError("Self-intersecting lane polygon")
    return v


def segment_pixels(start, end):
    """Clip in grid coordinates, split at all cell edges and sample open subsegments."""
    a = N / 2 - start[:, :2] / M
    delta = (start[:, :2] - end[:, :2]) / M
    a = np.where(np.abs(a - np.rint(a)) < 1e-10, np.rint(a), a)
    delta[np.abs(delta) < 1e-10] = 0
    flat = delta == 0
    u, v = -a / np.where(flat, 1, delta), (N - a) / np.where(flat, 1, delta)
    lo = np.maximum(0, np.where(flat, -np.inf, np.minimum(u, v)).max(1))
    hi = np.minimum(1, np.where(flat, np.inf, np.maximum(u, v)).min(1))
    ok = (hi > lo) & ~np.any(flat & ((a < 0) | (a >= N)), axis=1)
    if not np.any(ok):
        return np.empty(0, dtype=np.int64)
    a, delta, lo, hi = a[ok], delta[ok], lo[ok], hi[ok]
    p = a + lo[:, None] * delta
    q = a + hi[:, None] * delta
    d = q - p
    ids = np.arange(len(p))
    parts = [ids, ids]
    times = [np.zeros(len(p)), np.ones(len(p))]
    for ax in range(2):
        first = np.floor(np.minimum(p[:, ax], q[:, ax])).astype(int) + 1
        count = np.maximum(
            0, np.ceil(np.maximum(p[:, ax], q[:, ax])).astype(int) - first
        )
        k = np.repeat(ids, count)
        edges = (
            first[k] + np.arange(len(k)) - np.repeat(np.cumsum(count) - count, count)
        )
        parts.append(k)
        times.append((edges - p[k, ax]) / d[k, ax])
    k = np.concatenate(parts)
    t = np.concatenate(times)
    order = np.lexsort((t, k))
    k, t = k[order], t[order]
    keep = (k[1:] == k[:-1]) & (np.diff(t) > 1e-10)
    idx = k[1:][keep]
    mid = (t[1:] + t[:-1])[keep] / 2
    cells = np.floor(p[idx] + mid[:, None] * d[idx]).astype(int)
    cells = cells[np.all((cells >= 0) & (cells < N), axis=1)]
    return cells[:, 0] * N + cells[:, 1]


def cells_of_poly(p):
    """Even-odd scanline fill at cell centers. Horizontal ties use half-open intervals."""
    a = N / 2 - p[:, :2] / M
    b = np.roll(a, -1, axis=0)
    low = np.maximum(0, np.ceil(np.min(a, axis=0) - 0.5).astype(int))
    high = np.minimum(N, np.floor(np.max(a, axis=0) - 0.5).astype(int) + 1)
    if (low >= high).any():
        return np.empty(0, int)
    rows = np.arange(low[0], high[0])
    cols = np.arange(low[1], high[1])
    y = rows[:, None] + 0.5
    hit = (a[:, 0] > y) != (b[:, 0] > y)
    r, k = np.nonzero(hit)
    x = a[k, 1] + (rows[r] + 0.5 - a[k, 0]) * (b[k, 1] - a[k, 1]) / (b[k, 0] - a[k, 0])
    # Count crossings to the left of the center of each cell via a prefix scan.
    bins = np.clip(np.ceil(x - 0.5).astype(int) - low[1], 0, len(cols))
    step = np.zeros((len(rows), len(cols) + 1), np.int32)
    np.add.at(step, (r, bins), 1)
    ri, ci = np.nonzero(np.cumsum(step[:, :-1], axis=1) % 2)
    return rows[ri] * N + cols[ci]


def nearest(axis, xy):
    """Distance, road elevation and unit tangent at the nearest segment of an ordered line."""
    start = axis[:-1]
    vec = np.diff(axis, axis=0)
    norm2 = np.sum(vec[:, :2] ** 2, axis=1)
    out = np.empty((len(xy), 4), np.float64)
    step = max(1, 100000 // len(vec))
    for off in range(0, len(xy), step):
        diff = xy[off : off + step, None, :] - start[None, :, :2]
        frac = np.clip((diff * vec[:, :2]).sum(2) / norm2, 0, 1)
        dist2 = ((diff - frac[:, :, None] * vec[:, :2]) ** 2).sum(2)
        ii = dist2.argmin(1)
        idx = np.arange(len(ii))
        out[off : off + step] = np.column_stack(
            (
                np.sqrt(dist2[idx, ii]),
                start[ii, 2] + frac[idx, ii] * vec[ii, 2],
                vec[ii, :2] / np.sqrt(norm2[ii, None]),
            )
        )
    return out


def directions(canvas, pieces):
    if not pieces:
        return 0, 0
    cells = np.concatenate([x[0] for x in pieces])
    values = np.concatenate([x[1] for x in pieces])
    order = np.argsort(cells, kind="stable")
    cells, values = cells[order], values[order]
    key, first, count = np.unique(cells, return_index=True, return_counts=True)
    dz = np.maximum.reduceat(values[:, 1], first) - np.minimum.reduceat(
        values[:, 1], first
    )
    layer = dz <= Z_TOL
    canvas[0:2, key[layer]] = 1
    xy = values[:, 2:4]
    ok = layer.copy()
    for i in range(1, int(count.max())):
        idx = np.flatnonzero((count > i) & ok)
        for j in range(i):
            dot = (xy[first[idx] + i] * xy[first[idx] + j]).sum(1)
            ok[idx[dot < DIR_COS - 1e-10]] = False
    vec = np.add.reduceat(xy, first, axis=0)[ok]
    canvas[6:8, key[ok]] = (vec / np.linalg.norm(vec, axis=1)[:, None]).T
    canvas[8, key[ok]] = 1
    return int(np.sum(~layer)), int(np.sum(layer & ~ok))


def extent(pts):
    # Cheap conservative circle/bounding-box rejection before clipping.
    low, high = pts.min(0), pts.max(0)
    return low, high


class StaticMap:
    def __init__(self, vmap):
        if vmap.get("frame_id") != "map":
            raise ValueError("Expected map-frame geometry")
        self.lanes = {}
        self.lines = defaultdict(list)
        self.rejected = []
        self.links = defaultdict(set)
        self.extents = {}
        seen = set()
        for lane in vmap["lanes"]:
            key = str(lane["id"])
            if not key or key in seen:
                raise ValueError("Duplicate or empty lane ID")
            seen.add(key)
            try:
                center = points(lane["centerline"])
                left = oriented(points(lane["left_boundary"]), center)
                right = oriented(points(lane["right_boundary"]), center)
                poly = polygon(left, right)
            except (ValueError, TypeError, KeyError) as exc:
                self.rejected.append([key, str(exc)])
                continue
            self.lanes[key] = (center, left, right, poly)
            self.extents[key] = extent(poly)
            for field in (
                "predecessor_ids",
                "successor_ids",
                "left_adjacent_ids",
                "right_adjacent_ids",
            ):
                for other in lane.get(field, []):
                    self.links[key].add(str(other))
                    self.links[str(other)].add(key)
        if not self.lanes:
            raise ValueError("No valid lane polygons in vector map")
        for name in ("road_edges", "wait_lines"):
            for item in vmap.get(name, []):
                try:
                    pts = points(item["polyline"])
                except (ValueError, TypeError, KeyError) as exc:
                    self.rejected.append([str(item.get("id")), str(exc)])
                    continue
                key = name if not item.get("is_implicit") else "implicit_wait"
                self.lines[key].append((str(item["id"]), pts))
        self.present = np.array(
            [
                1,
                1,
                1,
                1,
                bool(self.lines["road_edges"]),
                bool(self.lines["wait_lines"] or self.lines["implicit_wait"]),
                1,
                1,
                1,
            ],
            bool,
        )

    def raster(self, ref, edge_classes=None, *, vectors=None):
        """Rasterize as usual. Optionally retain the same accepted geometry for display.

        The optional dictionary receives polylines in anchor-frame metres. Keep
        vertices before cell quantization and never interpolate across a rejected
        segment or join different source lines.
        """
        if vectors is not None:
            vectors.clear()
            vectors["road"] = []

        def collect_segments(name, valid, selected):
            paths = []
            offset = 0
            for _, starts, ends in selected:
                size = len(starts)
                ids = np.flatnonzero(valid[offset : offset + size])
                offset += size
                if not ids.size:
                    continue
                # Spatial prefiltering can have removed off-screen segments.
                continuous = (np.diff(ids) == 1) & np.all(
                    ends[ids[:-1]] == starts[ids[1:]], axis=1
                )
                for run in np.split(ids, np.flatnonzero(~continuous) + 1):
                    paths.append(np.vstack((starts[run], ends[run[-1]])))
            vectors[name] = paths

        ref = np.asarray(ref, np.float64)
        if ref.shape != (4,) or not np.isfinite(ref).all():
            raise ValueError("Expected a finite x,y,z,yaw pose")
        edge_classes = edge_classes or {}
        static = np.zeros((9, N * N), np.float32)
        extras = {}
        pieces = []
        axes = {}
        origin = np.zeros((1, 2))
        candidates = []
        for key, (a, b) in self.extents.items():
            if np.max(np.maximum(a[:2] - ref[:2], ref[:2] - b[:2])) > 91:
                continue
            axis = local(self.lanes[key][0], ref)
            axes[key] = axis
            dist, z = nearest(axis, origin)[0, :2]
            if abs(z) <= Z_TOL and dist <= 12:
                candidates.append((dist + abs(z), key))
        # Use the lane closest to the base and follow local topology on a grade.
        # Disconnected surfaces need local elevation evidence.
        connected = set()
        if candidates:
            stack = [min(candidates)[1]]
            while stack:
                k = stack.pop()
                if k in connected:
                    continue
                connected.add(k)
                stack.extend(
                    j for j in self.links[k] if j in axes and j not in connected
                )
        support = (
            np.concatenate([axes[k] for k in sorted(connected)]) if connected else None
        )

        def plausible(pts):
            delta = pts[:, 2].copy()
            if support is not None:
                for i in range(0, len(pts), 512):
                    batch = pts[i : i + 512]
                    d2 = ((batch[:, None, :2] - support[:, :2]) ** 2).sum(2)
                    idx = np.argmin(d2, axis=1)
                    use = d2[np.arange(len(batch)), idx] < 12**2
                    delta[i : i + len(batch)][use] -= support[idx[use], 2]
            return abs(delta) <= Z_TOL

        lines = defaultdict(list)
        skipped = []
        for key, axis in axes.items():
            _, left, right, poly = self.lanes[key]
            if key not in connected and not np.all(plausible(axis)):
                skipped.append(key)
                continue
            for rail in (left, right):
                lines["boundary"].append(local(rail, ref))
            lines["center"].append(axis)
            surface = local(poly, ref)
            if vectors is not None:
                vectors["road"].append(surface)
            cells = cells_of_poly(surface)
            if not len(cells):
                continue
            xy = (N / 2 - 0.5 - np.column_stack(divmod(cells, N))) * M
            pieces.append((cells, nearest(axis, xy)))
        for name, rows in self.lines.items():
            selected = []
            for key, pts in rows:
                pts = local(pts, ref)
                begin, end = pts[:-1], pts[1:]
                intersects = np.all(
                    (np.minimum(begin[:, :2], end[:, :2]) < 65)
                    & (np.maximum(begin[:, :2], end[:, :2]) > -65),
                    axis=1,
                )
                if np.any(intersects):
                    selected.append((key, begin[intersects], end[intersects]))
            if not selected:
                continue
            begin = np.concatenate([x[1] for x in selected])
            end = np.concatenate([x[2] for x in selected])
            mid = (begin + end) * 0.5
            keep = plausible(mid)
            if vectors is not None:
                collect_segments(name, keep, selected)
            pixels = segment_pixels(begin[keep], end[keep])
            if name == "road_edges":
                static[4, pixels] = 1
                if edge_classes:
                    classes = np.concatenate(
                        [
                            np.repeat(edge_classes.get(k, ""), len(start))
                            for k, start, _ in selected
                        ]
                    )
                    for value in ("barrier", "tall_curb"):
                        take = keep & (classes == value)
                        if vectors is not None:
                            collect_segments(value, take, selected)
                        extras[value] = segment_pixels(begin[take], end[take])
            else:
                static[5, pixels] = 1
                extras[name] = pixels
        for j, name in ((2, "boundary"), (3, "center")):
            if vectors is not None:
                vectors[name] = lines[name]
            if lines[name]:
                start = np.concatenate([path[:-1] for path in lines[name]])
                end = np.concatenate([path[1:] for path in lines[name]])
                static[j, segment_pixels(start, end)] = 1
        ambiguous, conflicts = directions(static, pieces)
        shape = (N, N)
        overlays = {}
        for k, pix in extras.items():
            v = np.zeros(N * N, bool)
            v[pix] = True
            overlays[k] = v.reshape(shape)
        stats = dict(
            road_cells=int(static[0].sum()),
            direction_cells=int(static[8].sum()),
            ambiguous_height_cells=ambiguous,
            direction_conflict_cells=conflicts,
            omitted_height_lanes=len(skipped),
            seeded=bool(connected),
            nearest_seed_lane=min(candidates)[1] if candidates else None,
        )
        return static.reshape(9, N, N), overlays, stats
