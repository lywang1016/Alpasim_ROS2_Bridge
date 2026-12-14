# SPDX-License-Identifier: Apache-2.0
"""Map and oriented footprint rasterization. Only NumPy is needed to read a window."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from alpasim_dataset_tools.capture_identity import read_json
from alpasim_dataset_tools.jepa_sync import TICK, segments

BITS = {
    "nonstatic_actor": 1,
    "static_actor": 2,
    "mesh_ground_ref": 4,
    "mesh_uncertain": 8,
    "lane_boundary": 16,
    "lane_center": 32,
    "road_edge": 64,
    "wait_line": 128,
}
BOX_FIELDS = [
    "map_x",
    "map_y",
    "map_z",
    "yaw",
    "length",
    "width",
    "height",
    "is_static",
]


def local_xy(x, y, ref):
    c, s = math.cos(ref[3]), math.sin(ref[3])
    dx, dy = x - ref[0], y - ref[1]
    return c * dx + s * dy, c * dy - s * dx


def local_poses(poses, ref):
    x, y = local_xy(poses[:, 0], poses[:, 1], ref)
    d = poses[:, 3] - ref[3]
    return np.stack((x, y, np.arctan2(np.sin(d), np.cos(d))), axis=-1).astype(
        np.float32
    )


def boxes_on_grid(out, boxes, ref, m):
    """Positive-area intersection of a rotated box and each pixel by separating axes."""
    n = out.shape[0]
    half = n / 2
    if not len(boxes):
        return
    x, y = local_xy(boxes[:, 0], boxes[:, 1], ref)
    near = np.maximum(abs(x), abs(y)) < half * m + 0.5 * np.hypot(
        boxes[:, 4], boxes[:, 5]
    )
    for k in np.flatnonzero(near):
        a, b = boxes[k, 4:6] / (2 * m)
        theta = boxes[k, 3] - ref[3]
        c, s = math.cos(theta), math.sin(theta)
        h = abs(c) * a + abs(s) * b
        w = abs(s) * a + abs(c) * b
        r, u = half - x[k] / m, half - y[k] / m
        i, j = max(0, math.floor(r - h)), max(0, math.floor(u - w))
        top, end = min(n, math.ceil(r + h)), min(n, math.ceil(u + w))
        if i >= top or j >= end:
            continue
        dx = (r - 0.5 - np.arange(i, top))[:, None]
        dy = (u - 0.5 - np.arange(j, end))[None, :]
        extra = 0.5 * (abs(c) + abs(s))
        hit = (
            (abs(dx * c + dy * s) < a + extra - 1e-8)
            & (abs(dy * c - dx * s) < b + extra - 1e-8)
            & (abs(dx) < h + 0.5 - 1e-8)
            & (abs(dy) < w + 0.5 - 1e-8)
        )
        out[i:top, j:end][hit] |= 2 if boxes[k, 7] else 1


def line_points(poly, m):
    points = np.asarray([[p["x"], p["y"]] for p in poly["points"]], dtype=np.float64)
    if not len(points):
        return
    if not np.isfinite(points).all():
        raise ValueError("Non-finite map point")
    yield points[:1]
    for start, stop in zip(points[:-1], points[1:]):
        steps = math.ceil(math.dist(start, stop) / (0.4 * m))
        if steps > 100000:
            raise ValueError("Unreasonable map segment")
        if steps:
            yield np.linspace(start, stop, steps + 1)[1:]


def map_layers(vmap, m):
    if vmap["frame_id"] != "map":
        raise ValueError("Expected map frame")
    groups = {16: [], 32: [], 64: [], 128: []}
    for lane in vmap["lanes"]:
        for name in ("left_boundary", "right_boundary"):
            groups[16].extend(line_points(lane[name], m))
        groups[32].extend(line_points(lane["centerline"], m))
    for name, bit in (("road_edges", 64), ("wait_lines", 128)):
        for entry in vmap[name]:
            groups[bit].extend(line_points(entry["polyline"], m))
    return {b: np.concatenate(group) for b, group in groups.items() if group}


def mesh_columns(root, identity):
    meta = read_json(root / "metadata.json")
    if (
        meta["scene_id"] != identity["scene_id"]
        or meta["scene_uuid"] != identity["artifact_uuid"]
        or meta["frame_id"] != "map"
        or meta["grid_origin_xy_m"] != [0.0, 0.0]
    ):
        raise ValueError("Wrong geometry for this recording")
    with np.load(root / "columns.npz", allow_pickle=False) as data:
        i, j, z0, z1, f = (
            data[k] for k in ("grid_i", "grid_j", "min_z", "max_z", "flags")
        )
    grid = float(meta["config"]["grid_size_xy_m"])
    if not (
        0 < grid < 100
        and len(i)
        and all(a.shape == (len(i),) for a in (i, j, z0, z1, f))
        and np.isfinite(z0).all()
        and np.isfinite(z1).all()
        and np.all(z1 >= z0)
    ):
        raise ValueError("Bad static columns")
    # Ground reference available with neither outside-coverage nor tall-column flags.
    return (i + 0.5) * grid, (j + 0.5) * grid, z0, z1, (f == 1)


def scatter(out, x, y, ref, m, bit):
    n = out.shape[0]
    forward, left = local_xy(x, y, ref)
    r = np.floor(n * 0.5 - forward / m).astype(np.int64)
    c = np.floor(n * 0.5 - left / m).astype(np.int64)
    mask = (r >= 0) & (r < n) & (c >= 0) & (c < n)
    out[r[mask], c[mask]] |= bit


def raster(ref, boxes, layers, mesh, n, m):
    bev = np.zeros((n, n), dtype=np.uint8)
    for bit, xy in layers.items():
        scatter(bev, xy[:, 0], xy[:, 1], ref, m, bit)
    if mesh is not None:
        x, y, z0, z1, ground = mesh
        near = (z0 <= ref[2] + 2.5) & (z1 >= ref[2] - 0.3)
        for bit, flag in ((4, ground), (8, ~ground)):
            mask = near & flag
            scatter(bev, x[mask], y[mask], ref, m, bit)
    boxes_on_grid(bev, boxes, ref, m)
    return bev


def anchors(stamps, history, future, stride=1):
    if min(history, future, stride) < 1:
        raise ValueError("History (including t0), future and stride must be positive")
    return [
        k
        for a, b in segments(stamps)
        for k in range(a + history - 1, b - future, stride)
    ]


def load_window(directory, anchor, history=None, future=None):
    """Window indexed by matched frame number. No pickle or image decoder needed.

    actor bits are rasterized directly from world boxes, including agents that
    would be cropped by a future moving ego grid. Static map is held at t0.
    """
    directory = Path(directory)
    meta = read_json(directory / "meta.json")
    cfg = meta["config"]
    history = cfg["history"] if history is None else history
    future = cfg["future"] if future is None else future
    start, stop = anchor - history + 1, anchor + future + 1
    with np.load(directory / "bev.npz", allow_pickle=False) as data:
        t = data["stamp_ns"]
        if (
            min(history, future) < 1
            or start < 0
            or stop > len(t)
            or not np.all(np.diff(t[start:stop]) == TICK)
        ):
            raise ValueError("Window crosses a gap or clip boundary")
        pose = data["ego_xyzyaw"]
        boxes, ptr = data["boxes"], data["ptr"]
        ref = pose[anchor]
        maps = np.empty((history + future, cfg["size"], cfg["size"]), np.uint8)
        maps[:] = data["bev"][anchor] & np.uint8(252)
        for i, k in enumerate(range(start, stop)):
            boxes_on_grid(
                maps[i], boxes[slice(ptr[k], ptr[k + 1])], ref, cfg["meters_per_pixel"]
            )
        positions = local_poses(pose[start:stop], ref)
        boundary = anchor + 1
        return dict(
            history_ns=t[start:boundary],
            future_ns=t[boundary:stop],
            bev_history=maps[:history].copy(),
            bev_future=maps[history:].copy(),
            ego_history=positions[:history].copy(),
            ego_action=positions[history:].copy(),
            history_indices=np.arange(start, anchor + 1),
            image_rows=[
                int(i) if i >= 0 else None for i in data["frame_row"][start:boundary]
            ],
            static_available=meta["static_available"],
        )
