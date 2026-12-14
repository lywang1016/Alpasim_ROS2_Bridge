# SPDX-License-Identifier: Apache-2.0
"""Replay the raw-to-BEV and saved observation-to-signal paths without running ONNX."""

import numpy as np
from alpasim_dataset_tools import capture_identity as ci
from alpasim_dataset_tools import jepa_map_store as store
from alpasim_dataset_tools import jepa_sync as sync

from auto_annotation import batch_labels, control_bev, fusion, lights, preview, signals
from auto_annotation.static_map import N


def static_and_actors(src, folder):
    if src.xodr_evidence is not None:
        classes = {}
    else:
        _, classes = preview.raw_check(
            src.vector, store.location(src.clip, "raw"), src.manifest
        )
    with np.load(folder / "scene_bev.npz", allow_pickle=False) as archive:
        masks = archive["packed"]
        directions = archive["lane_direction"]
    blank = np.zeros((N, N), bool)
    series = sync.lines(folder / "scene_frames.jsonl")
    boxes = 0
    for i, (frame, row) in enumerate(zip(src.frames, series, strict=True)):
        t = frame["stamp_ns"]
        ref = src.states["ego"][t][1]
        actors = src.states["actors"][t][1]
        if (
            any(frame[k] != row[k] for k in ("images", "ego_line", "actors_line"))
            or list(ref) != row["ego_xyzyaw"]
        ):
            raise ValueError(f"Raw image or pose reference changed at {t}")
        for (track, label, box), saved in zip(actors, row["actors"], strict=True):
            if (
                track != saved["track_id"]
                or label != saved["label"]
                or list(box) != saved["box"]
                or saved["category"] != preview.ACTORS[preview.kind(label)]
            ):
                raise ValueError(f"Actor mismatch at {t}")
            boxes += 1
        static, extra, stats = src.geom.raster(ref, classes)
        dynamic, _ = preview.actors_at(actors, ref)
        expected = [
            *static[:6],
            static[8],
            *(extra.get(k, blank) for k in batch_labels.MASKS[7:]),
            *dynamic,
        ]
        rebuilt = np.packbits(np.asarray(expected, bool), axis=-1, bitorder="little")
        if not np.array_equal(masks[i], rebuilt):
            raise ValueError(f"Static or actor grid differs from raw input at {t}")
        if (
            not np.allclose(static[6:8], directions[i], atol=1e-6, rtol=0)
            or stats != row["map_stats"]
        ):
            raise ValueError(f"Lane direction or map statistics mismatch at {t}")
    return boxes


def traffic(src, folder):
    cid = src.clip.name
    a, b, c = [folder / k / cid for k in ("signals", "controls", "fusion")]
    ident = signals.maps.clip_identity(src.clip, src.pref)
    links, _, _ = signals.read_map(src.clip, ident, src.pref)
    graph = control_bev.graph(links)
    data = ci.read_json(c / "control_graph.json")
    if data != dict(**src.key, **graph, coverage=control_bev.coverage(graph)):
        raise ValueError("Control graph differs from the recorded map")
    painter = control_bev.WaitGrid(graph)
    opts = ci.read_json(b.parent / "summary.json")
    confirm = opts["confirm"]
    if (
        confirm != opts["sign_settings"]["confirm"]
        or type(confirm) is not int
        or confirm < 1
    ):
        raise ValueError("Inconsistent confirmation settings")
    history = lights.History(confirm)
    with np.load(c / "wait_bev.npz", allow_pickle=False) as archive:
        packed = archive["packed"]
    paths = [
        a / "projections.jsonl",
        b / "lights.jsonl",
        b / "signs.jsonl",
        c / "control_frames.jsonl",
    ]
    series = [sync.lines(p) for p in paths]
    prev = None
    count = 0
    for frame, projection, ll, ss, stored in zip(src.frames, *series, strict=True):
        i, t, ref = fusion.aligned(projection, ll, ss, src.key, prev)
        prev = i, t
        obs = fusion.evidence(graph, projection, ll, ss, history)
        groups = control_bev.states(graph, obs)
        if (
            frame["stamp_ns"] != t
            or stored["ego_xyzyaw"] != ref
            or stored["observations"] != obs
            or any(stored[k] != groups[k] for k in ("lanes", "waiting"))
            or not np.array_equal(packed[i], painter.render(ref, groups["waiting"]))
        ):
            raise ValueError(f"Control or wait grid mismatch at {t}")
        count += len(obs)
    return count


def replay(src, folder):
    return dict(
        actor_boxes_checked=static_and_actors(src, folder),
        control_observations_checked=traffic(src, folder),
        replayed_frames=len(src.frames),
    )


def rail_distances(queries, rails):
    """One-way 3D distances. Never use proximity to attach a traffic rule."""
    if not queries:
        return dict(samples=0)
    q = np.asarray(queries, dtype=np.float64)
    sample = q[np.linspace(0, len(q) - 1, min(len(q), 512), dtype=int)]
    a = np.concatenate([rail[:-1] for rail in rails])
    delta = np.concatenate([np.diff(rail, axis=0) for rail in rails])
    norm = np.sum(delta * delta, axis=-1)
    distances = np.full(len(sample), np.inf)
    for j in range(0, len(a), 2048):
        block = slice(j, j + 2048)
        for i in range(0, len(sample), 32):
            rows = slice(i, i + 32)
            v = sample[rows, None, :] - a[block]
            t = np.clip((v * delta[block]).sum(axis=-1) / norm[block], 0, 1)
            off = v - t[..., None] * delta[block]
            d = np.sqrt(np.min((off * off).sum(axis=-1), axis=1))
            distances[rows] = np.minimum(d, distances[rows])
    return dict(
        samples=len(sample),
        p50_m=round(float(np.median(distances)), 4),
        p95_m=round(float(np.percentile(distances, 95)), 4),
        within_50cm=round(float(np.mean(distances <= 0.5)), 4),
    )


def unmatched_rails(src):
    roots = [k for k, g in src.manifest["groups"].items() if g["summary"]["lanes"]]
    if len(roots) != 1:
        return {}
    path = store.location(src.clip, "raw") / roots[0] / "lane.parquet"
    rows, _ = signals.maps.table(path.read_bytes(), src.key)
    rails = [
        line for _, left, right, _ in src.geom.lanes.values() for line in (left, right)
    ]
    pts = []
    for row in rows:
        lane = row.get("lane") or {}
        for field in ("left_rail", "right_rail"):
            seq = lane.get(field)
            if signals.fields.line(seq):
                pts.extend(
                    [p[k] for k in "xyz"] for p in seq if signals.fields.point(p)
                )
    return rail_distances(pts, rails)
