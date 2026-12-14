# SPDX-License-Identifier: Apache-2.0
"""Step 5. Offline BEV map QA on completed recordings, never a training data writer."""

from __future__ import annotations

import argparse
import base64
import html
import json
import math
import re
import struct
import sys
import tempfile
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
from alpasim_dataset_tools import capture_identity as ci
from alpasim_dataset_tools import jepa_map_store as store
from alpasim_dataset_tools import jepa_sync as sync

from auto_annotation import grid as v1
from auto_annotation import maps
from auto_annotation import preview_svg as svg
from auto_annotation.static_map import CHANNELS, Z_TOL, M, N, StaticMap, local

ACTORS = svg.ACTORS
LABELS = {
    word: i
    for i, words in enumerate(
        (
            "vehicle auto automobile car passenger_car truck heavy_truck bus trailer other_vehicle",
            "pedestrian person stroller",
            "cycle bicycle bike cyclist rider motorcycle motorcyclist scooter",
        )
    )
    for word in words.split()
}
PALETTE = {
    "bg": "#0d1a26",
    "road": "#2d465a",
    "center": "#50b1b9",
    "boundary": "#95afc2",
    "edge": "#ff966d",
    "wait": "#ffdc61",
    "implicit": "#a992c4",
    "conflict": "#745134",
    "vehicle": "#68b7ff",
    "pedestrian": "#fc81ae",
    "cycle": "#b5e68a",
    "other": "#d6c6f5",
    "ego": "#4df1be",
    "barrier": "#ff6d58",
    "tall_curb": "#ffad76",
}


def kind(label):
    return LABELS.get(re.sub(r"[\s/-]+", "_", str(label).lower().strip()), 3)


def raw_check(vmap, folder, manifest):
    """Only transfer edge categories across unique IDs and geometrically verified lines."""
    if manifest is None:
        return dict(status="VECTOR_ONLY"), {}
    import pyarrow.parquet as pq

    group_names = [k for k, v in manifest["groups"].items() if v["summary"]["lanes"]]
    if len(group_names) != 1:
        return (
            dict(
                status="NO_UNIQUE_PARQUET_LANE_SOURCE",
                map_status=manifest["map_status"],
            ),
            {},
        )
    root = group_names[0]
    summary = dict(
        status="COMPARED",
        group=root,
        map_status=manifest["map_status"],
        counts=manifest["groups"][root]["summary"],
    )
    categories = {}
    specs = [
        (
            "lane",
            "lanes",
            [("left_boundary", "left_rail"), ("right_boundary", "right_rail")],
        ),
        ("road_boundary", "road_edges", [("polyline", "location")]),
        ("wait_line", "wait_lines", [("polyline", "location")]),
    ]

    def xyz(seq):
        return np.array([[p["x"], p["y"], p["z"]] for p in seq], np.float64)

    for raw, vector, fields in specs:
        name = f"{root}/{raw}.parquet"
        if name not in manifest["files"]:
            continue
        records = {}
        for batch in pq.ParquetFile(folder / name).iter_batches(
            batch_size=2048, use_threads=False
        ):
            for row in batch.to_pylist():
                record = (row.get("key") or {}).get("map_id")
                if record is not None:
                    key = str(record)
                    records[key] = None if key in records else row.get(raw)
        residual = []
        skipped = matched = 0
        entries = vmap.get(vector, [])
        freq = Counter(str(entry["id"]) for entry in entries)
        for obj in entries:
            k = str(obj["id"])
            entry = records.get(k)
            if not entry or freq[k] != 1:
                continue
            matched += 1
            errors = []
            for one, two in fields:
                try:
                    a, b = xyz(obj[one]["points"]), xyz(entry[two])
                except (KeyError, TypeError, ValueError):
                    break
                if (
                    len(a) < 2
                    or a.shape != b.shape
                    or not np.isfinite(a).all()
                    or not np.isfinite(b).all()
                ):
                    break
                errors.append(
                    min(np.linalg.norm(a - x, axis=1).max() for x in (b, b[::-1]))
                )
            if len(errors) != len(fields):
                skipped += 1
                continue
            error = float(max(errors))
            residual.append(error)
            if raw == "road_boundary" and error <= 0.05 and entry.get("category"):
                categories[k] = str(entry["category"])
        summary[raw] = dict(
            vector_count=len(entries),
            id_match=matched,
            uncomparable=skipped,
            checked=len(residual),
            within_5cm=sum(x <= 0.05 for x in residual),
            max_xyz_error_m=max(residual, default=None),
        )
    summary["edge_types"] = dict(Counter(categories.values()))
    return summary, categories


def actors_at(actors, ref):
    by_class = [[] for _ in ACTORS]
    visible = []
    for track, label, box in actors:
        actor_class = kind(label)
        x, y = v1.local_xy(box[0], box[1], ref)
        if max(abs(x), abs(y)) >= N * M / 2 + 0.5 * math.hypot(*box[4:6]):
            continue
        by_class[actor_class].append(box)
        visible.append(
            [
                str(track),
                str(label),
                actor_class,
                *[round(v, 5) for v in (x, y, box[3] - ref[3], *box[4:6])],
            ]
        )
    occupancy = np.zeros((4, N, N), np.uint8)
    for mask, boxes in zip(occupancy, by_class):
        if boxes:
            v1.boxes_on_grid(mask, np.array(boxes, np.float64), ref, M)
    return occupancy > 0, visible


def bitset(data):
    return base64.b64encode(np.packbits(data > 0).tobytes()).decode("ascii")


def frame_info(
    static,
    extras,
    stats,
    ref,
    boxes,
    actors,
    history,
    stamp,
    anchor,
    relative,
    has_ego=True,
):
    rows, cols = np.nonzero(static[8])
    choose = (rows % 10 == 5) & (cols % 10 == 5)
    arrows = [
        [
            int(r),
            int(c),
            round(float(static[6, r, c]), 4),
            round(float(static[7, r, c]), 4),
        ]
        for r, c in zip(rows[choose], cols[choose])
    ]
    masks = {
        name: bitset(static[i])
        for name, i in (("road", 0), ("boundary", 2), ("center", 3), ("edge", 4))
    }
    masks["conflict"] = bitset((static[0] > 0) & (static[8] == 0))
    for name, key in (
        ("wait", "wait_lines"),
        ("implicit", "implicit_wait"),
        ("barrier", "barrier"),
        ("tall_curb", "tall_curb"),
    ):
        if key in extras:
            masks[name] = bitset(extras[key])
    for name, occ in zip(ACTORS, boxes):
        if np.any(occ):
            masks[name] = bitset(occ)
    return dict(
        masks=masks,
        stats=stats,
        arrows=arrows,
        actors=actors,
        history=history,
        ref=list(map(float, ref)),
        anchor=int(anchor),
        stamp=str(stamp),
        relative=round(relative, 2),
        ego=has_ego,
    )


def png(path, frame):
    """Portable lossless 3x QA export. The anchor marker is never in the NPZ."""

    def color(key):
        return list(bytes.fromhex(PALETTE[key][1:]))

    rgb = np.full((N, N, 3), color("bg"), np.uint8)
    for key, layer in frame["masks"].items():
        mask = np.unpackbits(np.frombuffer(base64.b64decode(layer), np.uint8)).reshape(
            N, N
        )
        rgb[mask > 0] = color(key)
    img = rgb.repeat(3, axis=0).repeat(3, axis=1)
    if frame["ego"]:
        pos = 3 * N // 2
        for i in range(11):
            img[pos - 9 + i, pos - i // 2 - 1 : pos + i // 2 + 1] = color("ego")
        img[pos : pos + 6, pos - 2 : pos + 2] = color("ego")

    def part(name, body):
        return (
            struct.pack("!I", len(body))
            + name
            + body
            + struct.pack("!I", zlib.crc32(name + body))
        )

    pixels = b"".join(b"\0" + r.tobytes() for r in img)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + part(b"IHDR", struct.pack("!IIBBBBB", N * 3, N * 3, 8, 2, 0, 0, 0))
        + part(b"IDAT", zlib.compress(pixels, 6))
        + part(b"IEND", b"")
    )


def overview(geom):
    return [
        [[round(float(a), 2), round(float(b), 2)] for a, b in center[:, :2]]
        for center, _, _, _ in geom.lanes.values()
    ]


def page(target, scenes, title="JEPA · BEV V2.1"):
    template = Path(__file__).with_name("preview.html").read_text(encoding="utf8")
    payload = json.dumps(
        dict(
            scenes=scenes,
            palette=PALETTE,
            controls=svg.CONTROLS,
            order=svg.ORDER,
            svgHeader=svg.header(PALETTE),
        ),
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    target.write_text(
        template.replace("@@TITLE@@", html.escape(title)).replace(
            "@@PAYLOAD@@", payload.replace("<", "\\u003c")
        ),
        encoding="utf8",
    )


def read_clip(clip, pref):
    ident = maps.clip_identity(clip, pref)
    report = ci.read_json(clip / "validation.json")
    capture = ci.read_json(clip / "capture.json")
    if (
        not report["checks"]["wizard_and_session_finished"]
        or not report["checks"]["recording_finished_normally"]
        or capture["profile"] != sync.PROFILE
    ):
        raise ValueError("Incomplete six-camera capture")
    folder = store.location(clip, "raw")
    vector = clip / "map/vector_map.json"
    if vector.is_symlink():
        raise ValueError("Unexpected vector map symlink")
    vmap = ci.read_json(vector)
    if vmap["scene_id"] != ident["scene_id"] or vmap.get("frame_id") != "map":
        raise ValueError("Wrong vector map")
    manifest = maps.validate_existing(folder, ident, pref) if folder.exists() else None
    if not manifest and report["checks"].get("map_raw_verified"):
        raise ValueError("Missing previously verified raw map")
    raw, edge_classes = raw_check(vmap, folder, manifest)
    states = sync.states(clip)
    times = sorted(states["ego"].keys() & states["actors"].keys())
    if (
        not times
        or (times[-1] - times[0]) > 3600 * sync.TICK
        or any((t - times[0]) % sync.TICK for t in times)
    ):
        raise ValueError("Bad aligned 10 Hz state timeline")
    for row in sync.lines(clip / "frames.jsonl"):
        if not all(
            row["stamp_ns"] in states[key]
            and states[key][row["stamp_ns"]][0] == row[key + "_line"]
            for key in ("actors", "ego")
        ):
            raise ValueError("State records no longer match the image index")
    anchors = v1.anchors(times, 10, 64)
    if not anchors:
        raise ValueError("No continuous 10+64 frame window")
    return ident, StaticMap(vmap), raw, edge_classes, states, times, anchors


def sample(clip, pref, directory, frames):
    ident, geom, raw, edge_classes, states, times, anchors = read_clip(clip, pref)
    directory.mkdir()
    chosen = (
        anchors
        if frames == 0
        else [
            anchors[i]
            for i in np.linspace(0, len(anchors) - 1, min(frames, len(anchors)))
            .round()
            .astype(int)
        ]
    )
    if frames == 1:
        chosen = [anchors[len(anchors) // 2]]
    result = dict(
        clip=clip.name,
        scene_id=ident["scene_id"],
        scene_index=int(ident["scene_index"]),
        artifact_uuid=ident["artifact_uuid"],
        recording_uuid=ident["recording_uuid"],
        split=pref["split"],
        map_check=raw,
        valid_lanes=len(geom.lanes),
        rejected=geom.rejected,
        aligned=len(times),
        windows=len(anchors),
        selected=chosen,
        frames=[],
    )
    ui = dict(
        name=clip.name,
        scene=ident["scene_id"],
        split=pref["split"],
        lanes=len(geom.lanes),
        rejected=len(geom.rejected),
        count=len(anchors),
        overview=overview(geom),
        frames=[],
        check=raw["status"],
        lane_check=raw.get("lane"),
    )
    poses = np.array([states["ego"][t][1] for t in times])
    for k in chosen:
        t = times[k]
        ref = poses[k]
        vectors = {}
        static, extras, stats = geom.raster(ref, edge_classes, vectors=vectors)
        occ, actors = actors_at(states["actors"][t][1], ref)
        hist = local(poses[k - 9 : k + 1], ref)[:, :2].round(5).tolist()
        index = f"anchor_{k:03d}"
        frame = frame_info(
            static, extras, stats, ref, occ, actors, hist, t, k, (t - times[0]) / 1e9
        )
        frame["art"] = svg.layers(frame, vectors, PALETTE)
        (directory / (index + ".svg")).write_text(
            svg.standalone(frame["art"], PALETTE), encoding="utf8"
        )
        ui["frames"].append(frame)
        counts = Counter(ACTORS[a[2]] for a in actors)
        item = dict(
            anchor_index=k,
            t0_ns=t,
            file=index,
            nearby_actor_counts=dict(counts),
            **stats,
        )
        result["frames"].append(item)
        png(directory / (index + ".png"), frame)
        np.savez_compressed(
            directory / (index + ".npz"),
            static_map=static,
            static_features_present=geom.present,
            t0_ns=np.int64(t),
            ego_xyzyaw=ref,
            channel_names=np.array(CHANNELS),
            scene_id=ident["scene_id"],
            recording_uuid=ident["recording_uuid"],
            actor_occupancy=occ,
            actor_class_names=np.array(ACTORS),
            meters_per_cell=np.float64(M),
            **{f"diagnostic_{k}": v for k, v in extras.items()},
        )
    if not any(r["road_cells"] for r in result["frames"]):
        raise ValueError(
            "No road surfaces in sampled views. Check coordinate alignment."
        )
    result["warn_no_seed"] = sum(not r["seeded"] for r in result["frames"])
    return result, ui


def run(raw, out, start, end, frames):
    if not raw.is_dir() or out.is_relative_to(raw):
        raise ValueError(
            "Use an existing recording root and a separate output directory"
        )
    choices = maps.selection()
    clips = ci.scan_complete_clips(raw)
    selected = []
    for meta in clips:
        clip = raw / meta["clip_id"]
        ident = ci.read_json(clip / "scene_identity.json")
        index = int(ident["scene_index"])
        if start <= index <= end:
            selected.append((index, clip, meta["scene_id"]))
    if not selected:
        raise ValueError("No completed clip in selected index range")
    out.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="preview-", dir=out))
    report = dict(
        format="jepa-static-preview-v2.1",
        channels=list(CHANNELS),
        size=N,
        meters_per_cell=M,
        height_tolerance_m=Z_TOL,
        requested_scene_range=[start, end],
        samples_per_clip=frames,
        split_sha256=maps.SPLIT_SHA,
        clips=[],
        errors=[],
    )
    views = []
    for _, clip, scene in sorted(selected):
        try:
            if scene not in choices:
                raise ValueError("Outside frozen scene split")
            result, ui = sample(clip, choices[scene], run_dir / clip.name, frames)
            views.append(ui)
            report["clips"].append(result)
            print(
                f"{clip.name} {result['split']} valid_lanes={result['valid_lanes']} rejected={len(result['rejected'])} "
                f"states={result['aligned']} windows={result['windows']} previews={len(ui['frames'])} "
                f"unseeded={result['warn_no_seed']} source={ui['check']}",
                flush=True,
            )
        except (
            OSError,
            ValueError,
            RuntimeError,
            KeyError,
            TypeError,
            IndexError,
        ) as exc:
            report["errors"].append(dict(clip=clip.name, reason=str(exc)))
            print(f"{clip.name} ERROR {exc}", file=sys.stderr)
    ci.atomic_json(run_dir / "summary.json", report)
    if views:
        page(run_dir / "index.html", views)
        print("Open:", (run_dir / "index.html").as_uri())
    print("Preview report:", run_dir / "summary.json")
    return int(bool(report["errors"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("start", type=int, nargs="?", default=1)
    parser.add_argument("end", type=int, nargs="?", default=2)
    parser.add_argument(
        "--frames",
        type=int,
        default=5,
        help="Evenly spaced valid anchors per clip. 0 exports all anchors.",
    )
    a = parser.parse_args()
    if not 1 <= a.start <= a.end or a.frames < 0:
        parser.error("Expected a positive scene range and non-negative preview count")
    return run(
        a.raw.expanduser().resolve(),
        a.output.expanduser().resolve(),
        a.start,
        a.end,
        a.frames,
    )


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, KeyError, OSError) as err:
        sys.exit(f"Preview stopped: {err}")
