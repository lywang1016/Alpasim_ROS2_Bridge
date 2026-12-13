# SPDX-License-Identifier: Apache-2.0
"""Strict frame matching for the six-camera GT capture profile. Times are integer ns."""
from __future__ import annotations

import json
import math
from pathlib import Path

from .capture_identity import read_json

PROFILE = "jepa-6cam-v1"
TICK = 100_000_000
CAMERAS = {
    "front_wide": "camera_front_wide_120fov",
    "front_tele": "camera_front_tele_30fov",
    "cross_left": "camera_cross_left_120fov",
    "cross_right": "camera_cross_right_120fov",
    "rear": "camera_rear_left_70fov",
    "rear_right": "camera_rear_right_70fov",
}
STATES = {"ego": "ego/ego_state.jsonl", "actors": "actors/current.jsonl"}


def lines(path):
    with path.open(encoding="utf8") as stream:
        for line in stream:
            yield json.loads(line)


def stamp_ns(msg):
    stamp = msg["stamp"]
    ns = int(stamp["nanosec"])
    if not 0 <= ns < 10**9:
        raise ValueError("Bad ROS stamp")
    return int(stamp["sec"]) * 10**9 + ns


def pose_xyzyaw(pose):
    p, q = pose["position"], pose["orientation"]
    x, y, z, w = (float(q[k]) for k in "xyzw")
    if not 0.98 < x * x + y * y + z * z + w * w < 1.02:
        raise ValueError("Invalid pose quaternion")
    result = (
        *(float(p[k]) for k in "xyz"),
        math.atan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z)),
    )
    if not all(map(math.isfinite, result)):
        raise ValueError("Non-finite pose")
    return result


def actor_rows(msg):
    seen = set()
    for a in msg["actors"]:
        track = str(a["track_id"])
        if track.upper() == "EGO":
            continue
        if not track or track in seen:
            raise ValueError(f"Missing or repeated actor ID {track!r}")
        seen.add(track)
        dims = tuple(float(a["dimensions"][k]) for k in "xyz")
        if not all(math.isfinite(d) and d > 0 for d in dims):
            raise ValueError(f"Invalid actor extent {track}")
        if not isinstance(a["is_static"], bool):
            raise ValueError(f"Invalid is_static for {track}")
        yield track, str(a["label_class"]), (
            *pose_xyzyaw(a["pose"]),
            *dims,
            int(a["is_static"]),
        )


def states(clip):
    data = {}
    for name, rel in STATES.items():
        table = data[name] = {}
        for line, row in enumerate(lines(clip / rel)):
            msg = row["message"]
            stamp = stamp_ns(msg)
            if msg["pose_frame_id"] != "map" or stamp in table:
                raise ValueError(
                    f"{name} has duplicate stamp or non-map pose at {stamp}"
                )
            if name == "ego":
                if msg["child_frame_id"] != "base_link":
                    raise ValueError("Expected base_link ego")
                val = pose_xyzyaw(msg)
            else:
                val = list(actor_rows(msg))
            table[stamp] = (line, val)
    return data


def segments(stamps):
    start = 0
    for i in range(1, len(stamps)):
        if int(stamps[i]) - int(stamps[i - 1]) != TICK:
            yield start, i
            start = i
    if len(stamps):
        yield start, len(stamps)


def state_gaps(summary):
    """Describe missing state pairs on the same grid used for acceptance."""
    gaps = summary["missing_ns"]
    stamps = sorted(set(gaps["ego"]) | set(gaps["actors"]))
    runs = [
        {"first_ns": stamps[a], "last_ns": stamps[b - 1], "ticks": b - a}
        for a, b in segments(stamps)
    ]
    return dict(
        missing=len(stamps),
        longest=max((r["ticks"] for r in runs), default=0),
        runs=runs,
    )


def synchronize(clip, tables=None):
    """Join on exact shutter-close stamps. Never infer time from a file number."""
    if tables is None:
        tables = states(clip)
    data = {k: {t: v[0] for t, v in d.items()} for k, d in tables.items()}
    dims = {}
    for cam, logical in CAMERAS.items():
        calibration = read_json(clip / "calibration" / (cam + ".json"))
        if calibration.get("logical_id") != logical or not calibration.get(
            "available_camera"
        ):
            raise ValueError(f"Missing or wrong calibration for {cam}")
        table = data[cam] = {}
        root = clip / "cameras" / cam
        for row in lines(root / "timestamps.jsonl"):
            t = int(row["stamp_ns"])
            if t in table or row["frame_id"] != logical + "_optical":
                raise ValueError(
                    f"Duplicate time or optical frame mismatch in {cam} at {t}"
                )
            dim = [int(row["width"]), int(row["height"])]
            if min(dim) <= 0 or dims.setdefault(cam, dim) != dim:
                raise ValueError(f"Inconsistent {cam} size")
            name = row["image_path"]
            if name != f"{int(row['frame_index']):06d}.jpg":
                raise ValueError(f"Bad image name in {cam}")
            size = int(row["jpeg_bytes"])
            if size <= 0 or (root / name).stat().st_size != size:
                raise ValueError(f"Incomplete image {cam}/{name}")
            table[t] = str(Path("cameras") / cam / name)
    times = sorted(set().union(*data.values()))
    if not times or any((t - times[0]) % TICK for t in times):
        sample = {k: list(v)[:3] for k, v in data.items()}
        raise ValueError(
            f"No frames or incompatible 10 Hz sample phases, first stamps {sample}"
        )
    if times[-1] - times[0] > 3600 * TICK:
        raise ValueError("Timestamp span exceeds a single NuRec clip")
    full = range(times[0], times[-1] + TICK, TICK)
    matched = [t for t in full if all(t in table for table in data.values())]
    rows = [
        dict(
            stamp_ns=t,
            ego_line=data["ego"][t],
            actors_line=data["actors"][t],
            images={cam: data[cam][t] for cam in CAMERAS},
        )
        for t in matched
    ]
    summary = {
        "streams": {k: len(v) for k, v in data.items()},
        "image_size_wh": dims,
        "missing_ns": {k: [t for t in full if t not in v] for k, v in data.items()},
        "matched": len(rows),
        "expected_span": len(full),
        "coverage": len(rows) / len(full),
        "longest_run": max((b - a for a, b in segments(matched)), default=0),
        "step_ns": TICK,
    }
    return rows, summary
