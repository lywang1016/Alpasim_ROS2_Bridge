# SPDX-License-Identifier: Apache-2.0
"""Offline verification and privileged BEV targets from completed six-view clips."""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import struct
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np
from alpasim_dataset_tools import capture_identity as ci
from alpasim_dataset_tools import jepa_map_store as maps
from alpasim_dataset_tools.jepa_sync import CAMERAS, PROFILE, lines, states, synchronize

from auto_annotation import grid


def coverage_only(raw, complete):
    """Admit finalized, coverage-only failures to an isolated state-only export."""
    seen = {row["scene_id"] for row in complete}
    candidates = [
        p
        for p in raw.glob("test_clip_*.tmp")
        if re.fullmatch(r"test_clip_[0-9]+\.tmp", p.name) and not p.is_symlink()
    ]
    for clip in sorted(
        candidates, key=lambda p: int(p.stem.split("_")[-1]), reverse=True
    ):
        try:
            identity = ci.validate_identity(ci.read_json(clip / "scene_identity.json"))
            report = ci.read_json(clip / "validation.json")
            meta = ci.read_json(clip / "metadata.json")
            checks = report["checks"]
            failed = {k for k in report["required_checks"] if checks[k] is not True}
            if (
                identity["state"] != "invalid"
                or identity["clip_id"] != clip.stem
                or identity["scene_verified"] is not True
                or meta["status"] != "invalid"
                or report["valid"] is not False
                or failed != {"sufficient_coverage"}
                or not all(
                    checks[k] is True
                    for k in (
                        "wizard_and_session_finished",
                        "recording_finished_normally",
                        "source_scene_matches_map",
                        "unique_source_scene",
                        "six_way_sync",
                        "static_policy",
                    )
                )
                or report["map_scene_id"] != identity["scene_id"]
                or identity["scene_id"] in seen
            ):
                continue
            seen.add(identity["scene_id"])
            yield identity
        except (ValueError, KeyError, TypeError, OSError) as exc:
            print(f"Skip unverified {clip.name}: {exc}", file=sys.stderr)


def inspect_clip(clip, identity, *, bev_only=False):
    meta = ci.read_json(clip / "metadata.json")
    if meta["dataset_format_version"] != PROFILE or tuple(
        meta["camera_names"]
    ) != tuple(CAMERAS):
        raise ValueError("Expected a six-camera JEPA recording")
    report = ci.read_json(clip / "validation.json")
    capture = ci.read_json(clip / "capture.json")
    recovered = (
        bev_only
        and identity.get("state") == "invalid"
        and clip.name == identity["clip_id"] + ".tmp"
    )
    if (not report["valid"] and not recovered) or not report["checks"][
        "wizard_and_session_finished"
    ]:
        raise ValueError("Incomplete recording")
    for record in (meta, report):
        for k in ("scene_id", "recording_uuid", "artifact_uuid"):
            if record[k] != identity[k]:
                raise ValueError(f"Mismatched {k}")
    vmap = ci.read_json(clip / "map/vector_map.json")
    if vmap["scene_id"] != identity["scene_id"] or vmap["frame_id"] != "map":
        raise ValueError("Map identity mismatch")
    mesh_path = maps.location(clip, "mesh")
    available = capture["static_available"]
    if available != report["static_available"] or available != mesh_path.is_dir():
        raise ValueError("Inconsistent static geometry availability")
    mesh = grid.mesh_columns(mesh_path, identity) if available else None
    messages = states(clip)
    rows, summary = synchronize(clip, messages)
    if (
        rows != list(lines(clip / "frames.jsonl"))
        or not rows
        or summary != report["sync"]
    ):
        raise ValueError("Raw timestamps/images differ from finalized index")
    image_index = {} if bev_only else {r["stamp_ns"]: k for k, r in enumerate(rows)}
    aligned = [
        dict(stamp_ns=t, frame_row=image_index.get(t, -1))
        for t in sorted(messages["ego"].keys() & messages["actors"].keys())
    ]
    return aligned, summary, vmap, mesh, messages


def save_preview(path, bev):
    # Dependency-free PNG for a quick check before a long collection.
    colors = {
        32: (55, 91, 106),
        16: (162, 184, 190),
        64: (197, 119, 70),
        128: (250, 196, 53),
        8: (74, 60, 84),
        4: (88, 107, 128),
        2: (102, 158, 255),
        1: (255, 96, 80),
    }
    img = np.full((*bev.shape, 3), (14, 23, 31), dtype=np.uint8)
    for bit, rgb in colors.items():
        img[(bev & bit) != 0] = rgb
    n = bev.shape[0] // 2
    a, b = slice(n - 2, n + 2), slice(n - 1, n + 1)
    img[a, b] = img[b, a] = (36, 241, 162)
    big = img.repeat(2, axis=0).repeat(2, axis=1)

    def chunk(tag, payload):
        return (
            struct.pack("!I", len(payload))
            + tag
            + payload
            + struct.pack("!I", zlib.crc32(tag + payload))
        )

    header = struct.pack("!2I5B", big.shape[1], big.shape[0], 8, 2, 0, 0, 0)
    pixels = b"".join(b"\0" + row.tobytes() for row in big)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(pixels))
        + chunk(b"IEND", b"")
    )


def build_arrays(messages, rows, vmap, mesh, cfg):
    ptr = [0]
    ids = []
    classes = []
    boxes = []
    stamps = np.array([row["stamp_ns"] for row in rows], np.int64)
    poses = np.array([messages["ego"][t][1] for t in stamps], np.float64)
    for t in stamps:
        for track, label, box in messages["actors"][t][1]:
            ids.append(track)
            classes.append(label)
            boxes.append(box)
        ptr.append(len(ids))
    boxes = np.asarray(boxes, np.float64).reshape(-1, len(grid.BOX_FIELDS))
    m = cfg["meters_per_pixel"]
    n = cfg["size"]
    layers = grid.map_layers(vmap, m)
    bev = np.empty((len(rows), n, n), np.uint8)
    for k, pose in enumerate(poses):
        bev[k] = grid.raster(pose, boxes[slice(ptr[k], ptr[k + 1])], layers, mesh, n, m)
    anchors = np.asarray(
        grid.anchors(stamps, cfg["history"], cfg["future"], cfg["stride"]), np.int64
    )
    return dict(
        stamp_ns=stamps,
        frame_row=np.array([r["frame_row"] for r in rows], np.int32),
        bev=bev,
        ego_xyzyaw=poses,
        ptr=np.asarray(ptr, np.int64),
        boxes=boxes,
        track_id=np.asarray(ids, dtype=str),
        label_class=np.asarray(classes, dtype=str),
        anchors=anchors,
    )


def produce(out, clip, identity, rows, vmap, mesh, cfg, messages):
    dest = out / identity["clip_id"]
    if dest.exists():
        meta = ci.read_json(dest / "meta.json")
        if (
            meta.get("config") != cfg
            or meta["recording_uuid"] != identity["recording_uuid"]
            or meta["scene_id"] != identity["scene_id"]
        ):
            raise ValueError(
                "Different settings/source in existing labels. Choose another output directory."
            )
        with np.load(dest / "bev.npz", allow_pickle=False) as data:
            if data["stamp_ns"].tolist() != [r["stamp_ns"] for r in rows] or len(
                data["bev"]
            ) != len(rows):
                raise ValueError("Label and raw times differ")
            if data["frame_row"].tolist() != [r["frame_row"] for r in rows]:
                raise ValueError("Camera associations changed")
            return data["anchors"].tolist()
    arrays = build_arrays(messages, rows, vmap, mesh, cfg)
    meta = dict(
        config=cfg,
        clip=identity["clip_id"],
        raw_directory=clip.name,
        source_passed_six_camera_capture=not clip.name.endswith(".tmp"),
        scene_id=identity["scene_id"],
        artifact_uuid=identity["artifact_uuid"],
        recording_uuid=identity["recording_uuid"],
        static_available=mesh is not None,
        frames=len(rows),
        anchors=len(arrays["anchors"]),
        bits=grid.BITS,
        box_fields=grid.BOX_FIELDS,
        pose_fields=["map_x", "map_y", "map_z", "yaw_rad"],
        frame="base_link per frame, yaw only, x up / y left",
        semantics="Privileged simulator labels. Zero = no positive label, not observed free. No visibility mask.",
        action="Executed ego x, y, yaw in the t0 frame. This field belongs to training targets or action conditioning.",
    )
    with tempfile.TemporaryDirectory(dir=out, prefix=".bev-") as tmp:
        target = Path(tmp) / clip.name
        target.mkdir()
        ci.atomic_json(target / "meta.json", meta)
        np.savez_compressed(target / "bev.npz", **arrays)
        save_preview(target / "preview.png", arrays["bev"][len(rows) // 2])
        if len(arrays["anchors"]):
            k = int(arrays["anchors"][0])
            w = grid.load_window(target, k)
            if not np.array_equal(w["bev_history"][-1], arrays["bev"][k]):
                raise ValueError("Reference frame round-trip failed")
        target.rename(dest)
    return arrays["anchors"].tolist()


def run(a):
    raw = a.raw
    if not raw.is_dir():
        raise ValueError(f"No raw directory {raw}")
    ids = ci.scan_complete_clips(raw)
    unfinished = list(raw.glob("test_clip_*.tmp"))
    if a.bev_only:
        extra = list(coverage_only(raw, ids))
        print(
            f"{len(ids)} completed, {len(extra)} coverage-only clips for BEV. No image windows will be exported."
        )
        ids.extend(extra)
    else:
        print(
            f"{len(ids)} completed. Ignoring {len(unfinished)} incomplete directories."
        )
    if not ids:
        raise ValueError(
            "No completed clips. Check reports/logs/recorder.log and *.tmp/validation.json."
        )
    cfg = dict(
        format="jepa-bev-v1",
        history=a.history,
        future=a.future,
        stride=a.stride,
        meters_per_pixel=a.mpp,
        size=a.size,
    )
    if a.bev_only:
        cfg["bev_only"] = True
    out = a.out
    if out:
        if raw.is_relative_to(out) or out.is_relative_to(raw):
            raise ValueError("Use separate sibling output and raw roots")
        out.mkdir(parents=True, exist_ok=True)
        if (out / "summary.json").exists() and ci.read_json(out / "summary.json")[
            "config"
        ] != cfg:
            raise ValueError(
                "Different output settings. Use a new label directory for --bev-only."
            )
    totals = dict(
        frames=0,
        aligned_six=0,
        windows=0,
        bev_windows=0,
        static=0,
        bytes=0,
        ok=0,
        errors=0,
    )
    all_windows = []
    paired_windows = []
    for info in ids:
        recovered = a.bev_only and info.get("state") == "invalid"
        clip = raw / (info["clip_id"] + (".tmp" if recovered else ""))
        try:
            rows, s, vmap, mesh, messages = inspect_clip(
                clip, info, bev_only=a.bev_only
            )
            if out:
                valid = produce(out, clip, info, rows, vmap, mesh, cfg, messages)
            else:
                valid = grid.anchors(
                    [r["stamp_ns"] for r in rows], a.history, a.future, a.stride
                )
            if not valid:
                raise ValueError(
                    "No contiguous BEV window for this history/future length"
                )
            used = sum(f.stat().st_size for f in clip.rglob("*") if f.is_file())
            paired = 0
            for k in valid:
                row = (
                    info["clip_id"],
                    info["scene_id"],
                    info["recording_uuid"],
                    k,
                    rows[k]["stamp_ns"],
                    int(mesh is not None),
                )
                all_windows.append(row)
                if all(
                    rows[i]["frame_row"] >= 0
                    for i in range(k - a.history + 1, k + a.future + 1)
                ):
                    paired_windows.append(row)
                    paired += 1
            totals["ok"] += 1
            totals["frames"] += len(rows)
            totals["aligned_six"] += s["matched"]
            totals["windows"] += paired
            totals["bev_windows"] += len(valid)
            totals["static"] += int(mesh is not None)
            totals["bytes"] += used
            print(
                f"{clip.name} {info['scene_id']} six={s['matched']}/{s['expected_span']} "
                f"longest={s['longest_run']} windows={paired} bev_windows={len(valid)} "
                f"mesh={mesh is not None} raw={used/2**20:.1f} MiB",
                flush=True,
            )
        except (
            OSError,
            KeyError,
            ValueError,
            TypeError,
            OverflowError,
            EOFError,
        ) as exc:
            totals["errors"] += 1
            print(f"ERROR {clip}: {exc}", file=sys.stderr)
    if out:
        names = []
        for name, index in (("windows", paired_windows), ("windows_bev", all_windows)):
            if a.bev_only and name == "windows":
                continue
            target = out / (name + (".partial.csv" if totals["errors"] else ".csv"))
            tmp = target.with_suffix(".tmp")
            with tmp.open("w", newline="", encoding="utf8") as stream:
                writer = csv.writer(stream)
                writer.writerow(
                    [
                        "clip_id",
                        "scene_id",
                        "recording_uuid",
                        "anchor",
                        "stamp_ns",
                        "static_available",
                    ]
                )
                writer.writerows(index)
            os.replace(tmp, target)
            names.append(target.name)
        ci.atomic_json(out / "summary.json", dict(**totals, config=cfg, index=names))
    catalog = ci.control_dir(raw) / "candidates.csv"
    if catalog.exists() and totals["ok"]:
        with catalog.open(encoding="utf8", newline="") as stream:
            n = len({row["scene_id"] for row in csv.DictReader(stream)})
        approx = n * totals["bytes"] / totals["ok"] / 2**30
        print(
            f"Raw projection for {n} catalog scenes from {totals['ok']} clips: ~{approx:.1f} GiB. "
            f"Free now: {shutil.disk_usage(raw).free/2**30:.1f} GiB (excludes labels and scratch from estimate)."
        )
    print(json.dumps(totals, indent=2))
    return int(totals["errors"] > 0)


def cli(args=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["audit", "bev"])
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path, nargs="?")
    p.add_argument(
        "--bev-only",
        action="store_true",
        help="Only output state-based windows. Include finalized clips that failed solely on camera coverage.",
    )
    p.add_argument("--history", type=int, default=10)
    p.add_argument("--future", type=int, default=64)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--mpp", type=float, default=0.5)
    a = p.parse_args(args)
    if (a.out is None) != (a.mode == "audit") or min(a.history, a.future, a.stride) < 1:
        p.error(
            "Use audit RAW or bev RAW OUTPUT with positive history, future and stride"
        )
    if a.size % 2 or not 16 <= a.size <= 1024 or not 0.05 <= a.mpp <= 5:
        p.error("Choose an even size 16..1024 and 0.05..5 metres/pixel")
    a.raw = a.raw.expanduser().resolve()
    try:
        if a.out:
            a.out = a.out.expanduser().resolve()
            if a.raw.is_relative_to(a.out) or a.out.is_relative_to(a.raw):
                p.error("Use a separate output outside the raw dataset")
            with ci.ExclusiveLease(a.out / ".bev.lock"):
                return run(a)
        return run(a)
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(f"{a.mode} stopped: {exc}")


if __name__ == "__main__":
    sys.exit(cli())
