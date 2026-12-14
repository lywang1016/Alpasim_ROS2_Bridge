# SPDX-License-Identifier: Apache-2.0
"""Step 6A. Project map facilities for inspection. No image classifier or training labels."""

from __future__ import annotations

import argparse
import itertools
import json
import os
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import quote

import numpy as np
from alpasim_dataset_tools import capture_identity as ci
from alpasim_dataset_tools import jepa_map_store as store
from alpasim_dataset_tools import jepa_sync as sync

from auto_annotation import map_fields as fields
from auto_annotation import maps
from auto_annotation import projection as proj
from auto_annotation import xodr
from auto_annotation.static_map import StaticMap

VIEWS = ("front_wide", "front_tele")
SIGNS = np.array(list(itertools.product((-0.5, 0.5), repeat=3)))


def unpack(rows):
    """Keep only typed, resolved pairs. A linked lane is not a verified movement."""
    resolved = {}
    audit = fields.links(rows, resolved=resolved)
    geo, pairs = resolved["geometry"], resolved["pairs"]
    objects = {}
    lanes = {}
    waiting = defaultdict(list)
    for lane, wait in sorted(pairs["wait_line"]):
        waiting[lane].append(wait)
    for kind, prefix in (("traffic_light", "L"), ("traffic_sign", "S")):
        mapping = defaultdict(list)
        for lane, target in sorted(pairs[kind]):
            mapping[target].append(lane)
        for k, (mid, g) in enumerate(sorted(geo[kind].items()), 1):
            category = g.get("category") or "UNSPECIFIED"
            group = (
                "light"
                if prefix == "L"
                else "stop" if category == fields.STOP else "sign"
            )
            record = dict(
                map_id=mid,
                kind=group,
                category=category,
                xyz=proj.values(g["center"], "xyz").tolist(),
                lanes=mapping[mid],
            )
            try:
                dim = proj.values(g["dimensions"], "xyz")
                orientation = proj.unit(proj.values(g["orientation"], "xyzw"))
                if (dim > 0).all():
                    record.update(dim=dim.tolist(), quat=orientation.tolist())
            except (KeyError, TypeError, ValueError):
                pass  # The surveyed center still has usable coordinates.
            objects[f"{prefix}{k:02d}"] = record
            for key in record["lanes"]:
                a = geo["lane"][key]
                lanes[key] = dict(
                    direction=a.get("lane_direction") or "UNKNOWN",
                    left=xy(a["left_rail"]),
                    right=xy(a["right_rail"]),
                    wait=waiting[key],
                )
    wait = {}
    for wid, line in geo["wait_line"].items():
        wait[wid] = dict(
            points=xy(line["location"]),
            implicit=line.get("is_implicit"),
            category=line.get("category") or "UNKNOWN",
        )
    return dict(objects=objects, lanes=lanes, waiting=wait), audit


def xy(curve):
    return [[round(p["x"], 3), round(p["y"], 3)] for p in curve]


def read_map(clip, ident, pref):
    directory = store.location(clip, "raw")
    if not directory.exists():
        raise ValueError(
            "Missing raw map. First run bash auto_annotation/run maps on this recording."
        )
    manifest = maps.validate_existing(directory, ident, pref)
    roots = [k for k, g in manifest["groups"].items() if g["summary"]["lanes"]]
    p = clip / "map/vector_map.json"
    if p.is_symlink():
        raise ValueError("Expected local vector map")
    vm = ci.read_json(p)
    if vm["scene_id"] != ident["scene_id"] or vm["frame_id"] != "map":
        raise ValueError("Wrong scene or coordinate frame in vector map")
    geom = StaticMap(vm)
    if not geom.lanes:
        raise ValueError("No valid vector lanes")
    if not roots and manifest["map_status"] == xodr.STATUS:
        evidence = xodr.inventory(directory, manifest)
        data, audit = xodr.vector_controls(vm, geom, evidence)
    else:
        if len(roots) != 1:
            raise ValueError(
                "Expected one verified Parquet lane source, got " + str(roots)
            )
        root = roots[0]
        rows = {}
        for k in ("lane", "wait_line", "traffic_light", "traffic_sign", "association"):
            name = f"{root}/{k}.parquet"
            if name in manifest["files"]:
                rows[k], _ = maps.table((directory / name).read_bytes(), ident)
        data, audit = unpack(rows)
        if audit["summary"] != manifest["groups"][root]["summary"]:
            raise ValueError(
                "The map association audit no longer matches the recording"
            )
        ros_ids = set(geom.lanes)
        audit.update(
            source=root,
            vector_lane_ids=len(ros_ids),
            shared_lane_ids=len(
                ros_ids
                & {
                    fields.ident((r.get("key") or {}).get("map_id"))
                    for r in rows["lane"]
                }
            ),
            light_table=manifest["groups"][root]["light_table"],
            missing_tables=sorted(
                {"traffic_light", "traffic_sign", "association", "wait_line"}
                - set(rows)
            ),
        )
    # Only use raw rails for highlighted links. The overview uses the original ROS
    # geometry and is intentionally a plan view, not the height-filtered label.
    data["overview"] = dict(
        rails=[
            line[:, :2].round(3).tolist()
            for _, left, right, _ in geom.lanes.values()
            for line in (left, right)
        ],
        edges=[line[:, :2].round(3).tolist() for _, line in geom.lines["road_edges"]],
    )
    return data, audit, geom


def sample_guide(curve):
    # Perspective and F-theta bend straight road segments. Densify in 3D first.
    samples = []
    for a, b in zip(curve, curve[1:]):
        count = int(np.ceil(np.linalg.norm(b - a) / 0.65))
        if count > 2000:
            raise ValueError("Unreasonable wait line length")
        samples.extend(np.linspace(a, b, max(count, 1), endpoint=False))
    return np.array([*samples, curve[-1]])


class Landmarks:
    def __init__(self, objects, wait_lines):
        self.objects = objects
        pts = []
        self.marks = []
        for tag, obj in objects.items():
            center = np.array(obj["xyz"])
            index = len(pts)
            pts.append(center)
            if "quat" in obj:
                corners = (SIGNS * obj["dim"]) @ proj.rotation(np.array(obj["quat"])).T
                pts.extend(center + corners)
            self.marks.append((tag, index, len(pts)))
        self.guides = []
        for key, line in wait_lines:
            start = len(pts)
            pts.extend(sample_guide(line))
            self.guides.append((key, start, len(pts)))
        self.points = np.array(pts, float).reshape(-1, 3)

    def view(self, camera, now, prev, readout):
        use_roll = bool(
            prev is not None
            and 0 < readout <= 1
            and camera.shutter in proj.SHUTTERS[1:5]
        )
        uv, inside = camera.project(self.points, now, prev, readout)
        hits = []
        for tag, i, j in self.marks:
            if not inside[i]:
                continue
            box = None
            if j == i + 9 and inside[i + 1 : j].all():
                q = uv[i + 1 : j]
                box = np.r_[q.min(0), q.max(0)].round(3).tolist()
            hits.append(
                dict(
                    tag=tag,
                    uv=uv[i].round(3).tolist(),
                    box=box,
                    distance_m=round(float(np.linalg.norm(self.points[i] - now[0])), 2),
                )
            )
        hits.sort(
            key=lambda o: (self.objects[o["tag"]]["kind"] == "sign", o["distance_m"])
        )
        guides = []
        for key, i, j in self.guides:
            valid = np.flatnonzero(inside[i:j]) + i
            if len(valid) < 2:
                continue
            for run in np.split(valid, np.flatnonzero(np.diff(valid) > 1) + 1):
                if len(run) > 1:
                    guides.append(dict(id=key, points=uv[run].round(2).tolist()))
        return dict(
            hits=hits,
            guides=guides,
            pose_mode="rolling_estimate" if use_roll else "shutter_close",
        )


def verified_frames(clip):
    report = ci.read_json(clip / "validation.json")
    capture = ci.read_json(clip / "capture.json")
    if (
        capture["profile"] != sync.PROFILE
        or not report["checks"]["wizard_and_session_finished"]
        or not report["checks"]["recording_finished_normally"]
    ):
        raise ValueError("Expected a completed six-camera recording")
    frames, stats = sync.synchronize(clip)
    if (
        not frames
        or frames != list(sync.lines(clip / "frames.jsonl"))
        or stats != report["sync"]
    ):
        raise ValueError(
            "Recording no longer agrees with its saved synchronization index"
        )
    poses = {}
    for entry in sync.lines(clip / sync.STATES["ego"]):
        msg = entry["message"]
        poses[sync.stamp_ns(msg)] = proj.ego_pose(msg)
    return (
        frames,
        stats["image_size_wh"],
        poses,
        capture.get("parameters", {}).get("shutter_duration_us"),
    )


def image_url(clip, name, destination, portable):
    src = clip / name
    if src.is_symlink() or not src.resolve(strict=True).is_relative_to(clip):
        raise ValueError("Image outside the verified recording")
    if portable:
        out = destination / name
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, out)
        src = out
    return quote(os.path.relpath(src, destination.parent), safe="/")


def paired_objects(cameras):
    """Require matching map IDs through the same clip-local tag at one timestamp."""
    return sorted(
        set.intersection(*({row["tag"] for row in cameras[k]["hits"]} for k in VIEWS))
    )


def run_clip(clip, pref, dest, args):
    ident = maps.clip_identity(clip, pref)
    info, check, geom = read_map(clip, ident, pref)
    frames, dims, poses, exposure = verified_frames(clip)
    cams = {}
    for cam in VIEWS:
        cal = clip / "calibration" / (cam + ".json")
        if cal.is_symlink():
            raise ValueError("Unexpected calibration symlink")
        cams[cam] = proj.Camera(
            ci.read_json(cal), sync.CAMERAS[cam], dims[cam], args.axes
        )
    base = {
        k: ident[k]
        for k in (
            "clip_id",
            "scene_index",
            "scene_id",
            "recording_uuid",
            "artifact_uuid",
            "hf_revision",
            "bev_split",
        )
    }
    dest.mkdir()
    ci.atomic_json(
        dest / "map_links.json",
        dict(**base, **{k: v for k, v in info.items() if k != "overview"}, audit=check),
    )
    landmarks = Landmarks(info["objects"], geom.lines["wait_lines"])
    camera_info = {k: c.info() for k, c in cams.items()}
    for cam in camera_info:
        camera_info[cam]["calibration_sha256"] = store.digest(
            clip / "calibration" / (cam + ".json")
        )
    readout = float(exposure or 0) * 1000 / sync.TICK if args.timing == "auto" else 0.0
    if args.timing == "auto" and not 0 < readout <= 1:
        for cam, camera in cams.items():
            if camera.shutter in proj.SHUTTERS[1:5]:
                camera_info[cam]["notes"].append(
                    "No usable shutter interval. Using the shutter-close pose."
                )
    counts = {k: Counter() for k in VIEWS}
    tags = {k: set() for k in VIEWS}
    paired = Counter()
    pairs_by_tag = Counter()
    sequence = []
    indices = np.arange(len(frames))
    if 0 < args.frames < len(frames):
        indices = (
            np.linspace(0, len(frames) - 1, args.frames).round().astype(int)
            if args.frames > 1
            else [len(frames) // 2]
        )
    with (dest / "projections.jsonl").open("x", encoding="utf8") as out:
        for idx in indices:
            row = frames[idx]
            t = int(row["stamp_ns"])
            now = poses[t]
            prev = poses.get(t - sync.TICK)
            R = proj.rotation(now[1])
            view = dict(
                index=int(idx),
                stamp_ns=str(t),
                time_s=round((t - frames[0]["stamp_ns"]) / 1e9, 6),
                xyz=now[0].tolist(),
                yaw=float(np.arctan2(R[1, 0], R[0, 0])),
                cameras={},
            )
            for cam, model in cams.items():
                record = landmarks.view(model, now, prev, readout)
                record["src"] = image_url(clip, row["images"][cam], dest, args.portable)
                view["cameras"][cam] = record
                count = counts[cam]
                count[record["pose_mode"]] += 1
                kinds = {
                    info["objects"][item["tag"]]["kind"] for item in record["hits"]
                }
                for kind in ("light", "stop", "sign"):
                    count[kind + "_frames"] += int(kind in kinds)
                count["with_wait_guide"] += int(bool(record["guides"]))
                tags[cam].update(item["tag"] for item in record["hits"])
            common = paired_objects(view["cameras"])
            view["paired_tags"] = common
            pairs_by_tag.update(common)
            common_kinds = {info["objects"][k]["kind"] for k in common}
            for kind in ("light", "stop", "sign"):
                paired[kind + "_frames"] += int(kind in common_kinds)
            out.write(
                json.dumps(dict(**base, **view), allow_nan=False, separators=(",", ":"))
                + "\n"
            )
            sequence.append(view)
    for k in cams:
        counts[k]["distinct_projected_objects"] = len(tags[k])
    status = (
        "PROJECTED"
        if any(tags.values())
        else ("NO_IN_FRAME_CENTERS" if info["objects"] else "NO_MAP_OBJECTS")
    )
    if info.get("signal_unavailable"):
        status = "XODR_SIGNAL_UNAVAILABLE"
    result = dict(
        **base,
        status=status,
        aligned=len(frames),
        processed=len(sequence),
        map_counts=check["summary"],
        raw_group=check["source"],
        light_table=check["light_table"],
        missing_tables=check["missing_tables"],
        shared_lane_ids=check["shared_lane_ids"],
        shutter_duration_us=exposure,
        cameras=camera_info,
        counts=counts,
        paired=dict(**paired, frames_by_tag=pairs_by_tag),
    )
    return result, dict(**result, **info, frames=sequence)


def page(dest, scenes):
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    payload = json.dumps(scenes, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    dest.write_text(template.replace("@@DATA@@", payload), encoding="utf8")


def run(args):
    raw = args.raw.expanduser().resolve()
    out = args.output.expanduser().resolve()
    if not raw.is_dir() or out.is_relative_to(raw):
        raise ValueError("Use a recording root and a separate output directory")
    chosen = []
    for meta in ci.scan_complete_clips(raw):
        clip = raw / meta["clip_id"]
        ident = ci.read_json(clip / "scene_identity.json")
        i = int(ident["scene_index"])
        if args.start <= i <= args.end:
            chosen.append((i, clip, ident["scene_id"]))
    if not chosen:
        raise ValueError("No complete recordings in that scene index range")
    selections = maps.selection()
    out.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="signals-", dir=out))
    report = dict(
        format="jepa-signal-projection-6a",
        timing=args.timing,
        portable=args.portable,
        split_sha256=maps.SPLIT_SHA,
        clips=[],
        errors=[],
        scope="Map geometry only. In-frame centers do not establish visibility, facing, or lamp state.",
    )
    scenes = []
    for _, clip, scene_id in sorted(chosen):
        try:
            if scene_id not in selections:
                raise ValueError("Scene outside the frozen split")
            result, ui = run_clip(clip, selections[scene_id], folder / clip.name, args)
            scenes.append(ui)
            report["clips"].append(result)
            print(
                clip.name,
                result["status"],
                "aligned",
                result["aligned"],
                "review",
                result["processed"],
                "lights",
                result["map_counts"]["lights"],
                "STOP",
                result["map_counts"]["stop_signs"],
                flush=True,
            )
            print(
                "  same ID in both cameras · light frames",
                result["paired"]["light_frames"],
                "STOP frames",
                result["paired"]["stop_frames"],
            )
            for k, count in result["counts"].items():
                print(
                    " ",
                    k,
                    "light frames",
                    count["light_frames"],
                    "STOP frames",
                    count["stop_frames"],
                    "guide frames",
                    count["with_wait_guide"],
                    result["cameras"][k]["model"],
                )
                for note in result["cameras"][k]["notes"]:
                    print("  NOTE", note)
        except (
            ValueError,
            KeyError,
            TypeError,
            OSError,
            IndexError,
            RuntimeError,
            OverflowError,
        ) as e:
            report["errors"].append(dict(clip=clip.name, reason=str(e)))
            print(clip.name, "ERROR", str(e), file=sys.stderr)
    ci.atomic_json(folder / "summary.json", report)
    if scenes:
        page(folder / "index.html", scenes)
        print("Open:", (folder / "index.html").as_uri())
    print("Projection report:", folder / "summary.json")
    return int(bool(report["errors"]))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("start", type=int, nargs="?", default=1)
    cli.add_argument("end", type=int, nargs="?", default=2)
    cli.add_argument(
        "--frames",
        type=int,
        default=0,
        help="Sample N timestamps evenly per clip. Default 0 selects all.",
    )
    cli.add_argument(
        "--portable",
        action="store_true",
        help="Copy selected original JPEGs into the report.",
    )
    cli.add_argument("--axes", choices=("auto", "optical", "flu"), default="auto")
    cli.add_argument("--timing", choices=("auto", "close"), default="auto")
    args = cli.parse_args()
    if not 1 <= args.start <= args.end or args.frames < 0:
        cli.error("Expected positive scene indices and a nonnegative frame count")
    return run(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, KeyError, TypeError) as exc:
        sys.exit(f"Projection stopped: {exc}")
