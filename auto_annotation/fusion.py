# SPDX-License-Identifier: Apache-2.0
"""Step 6C. Pair a 6B report with its exact projection inputs, then render evidence."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import tempfile
import uuid
from collections import Counter
from pathlib import Path
from urllib.parse import quote

import numpy as np
from alpasim_dataset_tools import capture_identity as ci
from alpasim_dataset_tools import jepa_map_store as store
from alpasim_dataset_tools import jepa_sync as sync

from auto_annotation import control_bev as bev
from auto_annotation import lights, maps, preview, signs
from auto_annotation.signals import VIEWS

SCHEMA = "traffic-control-bev-6c-v1"
FORMAT_B = "traffic-controls-review-6b-v2"
KEY = lights.identity


def dump(data):
    return json.dumps(data, allow_nan=False, ensure_ascii=False, separators=(",", ":"))


def directory(path):
    path = path.expanduser().resolve(strict=True)
    if path.is_file() and path.name in ("summary.json", "index.html", "signs.html"):
        path = path.parent
    if not path.is_dir():
        raise ValueError("Expected a report directory")
    return path


def pair(args):
    """Resolve 6B first. Never independently choose the newest 6A."""
    parent = directory(args.controls)
    if (parent / "summary.json").is_file():
        files = [parent / "summary.json"]
    else:
        files = sorted(
            parent.glob("controls-*/summary.json"),
            key=lambda p: (p.stat().st_mtime_ns, p.parent.name),
            reverse=True,
        )
    matches = []
    for path in files:
        info = ci.read_json(path)
        if info.get("format") != FORMAT_B:
            raise ValueError(
                "Expected a joint Step 6B controls report with lights and signs"
            )
        clips = [c for c in info["clips"] if not args.clip or c["clip_id"] == args.clip]
        if clips:
            matches.append((path.parent, info, clips))
            if args.latest:
                break
    if not matches:
        raise ValueError(
            "No matching controls-* report. Run auto_annotation/run controls for this clip first."
        )
    if len(matches) != 1:
        raise ValueError("Multiple controls reports. Specify one or use --latest.")
    b, summary, selected = matches[0]
    a = directory(args.projections)
    if not (a / "summary.json").exists():
        name = summary["source_folder"]
        candidates = (
            [a / name / "summary.json"]
            if Path(name).name == name and name not in (".", "..")
            else []
        )
        candidates += list(a.glob("signals-*/summary.json"))
        exact = next(
            (
                f.parent
                for f in candidates
                if f.is_file() and store.digest(f) == summary["source_sha256"]
            ),
            None,
        )
        if exact is None:
            raise ValueError(
                "Cannot find the original 6A report. Supply the exact signals-* folder used for controls."
            )
        a = exact.resolve()
    if store.digest(a / "summary.json") != summary["source_sha256"]:
        raise ValueError("6A summary hash does not match 6B. Check the report pair.")
    source = ci.read_json(a / "summary.json")
    if source["format"] != "jepa-signal-projection-6a" or any(
        doc["split_sha256"] != maps.SPLIT_SHA for doc in (source, summary)
    ):
        raise ValueError("Unexpected 6A format or split checksum")
    if (
        summary["confirm"] != summary["sign_settings"]["confirm"]
        or type(summary["confirm"]) is not int
        or summary["confirm"] < 1
    ):
        raise ValueError("Inconsistent 6B confirmation settings")
    if len({m["clip_id"] for m in selected}) != len(selected):
        raise ValueError("Duplicate clip in 6B")
    return a, b, source, summary, selected


class Context:
    """Optional display context. Never used to infer an association or a phase."""

    def __init__(self, raw, key, pref, dest):
        self.clip = raw / key["clip_id"]
        self.dest = dest
        if KEY(maps.clip_identity(self.clip, pref)) != key:
            raise ValueError("Raw clip identity differs from the annotation")
        vector = self.clip / "map/vector_map.json"
        if vector.is_symlink():
            raise ValueError("Unexpected vector map symlink")
        data = ci.read_json(vector)
        if data["scene_id"] != key["scene_id"]:
            raise ValueError("Wrong vector map")
        geom = preview.StaticMap(data)
        self.overview = dict(
            rails=[
                rail[:, :2].round(3).tolist()
                for _, left, right, _ in geom.lanes.values()
                for rail in (left, right)
            ],
            edges=[
                edge[:, :2].round(3).tolist() for _, edge in geom.lines["road_edges"]
            ],
        )
        self.frames = list(sync.lines(self.clip / "frames.jsonl"))
        self.states = sync.states(self.clip)

    def frame(self, row, ref):
        f = self.frames[row["index"]]
        stamp = int(row["stamp_ns"])
        if stamp != f["stamp_ns"] or any(
            self.states[name][stamp][0] != f[name + "_line"]
            for name in ("ego", "actors")
        ):
            raise ValueError("Raw actor or ego frame differs from the projection")
        pose = self.states["ego"][stamp][1]
        if (
            not np.allclose(pose[:3], ref[:3], atol=1e-5, rtol=0)
            or abs(math.remainder(pose[3] - ref[3], 2 * math.pi)) > 1e-4
        ):
            raise ValueError("Raw ego pose differs from 6A")
        _, actors = preview.actors_at(self.states["actors"][stamp][1], ref)
        images = {}
        for cam in VIEWS:
            file = f["images"][cam]
            if not re.fullmatch("cameras/" + cam + r"/\d{6}\.jpg", file):
                raise ValueError("Unexpected camera frame path")
            path = self.clip / file
            if path.is_file() and path.resolve() == path:
                images[cam] = quote(os.path.relpath(path, self.dest), safe="/")
        return dict(actors=actors, images=images)


def evidence(g, projection, light, sign, history):
    """Validate exact projected membership and re-check causal 6B confirmation."""
    hits = {}
    for cam in VIEWS:
        for hit in projection["cameras"][cam]["hits"]:
            tag = hit["tag"]
            if tag not in g["objects"] or cam in hits.setdefault(tag, {}):
                raise ValueError("Unknown or duplicate projected control")
            hits[tag][cam] = hit
    obs = {}
    for is_light, frame in ((True, light), (False, sign)):
        for row in frame["observations"]:
            tag = row["tag"]
            obj = g["objects"][tag]
            if (
                tag in obs
                or tag not in hits
                or (obj["kind"] == "light") != is_light
                or obj["map_id"] != row["map_id"]
                or obj["lanes"] != row["lanes"]
                or set(hits[tag]) != set(row["views"])
            ):
                raise ValueError(f"Control ID or lane membership mismatch for {tag}")
            cams = {}
            for name, v in row["views"].items():
                h = hits[tag][name]
                if h["box"] != v["box"] or h["uv"] != v["uv"]:
                    raise ValueError(f"Camera projection mismatch for {tag}")
                cams[name] = {
                    k: v[k] for k in ("label", "score", "reason", "box", "uv") if k in v
                }
            candidate = lights.fuse(row["views"])
            confirmed = history.step(tag, int(frame["stamp_ns"]), candidate)
            if not is_light:
                confirmed.pop("elements")
            if candidate != row["candidate"] or confirmed != row["confirmed"]:
                raise ValueError(f"Noncausal or inconsistent 6B confirmation for {tag}")
            item = dict(**confirmed, candidate=candidate, views=cams)
            if not is_light:
                check = signs.compare(obj["category"], item["label"])
                if row["map_category"] != obj["category"] or check != row["map_check"]:
                    raise ValueError(f"Inconsistent sign category for {tag}")
                item["map_check"] = check
            obs[tag] = item
    if set(obs) != set(hits):
        raise ValueError("Missing light or sign observation for a projection")
    return obs


def aligned(a, light, sign, key, prev):
    idx, stamp = a["index"], a["stamp_ns"]
    if (
        type(idx) is not int
        or idx < 0
        or not isinstance(stamp, str)
        or not stamp.isdigit()
        or any(
            KEY(x) != key or x["index"] != idx or x["stamp_ns"] != stamp
            for x in (a, light, sign)
        )
        or (
            prev
            and (idx <= prev[0] or int(stamp) - prev[1] != (idx - prev[0]) * sync.TICK)
        )
    ):
        raise ValueError("6A/6B frame identity, timestamp or 10 Hz order mismatch")
    ref = [*a["xyz"], a["yaw"]]
    if len(ref) != 4 or not np.isfinite(ref).all() or not math.isfinite(a["time_s"]):
        raise ValueError("Invalid ego reference")
    return idx, int(stamp), ref


def process(a, b, info, meta, confirm, prefs, out, raw, final):
    key = KEY(meta)
    cid = key["clip_id"]
    if not re.fullmatch(r"test_clip_\d+", cid):
        raise ValueError("Invalid clip name")
    parent = [m for m in info["clips"] if m["clip_id"] == cid]
    pref = prefs[key["scene_id"]]
    if (
        len(parent) != 1
        or KEY(parent[0]) != key
        or (key["bev_split"], key["artifact_uuid"], key["hf_revision"])
        != (pref["split"], pref["preferred_artifact_uuid"], pref["hf_revision"])
    ):
        raise ValueError("Inconsistent recording or frozen split")
    meta_a = parent[0]
    paths = [
        a / cid / "map_links.json",
        a / cid / "projections.jsonl",
        b / cid / "lights.jsonl",
        b / cid / "signs.jsonl",
        b / cid / "sign_inventory.json",
    ]
    hashes = {p.name: store.digest(p) for p in paths}
    if (
        hashes["map_links.json"] != meta["map_links_sha256"]
        or hashes["projections.jsonl"] != meta["projections_sha256"]
    ):
        raise ValueError("Map links or camera projections changed after Step 6B")
    links = ci.read_json(paths[0])
    inventory = ci.read_json(paths[4])
    if (
        KEY(links) != key
        or KEY(inventory) != key
        or inventory["signs"] != signs.inventory_for(links["objects"], meta_a)
    ):
        raise ValueError("Map and sign inventory mismatch")
    g = bev.graph(links)
    coverage = bev.coverage(g)
    if (
        coverage["light"]["objects"] != meta["mapped_lights"]
        or len(inventory["signs"]) != meta["signs"]["mapped"]
    ):
        raise ValueError("Control inventory size mismatch")
    ctx = Context(raw, key, pref, final) if raw else None
    painter = bev.WaitGrid(g)
    history = lights.History(confirm)
    dst = out / cid
    dst.mkdir()
    ci.atomic_json(dst / "control_graph.json", dict(**key, **g, coverage=coverage))
    counts = {kind: Counter() for kind in ("lanes", "waiting")}
    ui = []
    prev = None
    packed = []
    unlinked = 0
    series = [sync.lines(p) for p in paths[1:4]]
    with (dst / "control_frames.jsonl").open("x", encoding="utf-8") as stream:
        for row, ll, ss in zip(*series, strict=True):
            idx, stamp, ref = aligned(row, ll, ss, key, prev)
            prev = idx, stamp
            obs = evidence(g, row, ll, ss, history)
            groups = bev.states(g, obs)
            for name, group in groups.items():
                counts[name].update(
                    value["signal"]
                    for value in group.values()
                    if value["signal"] != "none"
                )
            unassigned = sum(
                not d["tag"] for rows in ss["detections"].values() for d in rows
            )
            unlinked += unassigned
            one = dict(
                index=idx,
                stamp_ns=str(stamp),
                time_s=row["time_s"],
                ego_xyzyaw=ref,
                observations=obs,
                unmatched_detections=unassigned,
                **groups,
            )
            stream.write(dump(dict(**key, **one)) + "\n")
            packed.append(painter.render(ref, groups["waiting"]))
            # Tiny sparse preview of the actual exported masks, after overlap resolution.
            one["cells"] = cell_preview(packed[-1])
            if ctx:
                one.update(ctx.frame(row, ref))
            ui.append(one)
    if (
        not ui
        or any(
            n != len(ui)
            for n in (meta_a["processed"], meta["frames"], meta["signs"]["frames"])
        )
        or unlinked != meta["signs"]["unmatched"]
    ):
        raise ValueError(f"Incomplete 6A/6B streams for {cid}")
    if any(store.digest(p) != hashes[p.name] for p in paths):
        raise ValueError("Reports changed during fusion")
    np.savez_compressed(
        dst / "wait_bev.npz",
        packed=np.stack(packed),
        **(dict(signal_unavailable=True) if g.get("signal_unavailable") else {}),
        channels=np.array(bev.CHANNELS),
        index=np.array([r["index"] for r in ui], np.int64),
        stamp_ns=np.array([int(r["stamp_ns"]) for r in ui], np.int64),
        ego_xyzyaw=np.array([r["ego_xyzyaw"] for r in ui], np.float64),
        resolution_m=bev.M,
        bitorder="little",
        **key,
    )
    res = dict(
        **key,
        frames=len(ui),
        coverage=coverage,
        source_files_sha256=hashes,
        signal_counts=counts,
        wait_lines=len(g["waiting"]),
        unmatched_sign_detections=unlinked,
        ambiguous_waits=sum(w["ambiguous"] for w in g["waiting"].values()),
    )
    page = dict(
        **key,
        graph=g,
        frames=ui,
        coverage=coverage,
        context=ctx.overview if ctx else None,
    )
    return res, page


def cell_preview(packed):
    masks = np.unpackbits(packed, axis=-1, bitorder="little")
    groups = dict(zip(bev.CHANNELS, masks, strict=True))
    choice = np.zeros((bev.N, bev.N), np.uint8)
    palette = (
        "marked_wait",
        "implicit_wait",
        "unspecified_wait",
        "unknown",
        "partial",
        "compound",
        "map_stop",
        "map_yield",
        "green",
        "yellow",
        "red",
        "ambiguous_wait",
        "sign_conflict",
        "conflict",
        "overlap",
    )
    for i, channel in enumerate(palette, 1):
        choice[groups[channel] > 0] = i
    return {
        name: np.flatnonzero(choice == i).tolist()
        for i, name in enumerate(palette, 1)
        if (choice == i).any()
    }


def page(path, scenes, focus, demo=False, at=None):
    payload = dump(dict(clips=scenes, focus=focus, demo=demo, at=at)).replace(
        "<", "\\u003c"
    )
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    path.write_text(template.replace("@@DATA@@", payload), encoding="utf8")


def run(args):
    a, b, source, summary, selected = pair(args)
    out = args.output.expanduser().resolve()
    raw = directory(args.raw) if args.raw else None
    if any(out.is_relative_to(p) for p in (a, b, raw) if p):
        raise ValueError(
            "Keep the Step 6C output outside input reports and raw recordings"
        )
    print("Step 6A:", a, "\nStep 6B:", b, flush=True)
    out.mkdir(parents=True, exist_ok=True)
    prefs = maps.selection()
    final = out / ("fusion-" + uuid.uuid4().hex[:12])
    result = dict(
        format=SCHEMA,
        source_6a=a.name,
        source_6b=b.name,
        sha256_6a=summary["source_sha256"],
        sha256_6b=store.digest(b / "summary.json"),
        split_sha256=maps.SPLIT_SHA,
        grid=dict(
            size=bev.N,
            resolution_m=bev.M,
            channels=bev.CHANNELS,
            bitorder="little",
            frame="current base_link, x forward (up), y left, plan view",
        ),
        scope="Evidence for review. No movement permission, ground truth or future labels.",
        confirm=summary["confirm"],
        raw_context=bool(raw),
        clips=[],
    )
    scenes = []
    with tempfile.TemporaryDirectory(prefix=".building-", dir=out) as temp:
        work = Path(temp) / "report"
        work.mkdir()
        for meta in selected:
            res, ui = process(
                a, b, source, meta, summary["confirm"], prefs, work, raw, final
            )
            scenes.append(ui)
            result["clips"].append(res)
            q = res["coverage"]["light"]
            print(
                res["clip_id"],
                res["frames"],
                "frames · light-linked lanes with a wait line",
                f"{q['with_wait']}/{q['lanes']} · no wait link {q['without_wait']}",
                flush=True,
            )
            if args.focus and args.focus not in ui["graph"]["objects"]:
                print(
                    f"No {args.focus} in this clip. The viewer will choose an available control."
                )
        if any(
            store.digest(folder / "summary.json") != result["sha256_" + name]
            for folder, name in ((a, "6a"), (b, "6b"))
        ):
            raise ValueError("An input summary changed during fusion")
        ci.atomic_json(work / "summary.json", result)
        page(work / "index.html", scenes, args.focus, at=args.at)
        work.rename(final)
    print("Open:", (final / "index.html").as_uri())
    print("Report:", final / "summary.json")
    return final


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("projections", type=Path, help="Step 6A report or its parent")
    p.add_argument("controls", type=Path, help="Step 6B joint report or its parent")
    p.add_argument("output", type=Path)
    p.add_argument(
        "--raw",
        type=Path,
        help="Include registered road, actor and local camera context",
    )
    p.add_argument("--clip")
    p.add_argument(
        "--latest",
        action="store_true",
        help="Latest matching 6B, then match 6A by checksum",
    )
    p.add_argument("--focus", help="Initial object tag in the viewer, e.g. L31")
    p.add_argument(
        "--at",
        type=float,
        help="Open the viewer near this clip-relative time in seconds",
    )
    args = p.parse_args(argv)
    if args.at is not None and (not math.isfinite(args.at) or args.at < 0):
        p.error("--at must be a nonnegative number of seconds")
    return args


if __name__ == "__main__":
    try:
        run(parse())
    except (
        ValueError,
        RuntimeError,
        TypeError,
        OSError,
        KeyError,
        IndexError,
        OverflowError,
    ) as exc:
        sys.exit(f"Step 6C stopped: {exc}")
