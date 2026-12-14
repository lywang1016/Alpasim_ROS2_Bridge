# SPDX-License-Identifier: Apache-2.0
"""Offline, per-head traffic light candidates from a verified Step 6A report."""

from __future__ import annotations

import argparse
import base64
import json
import math
import re
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import unquote

import cv2
from alpasim_dataset_tools import capture_identity as ci
from alpasim_dataset_tools import jepa_map_store as store
from alpasim_dataset_tools import jepa_sync as sync

from auto_annotation import maps
from auto_annotation.classifier import Classifier
from auto_annotation.signals import VIEWS

UNKNOWN = "unknown"
KEYS = (
    "clip_id",
    "scene_id",
    "recording_uuid",
    "artifact_uuid",
    "scene_index",
    "bev_split",
    "hf_revision",
)


def select_report(path, latest=False):
    root = path.expanduser().resolve(strict=True)
    if root.is_file() and root.name in ("index.html", "summary.json"):
        root = root.parent
    if (root / "summary.json").is_file():
        return root
    choices = sorted(
        root.glob("signals-*/summary.json"),
        key=lambda f: (f.stat().st_mtime_ns, f.parent.name),
    )
    if not choices:
        raise ValueError(
            "No Step 6A report. Run bash auto_annotation/run signals RAW OUTPUT 1 2"
        )
    if len(choices) > 1 and not latest:
        raise ValueError(
            "Multiple reports. Use the exact signals-* folder or specify --latest."
        )
    return choices[-1].parent


def identity(data):
    return {k: data[k] for k in KEYS}


def decode(label):
    """Keep simultaneous red and arrow lamps separate. No movement permission."""
    if label == UNKNOWN:
        return []
    return [
        (
            dict(color=tok.upper(), shape="CIRCLE")
            if tok in ("red", "yellow", "green")
            else dict(color="GREEN", shape=tok.upper() + "_ARROW")
        )
        for tok in label.split(",")
    ]


def box_pixels(box, w, h, pad=0):
    x, y, r, b = box
    if not (0 <= x <= r <= w and 0 <= y <= b <= h):
        raise ValueError("Projected extent outside the recorded image")
    dx, dy = pad * (r - x), pad * (b - y)
    return [
        max(0, math.floor(x - dx)),
        max(0, math.floor(y - dy)),
        min(w, math.ceil(r + dx)),
        min(h, math.ceil(b + dy)),
    ]


def thumbnail(rgb):
    # Review only. Both inference calls use the original pixels, never this JPEG.
    h, w = rgb.shape[:2]
    if max(h, w) > 160:
        scale = 160 / max(h, w)
        rgb = cv2.resize(
            rgb,
            (max(1, round(w * scale)), max(1, round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    ok, encoded = cv2.imencode(
        ".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 94]
    )
    if not ok:
        raise ValueError("Could not encode review crop")
    return base64.b64encode(encoded).decode("ascii")


def classify(rgb, hit, model, options):
    result = dict(
        label=UNKNOWN, box=hit["box"], uv=hit["uv"], distance_m=hit["distance_m"]
    )
    if hit["box"] is None:
        return dict(result, reason="no_full_box"), None
    h, w = rgb.shape[:2]
    box = hit["box"]
    x, y, r, b = box_pixels(box, w, h)
    left, top, right, bottom = box_pixels(box, w, h, options.padding)
    result.update(
        crop=[left, top, right, bottom],
        short_side_px=round(min(box[2] - box[0], box[3] - box[1]), 3),
    )
    if x == r or y == b:
        return dict(result, reason="degenerate_box"), None
    context = rgb[top:bottom, left:right]
    image = thumbnail(context)
    if result["short_side_px"] < options.min_pixels:
        return dict(result, reason="too_small"), image
    tight = model(rgb[y:b, x:r])
    padded = model(context) if [left, top, right, bottom] != [x, y, r, b] else tight
    result.update(
        tight=tight, padded=padded, score=min(tight["score"], padded["score"])
    )
    if tight["label"] != padded["label"]:
        result["reason"] = "crop_conflict"
    elif tight["label"] == UNKNOWN:
        result["reason"] = "model_unknown"
    elif result["score"] < options.threshold:
        result["reason"] = "low_score"
    else:
        result.update(label=tight["label"], reason="accepted")
    return result, image


def fuse(views):
    accepted = {k: r for k, r in views.items() if r["label"] != UNKNOWN}
    if not accepted:
        return dict(label=UNKNOWN, reason="no_reliable_view")
    if len({v["label"] for v in accepted.values()}) > 1:
        return dict(label=UNKNOWN, reason="camera_conflict")
    # No assumption of independent cameras. Select one score without boosting it.
    best = max(
        accepted, key=lambda k: (accepted[k]["short_side_px"], accepted[k]["score"])
    )
    return dict(
        label=accepted[best]["label"],
        score=accepted[best]["score"],
        source=best,
        reason="agreement" if len(accepted) > 1 else "single_view",
    )


class History:
    """Strictly causal confirmation. Never carry a phase through unknowns or gaps."""

    def __init__(self, minimum, decoder=decode):
        self.decoder = decoder
        self.minimum = minimum
        self.last = {}

    def step(self, tag, stamp, candidate):
        label = candidate["label"]
        prev, old, n = self.last.get(tag, (None, None, 0))
        if label == UNKNOWN:
            self.last.pop(tag, None)
            return dict(
                label=UNKNOWN, streak=0, reason=candidate["reason"], elements=[]
            )
        count = 1 + n if prev == stamp - sync.TICK and old == label else 1
        self.last[tag] = (stamp, label, count)
        keep = count >= self.minimum
        return dict(
            label=label if keep else UNKNOWN,
            streak=count,
            reason="confirmed" if keep else "pending",
            elements=self.decoder(label) if keep else [],
        )


class Images:
    def __init__(self, report, meta, portable, output):
        self.report = report
        self.meta = meta
        self.portable = portable
        self.root = None
        self.output = output

    def read(self, frame, cam):
        rel = Path(unquote(frame["cameras"][cam]["src"]))
        if (
            rel.is_absolute()
            or rel.parts[-4:-1] != (self.meta["clip_id"], "cameras", cam)
            or not re.fullmatch(r"\d{6}\.jpg", rel.name)
        ):
            raise ValueError(f"Invalid Step 6A image path for {cam}")
        path = self.report / rel
        root = path.parents[2].resolve(strict=True)
        resolved = path.resolve(strict=True)
        if (
            resolved != root / "cameras" / cam / path.name
            or root.name != self.meta["clip_id"]
        ):
            raise ValueError("Camera path or clip is inconsistent")
        if self.root is None:
            self.root = root
            if self.output.is_relative_to(root):
                raise ValueError("Keep annotation output separate from raw clips")
            if self.portable:
                if root != self.report / self.meta["clip_id"]:
                    raise ValueError("Portable source outside report")
            else:
                ident = ci.read_json(root / "scene_identity.json")
                if any(ident.get(k) != self.meta[k] for k in KEYS if k != "bev_split"):
                    raise ValueError("Original recording identity has changed")
                self.frames = list(sync.lines(root / "frames.jsonl"))
        if root != self.root:
            raise ValueError("Different recording directories in one clip")
        if not self.portable:
            item = self.frames[frame["index"]]
            if (
                str(item["stamp_ns"]) != frame["stamp_ns"]
                or item["images"][cam] != resolved.relative_to(root).as_posix()
            ):
                raise ValueError(
                    "Camera path or timestamp is inconsistent with the original recording"
                )
        image = cv2.imread(
            str(resolved), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
        )
        if (
            image is None
            or list(image.shape[:2][::-1]) != self.meta["cameras"][cam]["image_wh"]
        ):
            raise ValueError(f"Missing or inconsistent camera image {resolved}")
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def evaluate(report, meta, portable, model, args):
    cid = meta["clip_id"]
    if not re.fullmatch(r"test_clip_\d+", cid):
        raise ValueError("Bad clip ID")
    directory = report / cid
    links_path = directory / "map_links.json"
    projections_path = directory / "projections.jsonl"
    links = ci.read_json(links_path)
    key = identity(meta)
    if identity(links) != key:
        raise ValueError(f"Mismatched map identity for {cid}")
    objects = links["objects"]
    lights = {k: v for k, v in objects.items() if v["kind"] == "light"}
    if len(lights) != meta["map_counts"]["lights"] or len(
        {x["map_id"] for x in lights.values()}
    ) != len(lights):
        raise ValueError("Number of distinct mapped lights changed")
    images = Images(report, meta, portable, args.output)
    history = History(args.confirm)
    by_tag = defaultdict(list)
    stats, states, view_stats = Counter(), Counter(), Counter()
    previous = None
    frames = 0
    dst = args.output / cid
    dst.mkdir()
    with (dst / "lights.jsonl").open("x", encoding="utf8") as stream:
        for row in sync.lines(projections_path):
            stamp = int(row["stamp_ns"])
            if (
                identity(row) != key
                or row["index"] < 0
                or (
                    previous
                    and (
                        row["index"] <= previous[0]
                        or stamp - previous[1]
                        != (row["index"] - previous[0]) * sync.TICK
                    )
                )
            ):
                raise ValueError(
                    "Inconsistent projection identity, ordering or 10 Hz time grid"
                )
            previous = (row["index"], stamp)
            seen, pictures = defaultdict(dict), defaultdict(dict)
            for cam in VIEWS:
                rgb = None
                for hit in row["cameras"][cam]["hits"]:
                    tag = hit["tag"]
                    if objects[tag]["kind"] != "light":
                        continue
                    if cam in seen[tag]:
                        raise ValueError(f"Duplicate {cam}/{tag} at {stamp}")
                    if hit["box"] is not None and rgb is None:
                        rgb = images.read(row, cam)
                    result, pic = classify(rgb, hit, model, args)
                    seen[tag][cam] = result
                    view_stats[result["reason"]] += 1
                    pictures[tag][cam] = dict(
                        crop=pic,
                        reason=result["reason"],
                        label=result["label"],
                        short_px=result.get("short_side_px"),
                        predictions=[
                            (result[k]["label"], result[k]["score"])
                            for k in ("tight", "padded")
                            if k in result
                        ],
                    )
            observations = []
            for tag, views in sorted(seen.items()):
                candidate = fuse(views)
                confirmed = history.step(tag, stamp, candidate)
                obj = lights[tag]
                observations.append(
                    dict(
                        tag=tag,
                        map_id=obj["map_id"],
                        lanes=obj["lanes"],
                        views=views,
                        candidate=candidate,
                        confirmed=confirmed,
                        visibility="unverified",
                    )
                )
                by_tag[tag].append(
                    dict(
                        index=row["index"],
                        stamp_ns=str(stamp),
                        time_s=row["time_s"],
                        views=pictures[tag],
                        candidate=candidate,
                        confirmed=confirmed,
                    )
                )
                stats[confirmed["reason"]] += 1
                states[confirmed["label"]] += 1
            output = dict(
                **key,
                index=row["index"],
                stamp_ns=str(stamp),
                observations=observations,
            )
            stream.write(
                json.dumps(output, allow_nan=False, separators=(",", ":")) + "\n"
            )
            frames += 1
    if frames != meta["processed"]:
        raise ValueError("Incomplete Step 6A projection series")
    summary = dict(
        **key,
        frames=frames,
        mapped_lights=len(lights),
        projected_lights=len(by_tag),
        head_frames=sum(stats.values()),
        confirmed=stats["confirmed"],
        labels=states,
        reasons=stats,
        view_reasons=view_stats,
        status=(
            "REVIEW"
            if by_tag
            else "NO_LIGHT_IN_FRAME" if lights else "NO_MAPPED_LIGHTS"
        ),
        map_links_sha256=store.digest(links_path),
        projections_sha256=store.digest(projections_path),
    )
    page = dict(**summary, lights=lights, by_tag=by_tag)
    return summary, page


def run(args, model, sign_review=None):
    report = select_report(args.report, args.latest)
    src = ci.read_json(report / "summary.json")
    if (
        src["format"] != "jepa-signal-projection-6a"
        or src["split_sha256"] != maps.SPLIT_SHA
    ):
        raise ValueError("Requires the Step 6A report for the frozen scene split")
    errors = src.get("errors", [])
    if errors and (not args.clip or any(e["clip"] == args.clip for e in errors)):
        raise ValueError(
            "Step 6A has failed clips. Fix them or select a successful --clip."
        )
    chosen = [c for c in src["clips"] if not args.clip or c["clip_id"] == args.clip]
    if not chosen:
        raise ValueError("No matching Step 6A clip")
    split = maps.selection()
    for m in chosen:
        rec = split[m["scene_id"]]
        if (rec["split"], rec["preferred_artifact_uuid"], rec["hf_revision"]) != (
            m["bev_split"],
            m["artifact_uuid"],
            m["hf_revision"],
        ):
            raise ValueError("The recorded scene does not match the frozen split")
    root = args.output.expanduser().resolve()
    if root.is_relative_to(report):
        raise ValueError("Keep Step 6B output outside the input report")
    print("Step 6A input:", report, flush=True)
    root.mkdir(parents=True, exist_ok=True)
    summary = dict(
        format="traffic-light-review-6b-v1",
        source_folder=report.name,
        source_sha256=store.digest(report / "summary.json"),
        split_sha256=maps.SPLIT_SHA,
        model=model.metadata,
        threshold=args.threshold,
        min_pixels=args.min_pixels,
        padding=args.padding,
        confirm=args.confirm,
        clips=[],
        scope="Unverified per-head candidates. No lane permission or ground truth.",
    )
    pages = []
    with tempfile.TemporaryDirectory(prefix=".building-", dir=root) as temp:
        work = Path(temp)
        args.output = work / "report"
        args.output.mkdir()
        for m in chosen:
            result, ui = evaluate(report, m, src["portable"], model, args)
            summary["clips"].append(result)
            pages.append(ui)
            print(
                m["clip_id"],
                result["status"],
                "frames",
                result["frames"],
                "confirmed head-frames",
                f"{result['confirmed']}/{result['head_frames']}",
                dict(result["labels"]),
                flush=True,
            )
        light_focus = (
            args.focus
            if not sign_review or (args.focus or "").startswith("L")
            else None
        )
        if light_focus and not any(light_focus in page["by_tag"] for page in pages):
            print(
                f"No projected center for {args.focus} in this report. Showing available lights."
            )
        if sign_review:
            sign_review(args, report, chosen, src["portable"], summary)
        ci.atomic_json(args.output / "summary.json", summary)
        payload = json.dumps(
            dict(
                clips=pages,
                focus=light_focus,
                with_signs=bool(sign_review),
                confirm=args.confirm,
                threshold=args.threshold,
            ),
            allow_nan=False,
            separators=(",", ":"),
        ).replace("<", "\\u003c")
        template = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
        (args.output / "index.html").write_text(
            template.replace("@@DATA@@", payload), encoding="utf8"
        )
        prefix = "controls-" if sign_review else "lights-"
        dest = root / (prefix + work.name.removeprefix(".building-"))
        if dest.exists():
            raise FileExistsError(dest)
        args.output.rename(dest)
    print("Open:", (dest / "index.html").as_uri())
    if sign_review:
        print("Traffic signs:", (dest / "signs.html").as_uri())
    print("Report:", dest / "summary.json")
    return dest


def parse(argv=None, *, controls=False):
    cli = argparse.ArgumentParser(
        description=(
            "Review traffic lights and US signs from Step 6A." if controls else __doc__
        )
    )
    if controls:
        cli.add_argument(
            "--sign-threshold",
            type=float,
            default=0.5,
            help="Minimum score to accept a geometrically matched sign [0.20, 1]",
        )
    cli.add_argument(
        "report",
        type=Path,
        help="Step 6A signals-* folder, its index.html, or parent folder",
    )
    cli.add_argument("output", type=Path)
    cli.add_argument(
        "--latest",
        action="store_true",
        help="Pick newest Step 6A summary in a parent folder",
    )
    cli.add_argument("--clip", help="Process a single clip directory name")
    cli.add_argument("--focus", help="Start the viewer on one tag, for example L31")
    cli.add_argument(
        "--min-pixels",
        type=int,
        default=8,
        help="Minimum projected short side in input pixels",
    )
    cli.add_argument(
        "--threshold", type=float, default=0.8, help="Minimum score for both crops"
    )
    cli.add_argument(
        "--padding",
        type=float,
        default=0.12,
        help="Extra fraction per side for the second crop",
    )
    cli.add_argument(
        "--confirm", type=int, default=2, help="Required consecutive 100 ms frames"
    )
    cli.add_argument("--threads", type=int, default=2)
    args = cli.parse_args(argv)
    if not (
        0 <= args.threshold <= 1
        and (not controls or 0.2 <= args.sign_threshold <= 1)
        and 0 <= args.padding <= 0.5
        and args.min_pixels >= 1
        and args.confirm >= 1
        and 1 <= args.threads <= 32
    ):
        cli.error(
            "Use a sign score in [0.20,1], light score in [0,1], padding in [0,0.5], "
            "positive pixel/confirmation counts and 1–32 threads"
        )
    return args


if __name__ == "__main__":
    try:
        options = parse()
        cv2.setNumThreads(1)
        run(options, Classifier(threads=options.threads))
    except (
        ValueError,
        TypeError,
        OSError,
        RuntimeError,
        KeyError,
        IndexError,
        cv2.error,
    ) as exc:
        sys.exit(f"Light review stopped: {exc}")
