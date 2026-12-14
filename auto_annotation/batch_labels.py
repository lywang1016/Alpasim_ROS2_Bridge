# SPDX-License-Identifier: Apache-2.0
"""Model-independent clip products and checks shared by pilot and production."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import time
import uuid
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from alpasim_dataset_tools import capture_identity as ci
from alpasim_dataset_tools import jepa_map_store as store
from alpasim_dataset_tools import jepa_sync as sync

from auto_annotation import (
    batch_compat,
    bev,
    classifier,
    controls,
    fusion,
    grid,
    lights,
    maps,
    preview,
    sign_detector,
    signals,
    xodr,
)
from auto_annotation.static_map import CHANNELS, M, N, StaticMap

FORMAT = "nurec-scene-annotations-6d-v1"
MASKS = (
    *CHANNELS[:6],
    CHANNELS[8],
    "wait_lines",
    "implicit_wait",
    "barrier",
    "tall_curb",
)
VIEWS = (
    "signals/index.html",
    "controls/index.html",
    "controls/signs.html",
    "fusion/index.html",
)


def hashes(items):
    return hashlib.sha256(
        json.dumps(items, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def load_models(threads):
    cv2.setNumThreads(1)
    return classifier.Classifier(threads=threads), sign_detector.Detector(
        threads=threads
    )


def recipe(models):
    # Keep tool provenance with every clip. Paths, thread count and command mode are not label inputs.
    here = Path(__file__).parent
    deps = (
        "batch_labels",
        "classifier",
        "controls",
        "control_bev",
        "fusion",
        "grid",
        "lights",
        "map_fields",
        "maps",
        "preview",
        "projection",
        "sign_detector",
        "signals",
        "signs",
        "static_map",
        "xodr",
    )
    sources = [here / (name + ".py") for name in deps] + [
        Path(sync.__file__),
        Path(store.__file__),
    ]
    info = dict(
        format=FORMAT,
        split_sha256=maps.SPLIT_SHA,
        modules={p.name: store.digest(p) for p in sources},
        models=[m.metadata for m in models],
        numpy=np.__version__,
        opencv=cv2.__version__,
    )
    return dict(info, sha256=hashes(info))


def inventory(folder, *, raw=False, decode=False):
    """Hash actual bytes, including all cameras. No absolute paths in the digest."""
    total, index = 0, {}
    dims = (
        ci.read_json(folder / "validation.json")["sync"]["image_size_wh"]
        if decode
        else {}
    )
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError(f"Expected a local directory at {folder}")
    for p in sorted(folder.rglob("*")):
        if p.is_symlink():
            raise ValueError(f"Unexpected symlink in {folder.name}: {p.name}")
        rel = p.relative_to(folder).as_posix()
        if p.is_dir() or (not raw and rel == "complete.json"):
            continue
        if not p.is_file():
            raise ValueError(f"Expected regular file at {rel}")
        total += p.stat().st_size
        if decode and rel.startswith("cameras/") and p.suffix == ".jpg":
            b = p.read_bytes()
            im = cv2.imdecode(
                np.frombuffer(b, np.uint8),
                cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION,
            )
            if (
                not b.endswith(b"\xff\xd9")
                or im is None
                or list(im.shape[::-1]) != dims[p.parent.name]
            ):
                raise ValueError(f"Damaged or unexpected camera image {rel}")
            index[rel] = hashlib.sha256(b).hexdigest()
        else:
            index[rel] = store.digest(p)
    return dict(sha256=hashes(index), bytes=total, files=len(index))


def inspect(clip, pref, decode=False):
    ident = maps.clip_identity(clip, pref)
    manifest = maps.validate_existing(store.location(clip, "raw"), ident, pref)
    aligned, stats, vmap, mesh, states = bev.inspect_clip(clip, ident)
    validation = ci.read_json(clip / "validation.json")
    if (
        not validation["checks"]["recording_finished_normally"]
        or any(
            not validation["checks"][k] for k in validation.get("required_checks", [])
        )
        or ci.read_json(clip / "capture.json")["profile"] != sync.PROFILE
        or stats["matched"] < 150
        or stats["coverage"] < 0.95
        or stats["longest_run"] < 74
    ):
        raise ValueError("Failed recorder completion or six-camera coverage policy")
    geom = StaticMap(vmap)
    repair = validation.get("camera_recovery", {})
    frames = list(sync.lines(clip / "frames.jsonl"))
    evidence = None
    if manifest["map_status"] == xodr.STATUS:
        evidence = xodr.inventory(store.location(clip, "raw"), manifest)
    fingerprint = inventory(clip, raw=True, decode=decode)
    metrics = dict(
        **lights.identity(ident),
        frames=len(frames),
        expected=stats["expected_span"],
        coverage=stats["coverage"],
        longest=stats["longest_run"],
        state_pairs=len(aligned),
        mesh=mesh is not None,
        map_status=manifest["map_status"],
        raw_lane_sources=sum(
            bool(g["summary"]["lanes"]) for g in manifest["groups"].values()
        ),
        asl_recovered=repair.get("recovered", 0),
        asl_requested=repair.get("requested", 0),
        camera_counts={k: stats["streams"][k] for k in sync.CAMERAS},
        raw_bytes=fingerprint["bytes"],
        raw_sha256=fingerprint["sha256"],
    )
    return SimpleNamespace(
        clip=clip,
        pref=pref,
        key=lights.identity(ident),
        metrics=metrics,
        frames=frames,
        states=states,
        vector=vmap,
        geom=geom,
        manifest=manifest,
        xodr_evidence=evidence,
    )


def scene_labels(src, work):
    """All aligned timestamps. Preserve map-frame boxes and IDs independently of the raster."""
    geom = src.geom
    profile = {}
    if src.xodr_evidence is not None:
        classes = {}
        profile = dict(map_profile=xodr.PROFILE, unavailable=list(xodr.UNAVAILABLE))
        review = dict(
            source="map/vector_map.json",
            xodr=src.xodr_evidence["summary"],
            edge_classification="unavailable",
            **profile,
        )
    elif (
        src.metrics["raw_lane_sources"] == 1
        and src.metrics["map_status"] == "PARQUET_LANES"
    ):
        review, classes = preview.raw_check(
            src.vector, store.location(src.clip, "raw"), src.manifest
        )
    else:
        raise ValueError(f"No unambiguous supported map source for {src.clip.name}")
    n = len(src.frames)
    packed = np.zeros((n, len(MASKS) + len(preview.ACTORS), N, N // 8), np.uint8)
    direction = np.empty((n, 2, N, N), np.float32)
    poses = np.empty((n, 4), np.float64)
    actor_counts, tracks = Counter(), set()
    blank = np.zeros((N, N), bool)
    empty = unseeded = 0
    with (work / "scene_frames.jsonl").open("x", encoding="utf8") as fp:
        for i, frame in enumerate(src.frames):
            t = frame["stamp_ns"]
            ref = src.states["ego"][t][1]
            actors = src.states["actors"][t][1]
            static, extras, stats = geom.raster(ref, classes)
            if not np.isfinite(static).all():
                raise ValueError(f"Invalid static map at {t}")
            occ, _ = preview.actors_at(actors, ref)
            poses[i] = ref
            empty += int(not stats["road_cells"])
            unseeded += int(not stats["seeded"])
            direction[i] = static[6:8]
            layers = [
                *static[:6],
                static[8],
                *(extras.get(k, blank) for k in MASKS[7:]),
                *occ,
            ]
            packed[i] = np.packbits(
                np.asarray(layers, bool), axis=-1, bitorder="little"
            )
            rows = []
            for track, label, box in actors:
                category = preview.ACTORS[preview.kind(label)]
                actor_counts[category] += 1
                tracks.add(track)
                rows.append(
                    dict(track_id=track, label=label, category=category, box=list(box))
                )
            fp.write(
                fusion.dump(
                    dict(
                        **src.key,
                        index=i,
                        stamp_ns=str(t),
                        ego_xyzyaw=ref,
                        actors=rows,
                        ego_line=frame["ego_line"],
                        actors_line=frame["actors_line"],
                        images=frame["images"],
                        map_stats=stats,
                    )
                )
                + "\n"
            )
    if empty == n:
        raise ValueError("No road cells in any aligned frame")
    np.savez_compressed(
        work / "scene_bev.npz",
        **src.key,
        packed=packed,
        **profile,
        bitorder="little",
        resolution_m=M,
        channels=np.array([*MASKS, *preview.ACTORS]),
        lane_direction=direction,
        static_features_present=geom.present,
        static_features=np.array(CHANNELS),
        index=np.arange(n, dtype=np.int64),
        stamp_ns=np.array([r["stamp_ns"] for r in src.frames], np.int64),
        ego_xyzyaw=poses,
    )
    ci.atomic_json(
        work / "scene.json",
        dict(
            **src.key,
            frames=n,
            box_fields=grid.BOX_FIELDS,
            vector_audit=review,
            **profile,
            rejected=geom.rejected,
            source="Simulated map and actor states",
            frame="Boxes in map coordinates. Grids centered on each base_link, x up, y left.",
            unknown="Uncovered road cells are unknown. Occlusion is not modeled.",
        ),
    )
    return dict(
        lanes=len(geom.lanes),
        **profile,
        rejected_geometry=len(geom.rejected),
        empty_road_frames=empty,
        unseeded_frames=unseeded,
        tracks=len(tracks),
        actor_frames=dict(actor_counts),
    )


def project(src, work, pages):
    folder = work / "signals"
    folder.mkdir()
    args = SimpleNamespace(timing="auto", frames=0, axes="auto", portable=False)
    meta, ui = signals.run_clip(src.clip, src.pref, folder / src.clip.name, args)
    ci.atomic_json(
        folder / "summary.json",
        dict(
            format="jepa-signal-projection-6a",
            timing=args.timing,
            portable=False,
            split_sha256=maps.SPLIT_SHA,
            clips=[meta],
            errors=[],
        ),
    )
    if pages:
        signals.page(folder / "index.html", [ui])
    return meta


def control_labels(src, work, models, pages):
    """Use the same Step 6A, 6B and 6C implementations and defaults as interactive review."""
    meta = project(src, work, pages)
    a, b, c = [work / name for name in ("signals", "controls", "fusion")]
    # Hide transient staging links in console output. Keep raw and reports at a fixed relative depth.
    with (work / "stages.log").open("w", encoding="utf8") as log, redirect_stdout(log):
        controls.run(lights.parse([str(a), str(work)], controls=True), *models).rename(
            b
        )
        fusion.run(
            fusion.parse([str(a), str(b), str(work), "--raw", str(src.clip.parent)])
        ).rename(c)
    (work / "stages.log").unlink()
    if not pages:
        for path in VIEWS[1:]:
            (work / path).unlink()
    obs = ci.read_json(b / "summary.json")["clips"][0]
    signs = obs["signs"]
    fused = ci.read_json(c / "summary.json")["clips"][0]
    if any(m["frames"] != len(src.frames) for m in (obs, signs, fused)):
        raise ValueError("Annotation stage omitted frames")
    linked = fused["coverage"]["light"]
    graph = ci.read_json(c / src.clip.name / "control_graph.json")
    # Count frames only inside the local grid. The full graph also contains distant map objects.
    with np.load(c / src.clip.name / "wait_bev.npz", allow_pickle=False) as data:
        masks = data["packed"]
        grid_counts = {
            name: int(np.any(masks[:, i], axis=(1, 2)).sum())
            for i, name in enumerate(data["channels"].tolist())
        }
    return dict(
        grid_frames=grid_counts,
        graph_lanes=len(graph["lanes"]),
        mapped_lights=obs["mapped_lights"],
        mapped_stops=meta["map_counts"]["stop_signs"],
        projected_heads=obs["head_frames"],
        confirmed_heads=obs["confirmed"],
        light_labels=obs["labels"],
        light_reasons=obs["reasons"],
        both_views=meta["paired"]["light_frames"],
        sign_detections=signs["detections"],
        unmatched_detections=signs["unmatched"],
        mapped_signs=signs["mapped"],
        projected_signs=signs["projected_sign_frames"],
        confirmed_signs=signs["confirmed"],
        sign_labels=signs["labels"],
        sign_conflicts=signs["map_conflicts"],
        camera_conflicts=signs["camera_conflicts"],
        wait_lines=fused["wait_lines"],
        light_lanes=linked["lanes"],
        with_wait=linked["with_wait"],
        ambiguous_waits=fused["ambiguous_waits"],
        signal_counts=fused["signal_counts"]["waiting"],
        missing_tables=meta["missing_tables"],
        shared_lanes=meta["shared_lane_ids"],
    )


def check_xodr_grid(data, scene):
    packed = data["packed"]
    mask = dict(zip(data["channels"].tolist(), packed.transpose(1, 0, 2, 3)))
    if scene:
        if (
            data["map_profile"].item() != xodr.PROFILE
            or data["unavailable"].tolist() != list(xodr.UNAVAILABLE)
            or mask["barrier"].any()
            or mask["tall_curb"].any()
        ):
            raise ValueError("Invalid XODR edge availability")
        return
    waits = mask["marked_wait"] | mask["implicit_wait"] | mask["unspecified_wait"]
    if (
        data["signal_unavailable"].item() is not True
        or any(
            mask[k].any()
            for k in (
                "red",
                "green",
                "yellow",
                "linked_light",
                "signal_complete",
                "partial",
                "compound",
                "conflict",
            )
        )
        or not np.array_equal(waits, mask["unknown"])
        or not np.array_equal(waits, mask["signal_invalid"])
    ):
        raise ValueError("Invalid XODR wait or signal masks")


def check_alignment(src, work):
    cid = src.clip.name
    stamps = np.array([f["stamp_ns"] for f in src.frames], np.int64)
    n = len(stamps)
    series = [
        work / "scene_frames.jsonl",
        work / "signals" / cid / "projections.jsonl",
        work / "controls" / cid / "lights.jsonl",
        work / "controls" / cid / "signs.jsonl",
        work / "fusion" / cid / "control_frames.jsonl",
    ]
    if src.xodr_evidence is not None:
        links = ci.read_json(work / "signals" / cid / "map_links.json")
        graph = ci.read_json(work / "fusion" / cid / "control_graph.json")
        if (
            links["audit"]["xodr"] != src.xodr_evidence
            or not links.get("signal_unavailable")
            or not graph.get("signal_unavailable")
            or any(o["kind"] == "light" for o in graph["objects"].values())
        ):
            raise ValueError("Control graph differs from OpenDRIVE evidence policy")
    for p in series:
        for i, (row, t) in enumerate(zip(sync.lines(p), stamps, strict=True)):
            if (
                lights.identity(row) != src.key
                or row["index"] != i
                or row["stamp_ns"] != str(t)
            ):
                raise ValueError(f"Frame/identity mismatch at {p.name} row {i}")
    poses = np.array([src.states["ego"][t][1] for t in stamps])
    for path, channels in (
        (work / "scene_bev.npz", [*MASKS, *preview.ACTORS]),
        (work / "fusion" / cid / "wait_bev.npz", list(fusion.bev.CHANNELS)),
    ):
        with np.load(path, allow_pickle=False) as data:
            pose = data["ego_xyzyaw"]
            if (
                not np.array_equal(data["stamp_ns"], stamps)
                or not np.array_equal(data["index"], np.arange(n))
                or any(data[k].item() != v for k, v in src.key.items())
                or data["channels"].tolist() != channels
                or data["packed"].shape != (n, len(channels), N, N // 8)
                or float(data["resolution_m"]) != M
                or data["bitorder"].item() != "little"
                or pose.shape != poses.shape
                or not np.allclose(pose[:, :3], poses[:, :3], atol=1e-5, rtol=0)
                or not np.allclose(
                    np.exp(1j * pose[:, 3]), np.exp(1j * poses[:, 3]), atol=1e-4, rtol=0
                )
            ):
                raise ValueError(f"Invalid grid alignment in {path.name}")
            if src.xodr_evidence is not None:
                check_xodr_grid(data, path.name == "scene_bev.npz")
            if path.name == "scene_bev.npz" and data["lane_direction"].shape != (
                n,
                2,
                N,
                N,
            ):
                raise ValueError("Invalid direction grid")


def recipe_family(version):
    """Normalize only the two reviewed sets of source file hashes."""
    body = {k: v for k, v in version.items() if k != "sha256"}
    if version.get("sha256") != hashes(body):
        raise ValueError("Annotation recipe checksum mismatch")
    group = {k: v for k, v in body["modules"].items() if k in batch_compat.FILES}
    if hashes(group) in batch_compat.REVIEWED:
        body["modules"] = {k: v for k, v in body["modules"].items() if k not in group}
        body["reviewed_6d"] = batch_compat.REVIEWED[0]
        return hashes(body)
    return version["sha256"]


def validate(src, folder, version=None, pages=False):
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError(f"Missing or unsafe product at {folder}")
    record = ci.read_json(folder / "complete.json")
    saved = record["recipe"]
    family = recipe_family(saved)
    same = version is None or saved == version
    if (
        not same
        and src.metrics["map_status"] == "PARQUET_LANES"
        and src.metrics["raw_lane_sources"] == 1
    ):
        same = family == recipe_family(version)
    if src.xodr_evidence is not None and (
        "xodr.py" not in saved["modules"]
        or record["metrics"].get("map_profile") != xodr.PROFILE
    ):
        raise ValueError("Missing XODR provenance")
    if (
        record.get("checksum")
        != hashes({k: v for k, v in record.items() if k != "checksum"})
        or record["format"] != FORMAT
        or record["raw_sha256"] != src.metrics["raw_sha256"]
        or record["identity"] != src.key
        or not same
        or (pages and not record["pages"])
        or (record["pages"] and not all((folder / view).is_file() for view in VIEWS))
        or record["products"] != inventory(folder)
    ):
        raise ValueError(
            f"{folder.name} changed, is incomplete or has a different annotation version"
        )
    check_alignment(src, folder)
    return record


def publish(src, root, models, version, pages, replace=False):
    """Commit one complete recording at a time. Never alter raw data or discard an old product."""
    directory = root / "annotations"
    directory.mkdir(exist_ok=True)
    dest = directory / src.clip.name
    if dest.is_symlink():
        raise ValueError("Refusing a symlinked annotation directory")
    if dest.exists() and not replace:
        return validate(src, dest, version, pages), "reused"
    start = time.monotonic()
    tmp = Path(tempfile.mkdtemp(prefix=".building-", dir=directory))
    try:
        stats = scene_labels(src, tmp)
        scene_end = time.monotonic()
        print(
            f"{src.clip.name} · {len(src.frames)} frames · projecting, classifying and fusing",
            flush=True,
        )
        stats.update(control_labels(src, tmp, models, pages))
        check_alignment(src, tmp)
        record = dict(
            format=FORMAT,
            identity=src.key,
            raw_sha256=src.metrics["raw_sha256"],
            recipe=version,
            products=inventory(tmp),
            pages=pages,
            metrics=stats,
            scene_seconds=round(scene_end - start, 3),
            seconds=round(time.monotonic() - start, 3),
        )
        record["checksum"] = hashes(record)
        ci.atomic_json(tmp / "complete.json", record)
        prior = None
        if dest.exists():
            archive = root / "archive"
            archive.mkdir(exist_ok=True)
            prior = archive / (dest.name + "-" + uuid.uuid4().hex[:12])
            dest.rename(prior)
        try:
            tmp.rename(dest)
        except BaseException:
            if prior:
                prior.rename(dest)
            raise
        return record, "annotated"
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)
