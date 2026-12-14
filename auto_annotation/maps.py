# SPDX-License-Identifier: Apache-2.0
"""Pin V2 resources, retain original map bytes, and backfill completed six-camera recordings."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import sys
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from alpasim_dataset_tools import capture_identity as ci
from alpasim_dataset_tools import jepa_map_store as store
from alpasim_dataset_tools.jepa_sync import CAMERAS, PROFILE

from auto_annotation import map_fields as fields
from auto_annotation import map_source as src

SPLIT_FILE = Path(__file__).resolve().parent / "config/scene_split_v2.csv"
SPLIT_SHA = "81ec56097e0a99aa5275bbe5cbb4dd5bfa41cb3e51a24692ae874c806705a629"


def selection():
    data = SPLIT_FILE.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != SPLIT_SHA:
        raise ValueError("JEPA V2 split checksum mismatch")
    return {r["scene_id"]: r for r in csv.DictReader(io.StringIO(data.decode("utf8")))}


def select_candidates(candidates, completed):
    """Never re-rank or silently substitute another release in the pinned mode."""
    choices = selection()
    selected = []
    skipped = rank2 = 0
    for scene, entry in candidates:
        pref = choices.get(scene)
        if not pref:
            skipped += 1
            continue
        matches = [
            row
            for row in entry["candidates"]
            if row["scene_id"] == scene
            and row["uuid"] == pref["preferred_artifact_uuid"]
            and row["release"].split("_")[0] == pref["hf_revision"].replace(".", "")
        ]
        if len(matches) != 1:
            raise ValueError(f"{scene}: missing or ambiguous pinned artifact")
        row = matches[0]
        if scene in completed and completed[scene]["artifact_uuid"] != row["uuid"]:
            raise ValueError(
                f"Previously recorded {scene} used another artifact. Keep it separate."
            )
        selected.append(
            (
                scene,
                dict(
                    entry,
                    candidates=[
                        dict(
                            row,
                            bev_split=pref["split"],
                            bev_revision=pref["hf_revision"],
                        )
                    ],
                ),
            )
        )
        rank2 += int(row["candidate_rank"] == "2")
    print(
        f"V2 manifest: selected={len(selected)} rank2={rank2} unassigned_skipped={skipped}"
    )
    return selected


def match(identity, pref):
    ci.validate_identity(identity)
    if identity.get("profile") != PROFILE:
        raise ValueError("Expected a verified six-camera JEPA recording")
    rev = pref["hf_revision"]
    expected = dict(
        scene_id=pref["scene_id"],
        artifact_uuid=pref["preferred_artifact_uuid"],
        hf_repo_id=src.REPO,
        hf_revision=rev,
        usdz_filename=src.filename({"scene_id": pref["scene_id"], "revision": rev}),
    )
    for key, value in expected.items():
        if identity.get(key) != value:
            raise ValueError(f"Wrong {key} for {pref['scene_id']}")
    if identity["release"].split("_")[0] != rev.replace(".", ""):
        raise ValueError("Release mismatch")
    return pref["split"]


def table(blob, identity):
    import pyarrow as pa
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(pa.BufferReader(blob))
    if (
        pf.metadata.num_rows > 500000
        or sum(
            pf.metadata.row_group(i).total_byte_size
            for i in range(pf.metadata.num_row_groups)
        )
        > 128 * src.MIB
    ):
        raise ValueError("Unexpectedly large map table")
    rows = []
    verified = False
    for batch in pf.iter_batches(batch_size=2048, use_threads=False):
        for r in batch.to_pylist():
            clip = (r.get("key") or {}).get("clip_id") or r.get("key.clip_id")
            if clip:
                if str(clip).removeprefix("clipgt-") != identity["scene_id"][7:]:
                    raise ValueError("Map table clip_id mismatch")
                verified = True
            rows.append(r)
    return rows, verified


def _read(archive, directory, identity, origin):
    import yaml

    files = {}
    roots = defaultdict(dict)
    xodr = None
    anchor = None
    checked = set()
    total = 0
    with zipfile.ZipFile(archive) as z:
        count = Counter(z.namelist())
        if any(count[k] > 1 for k in store.ALLOWED | {"metadata.yaml"}):
            raise ValueError("Duplicate map or metadata member")
        if "metadata.yaml" in count:
            if z.getinfo("metadata.yaml").file_size > src.MIB:
                raise ValueError("Oversized USDZ metadata")
            meta = yaml.safe_load(z.read("metadata.yaml")) or {}
            if not isinstance(meta, dict):
                raise ValueError("Malformed USDZ metadata")
            for key, field in (("scene_id", "scene_id"), ("uuid", "artifact_uuid")):
                if meta.get(key):
                    if str(meta[key]) != identity[field]:
                        raise ValueError(f"USDZ {key} mismatch")
                    checked.add("metadata." + key)
        for info in z.infolist():
            name = info.filename
            if name not in store.ALLOWED:
                continue
            total += info.file_size
            if info.file_size > store.MAX_ONE or total > store.MAX_TOTAL:
                raise ValueError("Map member size exceeds limits")
            blob = z.read(info)
            item = dict(bytes=len(blob), sha256=hashlib.sha256(blob).hexdigest())
            if name == "map.xodr":
                from auto_annotation.xodr import rig_anchor

                xodr = fields.xodr(blob)
                anchor = rig_anchor(z)
            else:
                root, base = name.split("/")
                records, verified = table(blob, identity)
                if verified:
                    checked.add("table.clip_id")
                item["rows"] = len(records)
                roots[root][base.removesuffix(".parquet")] = records
            out = directory / name
            out.parent.mkdir(exist_ok=True)
            with out.open("xb") as f:
                f.write(blob)
            files[name] = item
    if not ({"table.clip_id", "metadata.scene_id"} & checked):
        raise ValueError("No independently verifiable scene ID in USDZ")
    if not files:
        raise ValueError("USDZ contains no supported map or calibration files")
    groups = {}
    for root, tables in roots.items():
        grp = fields.links(tables)
        grp["missing"] = sorted(set(store.NAMES) - set(tables))
        light = grp["geometry"].get("traffic_light")
        grp["light_table"] = (
            "MISSING"
            if not light
            else (
                "EMPTY"
                if not light["rows"]
                else (
                    "HAS_GEOMETRY"
                    if light["unique_joinable"]
                    else (
                        "NULL_ID_AND_GEOMETRY"
                        if not light["with_id"] and not light["geometry_rows"]
                        else "NO_UNIQUE_GEOMETRY"
                    )
                )
            )
        )
        groups[root] = grp
    lanes = any(g["summary"]["lanes"] for g in groups.values())
    kind = (
        "PARQUET_LANES"
        if lanes
        else "XODR_ONLY" if xodr and xodr["tags"]["lane"] else "NO_CONFIRMED_LANES"
    )
    return dict(
        format=store.FORMAT,
        split=identity["bev_split"],
        split_sha256=SPLIT_SHA,
        **{k: identity[k] for k in store.BIND},
        source=origin,
        expected_hf_commit=src.COMMITS[identity["hf_revision"]],
        identity_evidence=sorted(checked),
        map_status=kind,
        files=files,
        bytes=total,
        groups=groups,
        xodr=xodr,
        **(
            dict(xodr_anchor=anchor)
            if anchor is not None and kind == "XODR_ONLY"
            else {}
        ),
        light_phase="NOT_EXTRACTED",
        scope="Original map and alignment data. No projected visual states or drivable-area target. "
        "Do not expose full-clip ego poses to the model.",
    )


def extract(archive, directory, identity, origin):
    directory.mkdir(parents=True, exist_ok=False)
    try:
        data = _read(archive, directory, identity, origin)
    except (OSError, ValueError):
        raise
    except ModuleNotFoundError as exc:
        raise ValueError(
            f"Missing {exc.name} in AlpaSim environment {sys.executable}"
        ) from None
    except Exception as exc:
        raise ValueError("Cannot parse USDZ map: " + type(exc).__name__) from None
    ci.atomic_json(directory / "manifest.json", data)
    store.validate(directory, identity, identity["bev_split"])
    return data


def clip_identity(clip, pref):
    if clip.is_symlink():
        raise ValueError("Unexpected clip symlink")
    identity = ci.read_json(clip / "scene_identity.json")
    split = match(identity, pref)
    validation = ci.read_json(clip / "validation.json")
    metadata = ci.read_json(clip / "metadata.json")
    for doc in (validation, metadata):
        for key in ("scene_id", "artifact_uuid", "recording_uuid"):
            if doc.get(key) != identity[key]:
                raise ValueError(f"{clip.name}: inconsistent {key}")
    if (
        identity["state"] != "complete"
        or identity.get("scene_verified") is not True
        or identity.get("clip_id") != clip.name
        or validation.get("valid") is not True
        or validation.get("map_scene_id") != identity["scene_id"]
        or metadata.get("dataset_format_version") != PROFILE
        or tuple(metadata.get("camera_names", [])) != tuple(CAMERAS)
        or not (clip / "frames.jsonl").is_file()
    ):
        raise ValueError("Invalid or incomplete six-camera clip")
    return dict(identity, bev_split=split)


def validate_existing(path, record, pref):
    manifest = store.validate(path, record, pref["split"])
    if (
        manifest.get("expected_hf_commit") != src.COMMITS[record["hf_revision"]]
        or manifest.get("split_sha256") != SPLIT_SHA
    ):
        raise ValueError("Map resource or split version mismatch")
    return manifest


def verify_existing(clip, pref):
    ident = clip_identity(clip, pref)
    return validate_existing(store.location(clip, "raw"), ident, pref)


def migrate(clip, record, pref):
    """Under the batch lock, validate both stores before any same-filesystem rename."""
    from auto_annotation import grid

    raw = store.location(clip, "raw")
    mesh = store.location(clip, "mesh")
    folder = clip / "map"
    vector = folder / "vector_map.json"
    if vector.is_symlink() or not vector.is_file():
        raise ValueError("Expected a local map/vector_map.json")
    vmap = ci.read_json(vector)
    if vmap.get("scene_id") != record["scene_id"] or vmap.get("frame_id") != "map":
        raise ValueError("Wrong vector map identity or frame")
    if not raw.exists():
        raise ValueError("No retained map. First run maps without --migrate.")
    data = validate_existing(raw, record, pref)
    expected = ci.read_json(clip / "validation.json").get("static_available")
    if expected is not None and expected != mesh.is_dir():
        raise ValueError("Static mesh flag and files disagree")
    if mesh.is_dir():
        if any((mesh / f).is_symlink() for f in ("columns.npz", "metadata.json")):
            raise ValueError("Unexpected static geometry link")
        grid.mesh_columns(mesh, record)
    moved = False
    for source_path, kind in ((raw, "raw"), (mesh, "mesh")):
        if not source_path.exists() or source_path.parent == folder:
            continue
        dest = folder / kind
        if dest.exists() or dest.is_symlink():
            raise ValueError(f"Refusing to overwrite {dest}")
        source_path.rename(dest)
        moved = True
    if moved:
        validate_existing(folder / "raw", record, pref)
    return "migrated" if moved else "verified", data, 0


def retain(args, clip, pref):
    record = clip_identity(clip, pref)
    if getattr(args, "migrate", False):
        return migrate(clip, record, pref)
    path = store.location(clip, "raw")
    if path.exists() or path.is_symlink():
        return "verified", validate_existing(path, record, pref), 0
    if args.check_only:
        raise ValueError("map/raw missing")
    with tempfile.TemporaryDirectory(dir=clip, prefix=".map-stage-") as temp:
        stage = Path(temp) / "maps"
        with src.source(record, args) as (archive, origin):
            extract(archive, stage, record, origin)
            nbytes = getattr(archive, "nbytes", 0)
        data = store.publish(stage, clip, record, pref["split"])
    return "saved", data, nbytes


def execute(args):
    if not args.raw.is_dir():
        raise ValueError("Recording root does not exist")
    choices = selection()
    with ci.ExclusiveLease(ci.control_dir(args.raw) / "batch.lock"):
        complete = ci.scan_complete_clips(args.raw)
        records = []
        for meta in complete:
            clip = args.raw / meta["clip_id"]
            index = int(ci.read_json(clip / "scene_identity.json")["scene_index"])
            if not args.start <= index <= args.end:
                continue
            line = dict(
                clip=clip.name,
                scene_index=index,
                scene_id=meta["scene_id"],
                recording_uuid=meta["recording_uuid"],
                artifact_uuid=meta["artifact_uuid"],
            )
            records.append(line)
            try:
                if meta["scene_id"] not in choices:
                    raise ValueError("Scene outside frozen V2 split")
                status, m, download = retain(args, clip, choices[meta["scene_id"]])
                groups = {
                    root: dict(
                        g["summary"],
                        missing=g["missing"],
                        light_table=g["light_table"],
                        geometry=g["geometry"],
                    )
                    for root, g in m["groups"].items()
                }
                line.update(
                    status=status,
                    map_path=str(store.location(clip, "raw").relative_to(clip)),
                    split=m["split"],
                    revision=m["hf_revision"],
                    source=m["source"],
                    map_status=m["map_status"],
                    bytes=m["bytes"],
                    groups=groups,
                    range_bytes=download,
                    xodr=m["xodr"] is not None,
                    file_count=len(m["files"]),
                    phase=m["light_phase"],
                )
                print(
                    f"{clip.name} {status} {m['map_status']} {m['bytes'] / src.MIB:.2f} MiB",
                    *[
                        f"{k} lanes={g['lanes']} lights={g['lights']} pairs={g['light_lane_pairs']} "
                        f"stop={g['stop_signs']} wait={g['wait_lines']}"
                        for k, g in groups.items()
                    ],
                    flush=True,
                )
            except Exception as exc:
                why = (
                    str(exc)
                    if type(exc) in (ValueError, src.AuditError)
                    else type(exc).__name__
                )
                line.update(status="error", error=why[:250])
                print(f"{clip.name} ERROR {line['error']}", file=sys.stderr, flush=True)
        if not records:
            raise ValueError(
                "No completed recordings in the selected scene index range"
            )
        counts = Counter(r["status"] for r in records)
        output = args.raw / "reports"
        output.mkdir(exist_ok=True)
        report = Path(tempfile.mkdtemp(dir=output, prefix="maps-")) / "summary.json"
        ci.atomic_json(
            report,
            dict(
                counts=counts,
                scene_index_range=[args.start, args.end],
                total_bytes=sum(x.get("bytes", 0) for x in records),
                clips=records,
            ),
        )
        print("Map report:", report)
        return int(counts["error"] > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("start", type=int, nargs="?", default=1)
    parser.add_argument("end", type=int, nargs="?", default=10**9)
    parser.add_argument("--offline", action="store_true")
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--migrate",
        action="store_true",
        help="Move verified local map_raw and optional static_raw under map/. Never download.",
    )
    action.add_argument(
        "--check-only",
        action="store_true",
        help="Verify saved maps only. No downloads.",
    )
    parser.add_argument("--usdz-dir", type=Path, action="append", default=[])
    parser.add_argument("--hub", type=Path, action="append", default=[])
    args = parser.parse_args()
    args.project = Path(__file__).resolve().parents[1]
    args.raw = args.raw.expanduser().resolve()
    if not 1 <= args.start <= args.end:
        parser.error("Expected an inclusive scene index range")
    return execute(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        sys.exit(f"Map check stopped: {exc}")
