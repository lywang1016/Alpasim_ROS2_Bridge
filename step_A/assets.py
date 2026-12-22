"""Content identity for cached and explicitly requested pinned NuRec assets."""

import os
import zipfile
import uuid
import fcntl
import re
import csv
from a_pilot.common import require, readj, savej, one
from a_pilot.cache import check
from experiment import LOCK


def catalog(repo, row):
    clip = row["scene_id"].removeprefix("clipgt-")
    release = row["revision"]
    require(
        str(uuid.UUID(clip)) == clip and str(uuid.UUID(row["uuid"])) == row["uuid"], "Invalid identifier"
    )
    require(
        row["hf_path"] == f"sample_set/{release}_release/{clip}/{clip}.usdz", "Unexpected asset path"
    )
    with (repo / "data/scenes/clip_catalog.csv").open(newline="") as f:
        item = one((x for x in csv.DictReader(f) if x["uuid"] == row["uuid"]), "native asset")
    require(
        (item["clip_id"], item["hf_revision"], item["nre_version_string"], item["path"])
        == (row["scene_id"], release, row["nre_version"], row["hf_path"]),
        "Native catalog disagrees",
    )
    return item


def validate(file, row, proof):
    import yaml

    require(
        proof["commit"] == LOCK["scene_commits"][row["revision"]]
        and proof["path"] == row["hf_path"]
        and proof["uuid"] == row["uuid"]
        and re.fullmatch("[0-9a-f]{64}", proof["sha256"]),
        "Invalid trusted source",
    )
    require(
        not file.is_symlink() and file.is_file() and file.stat().st_size == proof["bytes"] > 0,
        "Size or path mismatch",
    )
    check(file, proof["sha256"], deep=True)
    with zipfile.ZipFile(file) as z:
        meta = yaml.safe_load(z.read("metadata.yaml"))
        require(
            (meta["scene_id"], meta["uuid"], meta["version_string"])
            == (row["scene_id"], row["uuid"], row["nre_version"]),
            "Asset identity mismatch",
        )
        for key in ("rig_trajectories.json", "sequence_tracks.json"):
            require(z.getinfo(key).file_size > 0, "Missing " + key)


def remote_proof(row):
    from huggingface_hub import HfApi, get_token

    commit = LOCK["scene_commits"][row["revision"]]
    item = one(
        HfApi(token=get_token()).get_paths_info(
            LOCK["scene_dataset"], [row["hf_path"]], revision=commit, repo_type="dataset"
        ),
        "pinned LFS metadata",
    )
    require(
        item.path == row["hf_path"]
        and item.lfs
        and item.size == item.lfs.size
        and re.fullmatch("[0-9a-f]{64}", item.lfs.sha256),
        "No trusted LFS size or sha256",
    )
    return dict(commit=commit, path=item.path, uuid=row["uuid"], bytes=item.size, sha256=item.lfs.sha256)


def download(file, proof):
    import httpx
    from huggingface_hub import get_token, hf_hub_url

    url = hf_hub_url(LOCK["scene_dataset"], proof["path"], repo_type="dataset", revision=proof["commit"])
    token = get_token()
    headers = {"Authorization": "Bearer " + token} if token else {}
    with httpx.stream("GET", url, headers=headers, follow_redirects=True, timeout=120) as response:
        require(response.status_code == 200, f"Asset download failed ({response.status_code})")
        with file.open("xb") as out:
            for chunk in response.iter_bytes(4 << 20):
                out.write(chunk)
                require(out.tell() <= proof["bytes"], "Larger than declared LFS object")
            out.flush()
            os.fsync(out.fileno())


def acquire(repo, root, row, fetch, guard):
    catalog(repo, row)
    guard()
    uid = row["uuid"]
    target = root / (uid + ".usdz")
    proofs = root / ".verified"
    require(not proofs.is_symlink(), "Invalid metadata directory")
    proofs.mkdir(exist_ok=True)
    record = proofs / (uid + ".json")
    with (proofs / (uid + ".lock")).open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        guard()
        require(not record.is_symlink(), "Invalid proof path")
        if record.exists():
            proof = readj(record)
        else:
            require(fetch, "No pinned proof. Use explicit --fetch to verify the LFS metadata first")
            proof = remote_proof(row)
        guard()
        exists = os.path.lexists(target)
        if exists:
            validate(target, row, proof)
        else:
            require(fetch, "USDZ missing. Use explicit --fetch")
            stage = root / (".partial-" + uuid.uuid4().hex)
            stage.mkdir()
            part = stage / target.name
            download(part, proof)
            validate(part, row, proof)
            guard()
            require(not os.path.lexists(target), "Concurrent asset publish")
            part.rename(target)
            validate(target, row, proof)
        guard()
        if not record.exists():
            savej(record, proof)
        return dict(
            origin="HIT" if exists else "FETCH",
            path=str(target),
            size=proof["bytes"],
            sha256=proof["sha256"],
            asset=uid,
            commit=proof["commit"],
        )


def timing(file, row):
    import io
    import polars as pl
    from alpasim_utils.artifact import Artifact
    from experiment import COMMON

    art = Artifact(str(file))
    with zipfile.ZipFile(file) as z:
        if "clipgt/clip.parquet" in z.namelist():
            key = one(pl.read_parquet(io.BytesIO(z.read("clipgt/clip.parquet"))).to_dicts(), "clip")[
                "key"
            ]
            require(key["clip_id"] == row["scene_id"][7:], "Embedded clip mismatch")
    require(art.map is not None and len(art.map.lanes) > 0, "No usable map, quarantine coverage")
    start = int(art.rig.first_camera_frame_end_us(CAMERAS))
    last = int(art.rig.trajectory.time_range_us.stop) - 1
    dt = COMMON["dt"]
    total = min(COMMON["requested"], (last - start) // dt)
    forced = COMMON["forced"] // dt
    require(total > forced and forced == 22 and dt == 100000, "Invalid handover")
    return dict(
        first_render_us=start,
        last_us=last,
        requested=COMMON["requested"],
        dt_us=dt,
        total=total,
        forced=forced,
        expected=total - forced,
        map_source=art.map_source,
    )


CAMERAS = [
    "camera_" + s
    for s in [
        "front_wide_120fov",
        "front_tele_30fov",
        "cross_left_120fov",
        "cross_right_120fov",
        "rear_left_70fov",
        "rear_right_70fov",
    ]
]
