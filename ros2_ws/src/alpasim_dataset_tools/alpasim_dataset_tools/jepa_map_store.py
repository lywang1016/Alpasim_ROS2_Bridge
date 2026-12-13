# SPDX-License-Identifier: Apache-2.0
"""Portable map sidecars. No pyarrow, Hugging Face or ROS imports in the recorder."""

import hashlib

from . import capture_identity as ci

FORMAT = "jepa-map-raw-v1"
NAMES = (
    "clip",
    "calibration_estimate",
    "egomotion_estimate",
    "lane",
    "lane_line",
    "road_boundary",
    "road_marking",
    "road_island",
    "intersection_area",
    "drivable_space",
    "crosswalk",
    "gore_area",
    "buffer_zone",
    "traffic_light",
    "traffic_sign",
    "wait_line",
    "association",
    "pole",
)
ALLOWED = {"map.xodr"} | {
    f"{root}/{key}.parquet" for root in ("clipgt", "map_data") for key in NAMES
}
BIND = (
    "scene_id",
    "artifact_uuid",
    "recording_uuid",
    "hf_repo_id",
    "hf_revision",
    "usdz_filename",
)
MAX_ONE = 24 * 1024 * 1024
MAX_TOTAL = 96 * 1024 * 1024


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
        return h.hexdigest()


def validate(store, identity, split):
    path = store / "manifest.json"
    if store.is_symlink() or path.is_symlink() or not path.is_file():
        raise ValueError(f"Map manifest missing or not local: {path}")
    data = ci.read_json(path)
    if data.get("format") != FORMAT or data.get("split") != split:
        raise ValueError(f"Map format or split mismatch at {store}")
    for key in BIND:
        if not identity.get(key) or identity[key] != data.get(key):
            raise ValueError(f"Map {key} mismatch at {store}")
    entries = data.get("files")
    if not isinstance(entries, dict) or not entries or set(entries) - ALLOWED:
        raise ValueError(f"Unexpected map file list at {store}")
    total = 0
    for name, info in entries.items():
        f = store / name
        if (
            f.is_symlink()
            or f.parent.is_symlink()
            or not f.is_file()
            or not 0 < f.stat().st_size <= MAX_ONE
            or f.stat().st_size != info["bytes"]
            or digest(f) != info["sha256"]
        ):
            raise ValueError(f"Map content verification failed: {f}")
        total += info["bytes"]
    if total != data.get("bytes") or total > MAX_TOTAL:
        raise ValueError(f"Map size mismatch at {store}")
    return data


def stage_path(raw, identity):
    recording = ci.canonical_uuid(identity["recording_uuid"])
    return ci.control_dir(raw) / "jepa_maps" / recording


# All new map assets share map/ with vector_map.json. Keep old clips readable.
LEGACY = {"raw": "map_raw", "mesh": "static_raw"}


def location(clip, kind):
    """Resolve exactly one layout. Reject dangling links and duplicate stores."""
    folder = clip / "map"
    old, new = clip / LEGACY[kind], folder / kind
    if clip.is_symlink() or not clip.is_dir():
        raise ValueError(f"Not a local recording directory: {clip}")
    for path in (folder, old, new):
        if path.is_symlink() or (path.exists() and not path.is_dir()):
            raise ValueError(f"Expected a local directory: {path}")
    if old.exists() and new.exists():
        raise ValueError(f"Both {old} and {new} exist. No files were merged.")
    return old if old.exists() else new


def destination(clip, kind):
    path = location(clip, kind)
    if path.exists():
        raise ValueError(f"Refusing to overwrite {path}")
    path.parent.mkdir(exist_ok=True)
    return path


def publish(stage, clip, identity, split):
    """Publish the complete, verified directory in one rename on the same filesystem."""
    dest = destination(clip, "raw")
    data = validate(stage, identity, split)
    stage.rename(dest)
    return data
