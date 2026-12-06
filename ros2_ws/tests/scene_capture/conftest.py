from pathlib import Path
import importlib.util
import json
import sys
import time
import uuid

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/alpasim_dataset_tools"))
from alpasim_dataset_tools import capture_identity as ci

SCENE_A = "clipgt-00000000-0000-4000-8000-000000000001"
SCENE_B = "clipgt-00000000-0000-4000-8000-000000000002"
SCENE_C = "clipgt-00000000-0000-4000-8000-000000000003"
ART_A = "10000000-0000-4000-8000-000000000001"
ART_B = "10000000-0000-4000-8000-000000000002"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


batch = load(
    "scene_capture_batch", ROOT / "scripts/run_gt_dataset_streaming_static_occupancy.py"
)
indexer = load("scene_capture_index", ROOT / "scripts/capture_scene_index.py")
catalog = load(
    "scene_capture_catalog",
    ROOT / "scripts/generate_static_occupancy_scene_candidates.py",
)


def make_identity(
    scene=SCENE_A, artifact=ART_A, instance=None, release="2604", index=1
):
    row = dict(
        scene_id=scene,
        uuid=artifact,
        release=release,
        source_name="test_source",
        source_suite_id="public_" + release,
        scene_index=str(index),
        candidate_rank="1",
        scenes_csv="sim_scenes_latest.csv",
    )
    return ci.make_context(
        row,
        {
            "scene_id": scene,
            "uuid": artifact,
            "repo_id": "nvidia/data",
            "revision": "release",
            "filename": "scene.usdz",
        },
        instance or str(uuid.uuid4()),
    )


def saved_clip(root, name, identity):
    clip = Path(root) / name
    clip.mkdir(parents=True)
    ci.atomic_json(
        clip / "scene_identity.json",
        {**identity, "state": "complete", "scene_verified": True, "clip_id": name},
    )
    ci.atomic_json(
        clip / "metadata.json", {**ci.source_fields(identity), "status": "complete"}
    )
    ci.atomic_json(
        clip / "validation.json",
        dict(
            valid=True,
            map_scene_id=identity["scene_id"],
            first_sim_time_ns=1_000_000_000,
            last_sim_time_ns=20_000_000_000,
        ),
    )
    return clip


def ready(root, instance=None, status="ready"):
    identity = instance or str(uuid.uuid4())
    ci.atomic_json(
        ci.control_dir(root) / "recorder_ready.json",
        dict(
            identity_format=ci.FORMAT,
            output_root=str(Path(root).resolve()),
            recorder_instance=identity,
            status=status,
            require_scene_identity=True,
            heartbeat_unix=time.time(),
        ),
    )
    return identity


def pytest_addoption(parser):
    parser.addoption(
        "--alpasim-config-dir",
        default=str(ROOT.parent / "alpasim/src/wizard/configs"),
        help="Path to the AlpaSim wizard configs for the real Hydra composition regression",
    )
    parser.addoption(
        "--annotation-tools-root",
        default=str(ROOT.parent / "alpamayo_like_dataset/dataset_tools"),
        help="Existing annotation tool root for the raw-reader compatibility regression",
    )
