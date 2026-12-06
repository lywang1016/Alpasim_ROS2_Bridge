import csv
import json
from pathlib import Path
import time
import uuid

import pytest
from conftest import (
    ci,
    make_identity,
    saved_clip,
    ready,
    SCENE_A,
    SCENE_B,
    ART_A,
    ART_B,
)


def test_scene_and_artifact_ids_are_separate_and_catalog_mismatch_rejected():
    a = make_identity()
    assert ci.scene_uuid(a["scene_id"]) == SCENE_A[7:]
    assert a["artifact_uuid"] == ART_A
    assert ci.scene_uuid(a["scene_id"]) != a["artifact_uuid"]
    with pytest.raises(ValueError, match="does not match"):
        ci.make_context(
            dict(scene_id=SCENE_A, uuid=ART_A),
            dict(scene_id=SCENE_B, uuid=ART_A),
            "instance",
        )
    with pytest.raises(ValueError):
        ci.scene_uuid("test_clip_001")


def test_stale_and_wrong_recorder_context_rejected(tmp_path):
    instance = ready(tmp_path)
    identity = make_identity(instance=instance)
    ci.atomic_json(ci.active_path(tmp_path), identity)
    with pytest.raises(ValueError, match="stale"):
        ci.read_active_identity(tmp_path, instance)
    with ci.ExclusiveLease(ci.control_dir(tmp_path) / "batch.lock"):
        assert ci.read_active_identity(tmp_path, instance)["scene_id"] == SCENE_A
        with pytest.raises(ValueError, match="another recorder"):
            ci.read_active_identity(tmp_path, str(uuid.uuid4()))
        with pytest.raises(RuntimeError, match="Another process"):
            ci.ExclusiveLease(ci.control_dir(tmp_path) / "batch.lock").acquire()
    with ci.ExclusiveLease(ci.control_dir(tmp_path) / "batch.lock"):
        pass


def test_heartbeat_is_checked_before_capture(tmp_path):
    ready(tmp_path)
    assert ci.recorder_ready(tmp_path)["status"] == "ready"
    path = ci.control_dir(tmp_path) / "recorder_ready.json"
    value = ci.read_json(path)
    value["heartbeat_unix"] = time.time() - 20
    ci.atomic_json(path, value)
    with pytest.raises(ValueError, match="stale"):
        ci.recorder_ready(tmp_path)


def test_index_rejects_legacy_clips_mismatches_and_duplicates(tmp_path):
    legacy = tmp_path / "test_clip_001"
    legacy.mkdir()
    with pytest.raises(ValueError, match="no scene_identity"):
        ci.scan_complete_clips(tmp_path)
    legacy.rmdir()
    first = saved_clip(tmp_path, "test_clip_001", make_identity())
    rows = ci.scan_complete_clips(tmp_path)
    path = ci.write_scene_index(tmp_path, rows)
    with path.open(newline="") as stream:
        written = list(csv.DictReader(stream))
    assert written[0]["scene_id"] == SCENE_A
    assert written[0]["artifact_uuid"] == ART_A
    (tmp_path / "test_clip_002.tmp").mkdir()
    assert len(ci.scan_complete_clips(tmp_path)) == 1
    saved_clip(tmp_path, "test_clip_003", make_identity(artifact=ART_B))
    with pytest.raises(ValueError, match="Duplicate logical scene"):
        ci.scan_complete_clips(tmp_path)


def test_wrong_map_cannot_be_recovered_as_a_valid_source(tmp_path):
    path = saved_clip(tmp_path, "test_clip_001", make_identity())
    ci.atomic_json(path / "validation.json", dict(valid=True, map_scene_id=SCENE_B))
    with pytest.raises(ValueError, match="Map/source"):
        ci.scan_complete_clips(tmp_path)


def test_source_identity_uuid_cannot_be_used_as_a_path(tmp_path):
    with pytest.raises(ValueError):
        ci.receipt_path(tmp_path, "../../escape")
