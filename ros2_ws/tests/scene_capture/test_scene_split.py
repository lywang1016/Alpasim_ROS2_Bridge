import json
from pathlib import Path

import pytest
from conftest import (
    ci,
    indexer,
    make_identity,
    saved_clip,
    SCENE_A,
    SCENE_B,
    SCENE_C,
    ART_A,
    ART_B,
)


def split_file(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def sample(clip, split, stamp=5_000_000_000):
    return dict(clip_id=clip, anchor_id=f"{clip}_{stamp}", split=split)


def test_join_exports_actual_scene_ids_and_pins_reproducible_test_set(tmp_path):
    saved_clip(tmp_path, "test_clip_001", make_identity(SCENE_A))
    saved_clip(tmp_path, "test_clip_002", make_identity(SCENE_B, ART_B, index=2))
    saved_clip(
        tmp_path,
        "test_clip_003",
        make_identity(SCENE_C, "10000000-0000-4000-8000-000000000003", index=3),
    )
    rows = ci.scan_complete_clips(tmp_path)
    split = split_file(
        tmp_path / "split.jsonl",
        [
            sample("test_clip_001", "train"),
            sample("test_clip_002", "test"),
            sample("test_clip_003", "validation"),
        ],
    )
    outputs, summary = indexer.build_outputs(
        rows, dataset_root=tmp_path, split_manifest=split, test_scene_count=10, seed=42
    )
    assert summary["split_scene_counts"] == dict(train=1, test=1, validation=1)
    assert outputs["test_scene_ids.txt"] == SCENE_B + "\n"
    assert outputs["validation_scene_ids.txt"] == SCENE_C + "\n"
    selected = json.loads(outputs["fixed_test_scenes.json"])
    assert selected["actual_scene_count"] == 1
    assert selected["scenes"][0]["clip_id"] == "test_clip_002"
    assert selected["scenes"][0]["artifact_uuid"] == ART_B
    assert (
        indexer.build_outputs(
            rows,
            dataset_root=tmp_path,
            split_manifest=split,
            test_scene_count=10,
            seed=42,
        )[0]
        == outputs
    )
    dest = tmp_path / "reports"
    indexer.publish_outputs(dest, outputs)
    before = {p.name: p.read_bytes() for p in dest.iterdir()}
    with pytest.raises(FileExistsError):
        indexer.publish_outputs(
            dest, {**outputs, "fixed_test_scene_ids.txt": SCENE_A + "\n"}
        )
    assert {p.name: p.read_bytes() for p in dest.iterdir()} == before


@pytest.mark.parametrize(
    "kind", ["cross_split", "unknown_clip", "old_time", "duplicate_anchor"]
)
def test_split_from_wrong_collection_or_leaking_split_rejected(tmp_path, kind):
    saved_clip(tmp_path, "test_clip_001", make_identity())
    rows = ci.scan_complete_clips(tmp_path)
    rr = [sample("test_clip_001", "train")]
    if kind == "cross_split":
        rr.append(sample("test_clip_001", "test", 6_000_000_000))
    if kind == "unknown_clip":
        rr.append(sample("test_clip_999", "test"))
    if kind == "old_time":
        rr = [sample("test_clip_001", "test", 999_000_000_000)]
    if kind == "duplicate_anchor":
        rr.append(rr[0])
    path = split_file(tmp_path / "split.jsonl", rr)
    with pytest.raises(ValueError):
        indexer.join_split(rows, path)
