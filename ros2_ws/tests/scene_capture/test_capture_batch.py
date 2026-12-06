import csv
import json
from pathlib import Path
import subprocess
import sys

import pytest
from conftest import (
    ci,
    batch,
    make_identity,
    saved_clip,
    ready,
    ROOT,
    SCENE_A,
    SCENE_B,
    ART_A,
    ART_B,
)


def candidates(path, rows):
    keys = [
        "scene_index",
        "candidate_rank",
        "candidate_count",
        "scene_id",
        "uuid",
        "release",
        "source_name",
        "source_suite_id",
        "scenes_csv",
    ]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def row(artifact=ART_A, release="2601", rank=1, scene=SCENE_A, index=1):
    return dict(
        scene_index=index,
        candidate_rank=rank,
        candidate_count=2,
        scene_id=scene,
        uuid=artifact,
        release=release,
        source_name="test",
        source_suite_id="public_" + release,
        scenes_csv="sim_scenes.csv",
    )


def args_for(tmp_path):
    repo = tmp_path / "another machine/alpasim"
    (repo / "src/wizard").mkdir(parents=True)
    (repo / "data/scenes").mkdir(parents=True)
    (repo / "data/scenes/sim_scenes.csv").write_text("unused in fake downloader")
    manifest = repo / "data/scenes/static_occupancy_scene_candidates.csv"
    candidates(manifest, [row(), row(ART_B, "2604", 2)])
    args = batch.parse_args(
        [
            "1",
            "1",
            "--alpasim-root",
            str(repo),
            "--output-root",
            str(tmp_path / "data root"),
            "--work-root",
            str(tmp_path / "temporary work"),
            "--recorder-timeout-s",
            "0.25",
        ]
    )
    ready(args.output_root)
    return args


def fake_prepare(command):
    output = Path(command[command.index("--result-json") + 1])
    artifact = command[command.index("--uuid") + 1]
    scene = command[command.index("--scene-id") + 1]
    ci.atomic_json(
        output,
        dict(
            scene_id=scene,
            uuid=artifact,
            repo_id="nvidia/data",
            revision="v1",
            filename="source.usdz",
        ),
    )
    Path(command[command.index("--candidate-catalog") + 1]).write_text(
        "selected artifact catalog"
    )


def finish_fake_recording(args):
    identity = ci.read_json(ci.active_path(args.output_root))
    assert ci.batch_is_running(args.output_root)
    assert (
        ci.read_active_identity(args.output_root, identity["recorder_instance"])
        == identity
    )
    saved_clip(args.output_root, "test_clip_001", identity)
    ci.write_receipt(args.output_root, identity, "complete", clip_id="test_clip_001")


def test_timeout_fallback_writes_exact_selected_identity_and_resume_skips(tmp_path):
    args = args_for(tmp_path)
    calls = []

    def runner(command, **kwargs):
        calls.append(command)
        assert str(args.alpasim_root) in str(kwargs["cwd"])
        if "--result-json" in command:
            if command[command.index("--uuid") + 1] == ART_A:
                return 124
            fake_prepare(command)
            return 0
        assert kwargs["env"]["ALPASIM_STATIC_OCCUPANCY_ENABLED"] == "1"
        assert "NUREC_DATA_ROOT" not in kwargs["env"]
        finish_fake_recording(args)
        return 0

    assert batch.collect(args, runner=runner) == 0
    assert len(calls) == 3
    source = ci.read_json(args.output_root / "test_clip_001/scene_identity.json")
    assert source["artifact_uuid"] == ART_B and source["release"] == "2604"
    assert ci.read_json(ci.active_path(args.output_root))["state"] == "closed"

    def should_not_run(*args, **kwargs):
        raise AssertionError("Duplicate download/simulation")

    assert batch.collect(args, runner=should_not_run) == 0
    with args.report.open() as stream:
        rr = list(csv.DictReader(stream))
    assert [r["status"] for r in rr] == ["success", "skipped_existing"]
    assert rr[0]["clip_id"] == "test_clip_001"


def test_simulation_failure_does_not_fall_back_to_other_artifacts(tmp_path):
    args = args_for(tmp_path)
    calls = []

    def runner(command, **kwargs):
        calls.append(command)
        if "--result-json" in command:
            fake_prepare(command)
            return 0
        return 3

    assert batch.collect(args, runner=runner) == 1
    assert len(calls) == 2
    assert ci.read_json(ci.active_path(args.output_root))["state"] == "closed"
    assert not (args.output_root / "test_clip_001").exists()


def test_successful_wizard_without_saved_clip_is_not_counted_success(tmp_path):
    args = args_for(tmp_path)

    def runner(command, **kwargs):
        if "--result-json" in command:
            fake_prepare(command)
        return 0

    assert batch.collect(args, runner=runner) == 1
    with args.report.open() as stream:
        rr = list(csv.DictReader(stream))
    assert rr[-1]["status"] == "failed"
    assert "No finalized recording" in rr[-1]["details"]


def test_shell_wrapper_dry_run_ignores_old_path_environment(tmp_path, monkeypatch):
    args = args_for(tmp_path)
    monkeypatch.setenv("ALPASIM_ROOT", "/definitely/wrong")
    monkeypatch.setenv("NUREC_DATA_ROOT", "/also/wrong")
    result = subprocess.run(
        [
            "bash",
            str(ROOT / "scripts/run_gt_dataset_streaming_static_occupancy.sh"),
            "1",
            "1",
            "--alpasim-root",
            str(args.alpasim_root),
            "--output-root",
            str(args.output_root),
            "--dry-run",
        ],
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["scene_count"] == 1
    assert report["output_root"] == str(args.output_root)
    assert not (args.output_root / "test_clip_001").exists()


def test_manifest_rejects_conflicting_scene_and_uuid_identities(tmp_path):
    path = tmp_path / "candidates.csv"
    candidates(path, [row(), row(ART_A, "2604", 2, SCENE_B, 2)])
    with pytest.raises(ValueError, match="multiple logical scenes"):
        batch.load_candidates(path, 1, 2)
    candidates(path, [row(), row(ART_B, "2604", 2, SCENE_B, 1)])
    with pytest.raises(ValueError, match="two scenes"):
        batch.load_candidates(path, 1, 2)


def test_legacy_absolute_catalog_paths_relocate_without_environment(tmp_path):
    args = args_for(tmp_path)
    value = row()
    value["scenes_csv"] = "/home/somebody/old-checkout/data/scenes/sim_scenes.csv"
    assert (
        batch.resolve_catalog(value, args.alpasim_root, args.candidate_manifest)
        == args.alpasim_root / "data/scenes/sim_scenes.csv"
    )


def test_download_timeout_stops_the_owned_child_process(tmp_path):
    # Exercise the real process-group timeout, without uv, downloads or a GPU.
    result = batch.run_child(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        cwd=tmp_path,
        timeout=0.05,
    )
    assert result == 124
