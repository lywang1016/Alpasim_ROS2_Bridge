import csv
from pathlib import Path
import json
import sys
import zipfile

import pytest
from conftest import ROOT, load, catalog, SCENE_A, SCENE_B, ART_A, ART_B


def write_csv(path, rows):
    keys = list(rows[0])
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def test_generator_rejects_suite_uuid_resolving_to_another_scene(tmp_path):
    scenes = tmp_path / "scenes.csv"
    suites = tmp_path / "suites.csv"
    write_csv(scenes, [dict(uuid=ART_A, scene_id=SCENE_B)])
    write_csv(suites, [dict(test_suite_id="public_2604", scene_id=SCENE_A, uuid=ART_A)])
    source = catalog.Source("latest", "2604", "public_2604", 1, suites, scenes)
    with pytest.raises(ValueError, match="resolves to artifact scene"):
        catalog.load(source)


def test_preflight_checks_asset_and_catalog_and_retains_optional_static(
    tmp_path, monkeypatch
):
    helper = load(
        "capture_preflight", ROOT / "scripts/prepare_static_occupancy_candidate.py"
    )
    scenes = tmp_path / "scenes.csv"
    write_csv(
        scenes,
        [
            dict(
                uuid=ART_A,
                scene_id=SCENE_A,
                hf_revision="release",
                usdz_url="source.usdz",
            )
        ],
    )
    asset = tmp_path / "download.usdz"

    def make_asset(scene, artifact):
        with zipfile.ZipFile(asset, "w") as z:
            z.writestr("metadata.yaml", f"scene_id: {scene}\nuuid: {artifact}\n")

    make_asset(SCENE_A, ART_A)
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        return str(asset)

    monkeypatch.setattr(helper, "hf_hub_download", download)
    argv = [
        "helper",
        "--catalog",
        str(scenes),
        "--scene-id",
        SCENE_A,
        "--uuid",
        ART_A,
        "--scene-cache",
        str(tmp_path / "cache"),
        "--candidate-catalog",
        str(tmp_path / "selected.csv"),
        "--result-json",
        str(tmp_path / "result.json"),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    assert helper.main() == 0
    report = json.loads((tmp_path / "result.json").read_text())
    assert report["scene_id"] == SCENE_A and report["uuid"] == ART_A
    assert report["supports_static_occupancy"] is False
    assert calls[0]["cache_dir"] == tmp_path / "cache/hf-cache"
    assert (tmp_path / "cache/all-usdzs" / f"{ART_A}.usdz").is_file()
    make_asset(SCENE_B, ART_A)
    with pytest.raises(ValueError, match="metadata scene_id"):
        helper.main()
    make_asset(SCENE_A, ART_B)
    with pytest.raises(ValueError, match="metadata UUID"):
        helper.main()
    argv[argv.index("--scene-id") + 1] = SCENE_B
    with pytest.raises(ValueError, match="not requested scene"):
        helper.main()
