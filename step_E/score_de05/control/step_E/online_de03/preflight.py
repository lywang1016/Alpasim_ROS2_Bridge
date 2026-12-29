"""Reconcile actual B/C seeds and clock boundaries before creating any driver."""

import csv
import json
import os
from hashlib import file_digest
from pathlib import Path


def prepare():
    root = Path(os.environ["G"]) / "history"
    root.mkdir(exist_ok=True)
    with (Path(os.environ["KIT"]) / "protocol/scenes.csv").open() as f:
        sessions = list(csv.DictReader(f))
    assert [s["run"] for s in sessions] == ["S2", "S4", "S5", "S1c", "S3"]
    by_name = {s["run"]: s for s in sessions}
    sessions = [by_name[name] for name in ("S5", "S4", "S2")]
    for scene in sessions:
        run = scene["run"]
        for group in "BC":
            base = Path(os.environ[group + "P"]) / "runs" / (group + "-" + run)
            (seal,) = base.glob("*/finished.json")
            req = json.loads((seal.parent / "request.json").read_text())
            assert str(req["seed"]) == scene["actual_seed"] != "0"
            clock = req["clock"]
            for k, v in scene.items():
                if k != "actual_seed" and not (
                    k == "clip" and group == "B" and k not in clock
                ):
                    assert str(clock[k]) == v, (group, k, v, clock[k])
        for group in "BCDE":
            label = group + "-" + run
            base = Path(os.environ["PRE"]) / "runs" / label
            (seal,) = base.glob("*/finished.json")
            old = json.loads((seal.parent / "request.json").read_text())
            assert old["clock"] == clock and old["label"] == label
            assert str(old["seed"]) == scene["actual_seed"]
        with (Path(os.environ["U"]) / scene["scene"]).open("rb") as data:
            assert file_digest(data, "sha256").hexdigest() == clock["asset_sha"]
        (root / (run + ".json")).write_text(json.dumps(clock, indent=2))
        print("PASS", run, scene["actual_seed"], clock["asset_sha"], flush=True)
    (root / "scenes.json").write_text(
        json.dumps({s["run"]: s for s in sessions}, indent=2)
    )


if __name__ == "__main__":
    prepare()
