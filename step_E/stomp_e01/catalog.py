"""Index immutable local evidence on the data volume, without packaging large raw inputs."""

import json
import os
import platform
import subprocess
import sys
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import yaml
from a_pilot.native import layout

from .precheck import sha
from .replay import check, rows, table


def catalog():
    root, stage, work = [Path(os.environ[k]) for k in ("P", "O", "Z")]
    records = []
    for part in ("check", "smoke", "full", "sensitivity", "analysis"):
        for f in sorted((root / part).rglob("*")):
            if f.is_file():
                digest = sha(f)
                if part == "analysis" and not work.samefile(root / part):
                    check(digest == sha(work / f.relative_to(root / part)), str(f))
                records.append(
                    {
                        "relative": f.relative_to(root),
                        "path": f,
                        "size": f.stat().st_size,
                        "sha256": digest,
                    }
                )
    summary = Counter(str(r["relative"].parent) for r in records)
    for part, n in [("full", 1119), ("sensitivity", 896)]:
        check(
            summary[part + "/paths"] == summary["analysis/audit_" + part + "/paths"] == n,
            "data copies",
        )
    check(
        summary["smoke/paths"] == 46 and summary["analysis/audit_refine/paths"] == 27,
        "extra copies",
    )
    table(stage / "local_files.csv", records)
    print(len(records), "artifacts", sum(r["size"] for r in records), "bytes")
    details = []
    for row in rows(work / "input/sessions.csv"):
        p = Path(row["job"])
        config = layout(p / "native")["config"]
        v = yaml.safe_load(config.read_text())["vehicle"]
        data = json.loads((p / "live/start.json").read_text())
        details.append(
            dict(
                label=row["label"],
                session=row["session"],
                raw_config=config,
                config_sha=sha(config),
                size=data["size"],
                offset=data["offset"],
                **v,
            )
        )
    table(stage / "evidence/vehicle.csv", details)
    print("vehicles", len(details))
    official = Path(os.environ["N"])
    modules = ["numpy", "scipy", "shapely", "matplotlib", "polars", "PyYAML", "protobuf"]
    settings = {
        "interpreter": sys.executable,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "library": {k: version(k) for k in modules},
        "compiler": subprocess.check_output(["g++", "--version"], text=True).splitlines()[0],
        "variables": {
            k: os.environ[k]
            for k in (
                "W",
                "BASE",
                "U",
                "N",
                "R",
                "P",
                "F",
                "BP",
                "CP",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OMP_NUM_THREADS",
            )
        },
        "code": {
            str(p): sha(p)
            for p in [
                official / "src/eval/src/eval/data.py",
                official / "src/eval/src/eval/scorers/candidate_trajectory.py",
            ]
        },
        "source_versions": {
            k: subprocess.check_output(
                ["git", "-C", os.environ[k], "rev-parse", "HEAD"], text=True
            ).strip()
            for k in ["N", "R"]
        },
        "task_sha": sha(Path(os.environ["ZIP"])),
    }
    (stage / "environment.json").write_text(json.dumps(settings, indent=2) + "\n")


if __name__ == "__main__":
    catalog()
