"""Build a code-only import tree. Offline audits and recorded-world classes stay on host."""

import json
import os
import shutil
import subprocess
from pathlib import Path

from a_pilot.common import digest, require

ROOT = Path(__file__).resolve().parents[2]


def build(dst):
    src = ROOT / "step_C/offline_c01"
    for rel, files in {
        "step_B/cv_b01": "__init__ cv planner",
        "step_B/online_b02": "__init__ binding session live",
        "step_C/online_c02": "__init__ clock world bridge navigation",
    }.items():
        (dst / rel).mkdir(parents=True)
        for name in files.split():
            path = Path(rel) / (name + ".py")
            text = (ROOT / path).read_text()
            if name == "world":
                text = (
                    text[: text.index("@dataclass(frozen=True)\nclass Actor:")]
                    + text[
                        text.index("@dataclass(frozen=True)\nclass RearAxle:") : text.index(
                            "class RecordedWorld:"
                        )
                    ]
                )
            (dst / path).write_text(text)
    for name in ("grid.py", "common.py", "span.cpp"):
        shutil.copy2(src / name, dst / name)
    for name in ("scoring.py", "progress_score.py", "dynamics.py"):
        shutil.copy2(src / "Trajectory_Score_v1" / name, dst / name)
    subprocess.run(
        ["g++", "-std=c++17", "-O3", "-shared", "-fPIC", dst / "span.cpp", "-o", dst / "span.so"],
        check=True,
    )
    return {str(p.relative_to(dst)): digest(p) for p in sorted(dst.rglob("*")) if p.is_file()}


def probe():
    from experiment import IMAGES

    gate = Path(os.environ["G"])
    ext = Path(os.environ["T"]) / "bundle"
    hashes = build(ext)
    env = [
        "PYTHONDONTWRITEBYTECODE=1",
        "UV_NO_SYNC=1",
        "UV_OFFLINE=1",
        "PYTHONPATH=/opt/b02:/repo/src/runtime:/repo/src/utils:/repo/src/grpc",
    ]
    env.extend(k + "=/opt/b02" for k in ("T", "W", "U", "X", "O", "K"))
    code = """import json, shapely, grid, numpy as np
from step_B.online_b02 import live
from step_B.cv_b01.planner import Planner
assert hasattr(shapely,'polygons') and grid.RES==.25
assert len(grid.cells(np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.],[0.,0.]])))==16
print(json.dumps(dict(paths=live.origins(),shapely=shapely.__version__)))"""
    cmd = [
        "docker",
        "run",
        "--rm",
        "--network=none",
        "--pull=never",
        "-v",
        f"{ext}:/opt/b02:ro",
        "-v",
        f"{os.environ['N']}/src:/repo/src:ro",
    ]
    for s in env:
        cmd.extend(["-e", s])
    cmd.extend(
        [
            "--entrypoint",
            "uv",
            IMAGES["base"],
            "run",
            "--offline",
            "--no-sync",
            "python",
            "-c",
            code,
        ]
    )
    result = json.loads(subprocess.check_output(cmd, text=True))
    require(len(result["paths"]) >= 12, "incomplete container imports")
    (gate / "container.json").write_text(json.dumps(dict(bundle=hashes, **result), indent=2))
    print("PASS", len(hashes), result)


if __name__ == "__main__":
    probe()
