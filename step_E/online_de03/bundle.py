"""Build a code-only import tree. Offline audits and recorded-world classes stay on host."""

import json
import os
import shutil
import subprocess
from pathlib import Path

from a_pilot.common import digest, require

ROOT = Path(__file__).resolve().parents[2]


from step_B.online_b02.bundle import build


def stage(mode, core, dst):
    build(dst)
    (dst / "step_B/online_b02/live.py").unlink()
    shutil.copytree(core / "step_E", dst / "step_E")
    shutil.copy2(core / "e02.so", dst / "e02.so")
    for src in (core / "step_E/online_de03").glob("*.py"):
        shutil.copy2(ROOT / src.relative_to(core), dst / src.relative_to(core))
    shutil.copy2(
        ROOT / "step_E/online_de03/live.py", dst / "step_E/online_de03/live.py"
    )
    if mode == "E":
        for module in ("source", "world"):
            rel = f"step_C/online_c02/{module}.py"
            shutil.copy2(ROOT / rel, dst / rel)
    else:
        for src in (core / "step_D/online_de03").glob("*.py"):
            target = dst / src.relative_to(core)
            target.parent.mkdir(exist_ok=True, parents=True)
            shutil.copy2(ROOT / src.relative_to(core), target)
    return {
        str(p.relative_to(dst)): digest(p)
        for p in sorted(dst.rglob("*"))
        if p.is_file()
    }


def probe(mode):
    from experiment import IMAGES

    gate = Path(os.environ["G"])
    ext = Path(os.environ["T"]) / ("bundle" + mode)
    hashes = stage(mode, ext.parent / "core", ext)
    env = [
        "DE03_MODE=" + mode,
        "PYTHONDONTWRITEBYTECODE=1",
        "UV_NO_SYNC=1",
        "UV_OFFLINE=1",
        "PYTHONPATH=/opt/de03:/repo/src/runtime:/repo/src/utils:/repo/src/grpc",
    ]
    env.extend(k + "=/opt/de03" for k in ("T", "W", "U", "X", "O", "K"))
    code = """import json, shapely, grid, numpy as np
from step_E.online_de03 import live
import os,sys,scipy
if os.environ["DE03_MODE"]=="D":
    from step_D.online_de03.entry import select_d
else:
    from step_C.online_c02.source import Online
lib=live.libraries()
assert len(lib)==3,lib
from step_B.cv_b01.planner import Planner
assert hasattr(shapely,'polygons') and grid.RES==.25
assert len(grid.cells(np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.],[0.,0.]])))==16
print(json.dumps(dict(paths=live.origins(),shapely=shapely.__version__,numpy=np.__version__,scipy=scipy.__version__,python=sys.version,libraries=lib)))"""
    cmd = [
        "docker",
        "run",
        "--rm",
        "--network=none",
        "--pull=never",
        "-v",
        f"{ext}:/opt/de03:ro",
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
    (gate / f"container_{mode}.json").write_text(
        json.dumps(dict(bundle=hashes, **result), indent=2)
    )
    print("PASS", len(hashes), result)


if __name__ == "__main__":
    for mode in "ED":
        probe(mode)
