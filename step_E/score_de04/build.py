"""Materialise separate DE04 host and code-only containers from attested DE03 files."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

R, T, G, ORIG = [Path(os.environ[v]) for v in ("R", "T", "G", "ORIG")]
Q = R / "step_E/score_de04"
V = "step_E/online_de03/"
HOST = T / "host"
PATCH = json.loads((Q / "overlay.json").read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None


def manifest(root):
    return {
        str(p.relative_to(root)): sha(p) for p in sorted(root.rglob("*")) if p.is_file()
    }


def source(name):
    if name.startswith("step_E/"):
        return Q / "runtime" / name[7:]
    return R / "step_C/score_v2" / Path(name).name


def copy(a, b):
    b.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(a, b)


def overlay(dst):
    for name in PATCH:
        copy(source(name), dst / name)
    for rel in ["step_B/online_de04/pure.py", "step_D/online_de04/protocol.py"]:
        copy(R / rel, dst / rel)


def compile_runtime(group):
    base = ORIG / "analysis"
    src = base / ("bundle" + group)
    dst = T / src.name
    before = json.loads((base / f"log/container_{group}.json").read_text())["bundle"]
    if manifest(src) != before:
        raise ValueError("DE03 manifest " + group)
    for name, row in PATCH.items():
        if before.get(name) != row["before"]:
            raise ValueError(name)
        if (
            name not in [V + "live.py", "step_E/st_e02/planner.py"]
            and sha(source(name)) != row["after"]
        ):
            raise ValueError("unverified patch " + name)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("*.so"))
    overlay(dst)
    for cpp, so in [("span.cpp", "span.so"), ("step_E/st_e02/kernel.cpp", "e02.so")]:
        subprocess.run(
            ["g++", "-std=c++17", "-O3", "-fPIC", "-shared", dst / cpp, "-o", dst / so],
            check=True,
        )
        if group == "D":
            copy(dst / so, T / so)
        elif sha(dst / so) != sha(T / so):
            raise ValueError("different builds")
    print(group, "DE03 verified, DE04 built", len(manifest(dst)))


def edit(path, changes):
    value = path.read_text()
    for old, new in changes:
        if value.count(old) != 1:
            raise ValueError((path, old))
        value = value.replace(old, new)
    path.write_text(value)


def host():
    for name in ("step_B", "step_C", "step_D", "step_E"):
        shutil.copytree(
            R / name,
            HOST / name,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns(
                "*.so", "__pycache__", "score_de04", "score_v2"
            ),
        )
    overlay(HOST)
    v = HOST / V
    common = "from step_D.online_de04.protocol import MODE, ORDER"
    edit(
        v / "batch.py",
        [
            (
                'ORDER = tuple(g + "-" + r for g in "ED" for r in ("S2", "S4", "S5", "S1c", "S3"))',
                "from step_D.online_de04.protocol import ORDER",
            )
        ],
    )
    edit(
        v / "launch.py",
        [
            ('ORDER = [g + "-" + r for g in "ED" for r in RUNS]', common),
            (
                'mode, r = label.split("-")',
                'group, r = label.split("-")\n    mode = MODE[group]',
            ),
            (
                "def overlay(job, settings, mode, clock):",
                "def overlay(job, settings, mode, clock, group):",
            ),
            (
                "    overlay(job, settings, mode, clock)",
                "    overlay(job, settings, mode, clock, group)",
            ),
            ('"DE03_MODE=" + mode,', '"DE03_MODE=" + mode, "DE04_GROUP=" + group,'),
            (
                'settings["mode"] = mode',
                'settings.update(mode=mode, group=group, score_version="S_v2")',
            ),
            ('print("DE03", label', 'print("DE04", label'),
        ],
    )
    edit(
        v / "bundle.py",
        [
            (
                'hashes = stage(mode, ext.parent / "core", ext)',
                'hashes = {str(p.relative_to(ext)): digest(p) for p in sorted(ext.rglob("*")) if p.is_file()}',
            ),
            ('"DE03_MODE=" + mode,', '"DE03_MODE=" + mode, "DE04_GROUP=" + mode,'),
        ],
    )
    if (Q / "adapt.py").exists():
        from adapt import adapt

        adapt(v, edit)
    (G / "host_sources.json").write_text(json.dumps(manifest(HOST), indent=2))


if __name__ == "__main__":
    if sys.argv[1] == "new":
        for group in "DE":
            compile_runtime(group)
    elif sys.argv[1] != "host":
        raise ValueError("new or host")
    host()
