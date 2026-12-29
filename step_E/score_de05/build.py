"""Stage only the files in sealed DE04 manifests, then apply DE05 sources."""

from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess

PA, T, R, G, Q = [Path(os.environ[k]) for k in ("PA", "T", "R", "G", "Q")]


def hashes(root):
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def stage(name):
    host = name == "host"
    prev = PA / name
    dst = T / name
    old = json.loads(
        (
            PA / "log" / ("host_sources.json" if host else f"container_{name[-1]}.json")
        ).read_text()
    )
    expected = old if host else old["bundle"]
    assert hashes(prev) == expected, name
    dst.mkdir()
    for rel in expected:
        if rel.endswith(".so") or rel == "step_D/online_de04/protocol.py":
            continue
        assert (
            rel.endswith(
                (
                    ".py",
                    ".sh",
                    ".cpp",
                    ".md",
                    ".h",
                    ".json",
                    ".txt",
                    ".yaml",
                    ".toml",
                    ".csv",
                    ".yml",
                    ".ini",
                    ".hpp",
                )
            )
            or host
        ), rel
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(prev / rel, dst / rel)
    for part in ["runtime", "control"] if host else ["runtime"]:
        for rel in hashes(Q / part):
            assert rel in expected and not rel.endswith(".pyc"), rel
            shutil.copyfile(Q / part / rel, dst / rel)
    if host:
        from step_C.score_de05.host_ledger import install

        install(dst)
    shutil.copyfile(R / "step_C/score_de05/scoring.py", dst / "scoring.py")
    (dst / "step_D/online_de05").mkdir(parents=True)
    shutil.copyfile(
        R / "step_D/online_de05/protocol.py", dst / "step_D/online_de05/protocol.py"
    )
    if not host:
        for src, lib in (
            ("span.cpp", "span.so"),
            ("step_E/st_e02/kernel.cpp", "e02.so"),
        ):
            cmd = ["g++", "-std=c++17", "-O3", "-fPIC", "-shared", src, "-o", lib]
            print(name, *cmd, flush=True)
            subprocess.run(cmd, cwd=dst, check=True)
            if name == "bundleD":
                shutil.copyfile(dst / lib, T / lib)
            assert (T / lib).read_bytes() == (dst / lib).read_bytes()
        syms = subprocess.check_output(["nm", "-D", dst / "e02.so"], text=True)
        assert "solve_de05" in syms and "solve_v2" not in syms
        assert not any("fixture" in r or "verify" in r for r in hashes(dst))
    actual = hashes(dst)
    file = "host_sources.json" if host else name + "_sources.json"
    (G / file).write_text(json.dumps(actual, indent=2))
    changed = sorted(
        k for k in set(expected) | set(actual) if actual.get(k) != expected.get(k)
    )
    print(
        name,
        "previous_verified",
        len(expected),
        "staged",
        len(actual),
        "delta",
        changed,
        flush=True,
    )
    return actual


if __name__ == "__main__":
    host = stage("host")
    for mode in "DE":
        digest = stage("bundle" + mode)
        for file in hashes(Q / "runtime") | {
            "scoring.py": None,
            "step_D/online_de05/protocol.py": None,
        }:
            assert digest[file] == host[file], file
