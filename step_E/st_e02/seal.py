"""Check pilot decisions, freeze one version, then seal completed batches."""

import json
import os
import sys
from pathlib import Path

from ..stomp_e01.replay import check, rows, table
from ..stomp_r2.prepare import sha

D = Path(os.environ["D"])
B = Path(__file__).resolve().parent
V = D / "validation"
FILES = [
    "__init__.py",
    "geometry.py",
    "search.py",
    "kernel.cpp",
    "planner.py",
    "replay.py",
    "bind.py",
    "isolation.py",
    "test_search.py",
]


def read(folder):
    return json.loads((folder / "record.json").read_text())


def check_equal(a, b):
    x, y = read(a), read(b)
    check(
        x["candidates"] == y["candidates"]
        and x["results"] == y["results"]
        and sha(a / "plans.npz") == sha(b / "plans.npz"),
        a.name,
    )
    return x["candidates"]


def freeze():
    out = []
    for b in "ED":
        base = D / "pilot" / b
        for folder in sorted(base.glob("*-r8-*")):
            serial = D / "serial" / b / folder.name
            sig = check_equal(folder, D / "dev2" / b / folder.name)
            if serial.exists():
                check_equal(folder, serial)
            a = read(folder)
            r = a["results"]
            check(r["OUT"] and r["OUT"]["eligible"] and r["T"], folder.name)
            out.append(
                dict(
                    artifact=folder.name,
                    serial=int(serial.exists()),
                    candidates=sig,
                    plan_hash=r["OUT"]["plan_hash"],
                    source=r["OUT"]["source"],
                    T=r["T"]["source"],
                    G_F=r["G"]["F"],
                    T_F=r["T"]["F"],
                    elapsed_ms=a["times"]["compute"],
                )
            )
    check(
        len(out) == 174
        and sum(r["serial"] for r in out) == 46
        and sum(1 - r["G_F"] for r in out) == 4,
        "pilot size",
    )
    table(V / "pilot.csv", out)
    files = (
        [B / k for k in FILES]
        + [D / "e02.so"]
        + sorted(f for f in (V / "feed").rglob("*") if f.is_file())
    )
    table(
        V / "freeze.csv",
        [
            dict(file=f.name if f.parent == B else str(f.relative_to(D)), sha256=sha(f))
            for f in files
        ],
    )
    print("PASS", len(out), len(files), sha(V / "freeze.csv"), flush=True)


def lock():
    for r in rows(V / "freeze.csv"):
        f = r["file"]
        check(sha(B / f if f in FILES else D / f) == r["sha256"], f)
    final = D / "final"
    frozen = []
    for b in ["E", "D", "Ex", "Dx"]:
        jobs = [
            r
            for r in rows(V / "feed" / b[0] / "paths.csv")
            if (r["replicate"] != "0") == (len(b) > 1)
        ]
        check(len(jobs) == (448 if len(b) > 1 else 560), b)
        out = final / b
        for job in jobs:
            folder = out / job["artifact"]
            rec = read(folder)
            check(rec["input"] == job, job["artifact"])
            if (D / "pilot" / b / folder.name).exists():
                check_equal(folder, D / "pilot" / b / folder.name)
            for f in sorted(folder.iterdir()):
                frozen.append(
                    dict(
                        file=str(f.relative_to(final)),
                        bytes=f.stat().st_size,
                        sha256=sha(f),
                    )
                )
        print("SEALED", b, len(jobs), flush=True)
        frozen.append(
            dict(
                file=b + "/config.json",
                bytes=(out / "config.json").stat().st_size,
                sha256=sha(out / "config.json"),
            )
        )
    table(final / "manifest.csv", frozen)
    sig = sha(final / "manifest.csv")
    (final / "SEALED").write_text(sig)
    print("SEALED", len(frozen), sig)


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        freeze()
    elif sys.argv[1] == "seal":
        lock()
    else:
        raise ValueError("expected freeze or seal")
