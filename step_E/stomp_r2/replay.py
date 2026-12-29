"""Frozen, reproducible experiment schedule. No historical outcome is a search input."""

import gzip
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..stomp_e01.layers import Scene, library
from ..stomp_e01.replay import prepare_cache, rows, table, verify
from ..stomp_e01.search import seed_for
from .prepare import rebuild, sha
from .solve import Config, optimize

CONFIGS = {
    "seen": Config(near=None, protect=False, repair=False),
    "near": Config(protect=False, repair=False),
    "guard": Config(repair=False),
    "r8": Config(),
    "r16": Config(16),
    "r32": Config(32),
    "h1": Config(near=1.0, repair=False),
    "h15": Config(near=1.5, repair=False),
}


def matrix(mode, roster, chosen):
    for r in roster:
        i = int(r["step"])
        s5 = r["label"].endswith("S5")
        key = s5 and (i in (range(36, 42) if r["label"][0] == "B" else range(42, 46)))
        if mode == "stress":
            if s5 and 35 <= i <= 54:
                for rep in range(5):
                    yield r, chosen, rep
            continue
        if mode in ("pilot", "ablate", "knots"):
            if not s5 or (mode != "ablate" and not key):
                continue
            cfg = {
                "pilot": ["r8"],
                "ablate": ["seen", "near", "guard", "r8", "r16", "r32"],
                "knots": ["h1", "h15"],
            }[mode]
            seeds = range(5 if key and mode != "pilot" else 1)
        else:
            if mode == "smoke" and r["smoke"] != "1":
                continue
            if mode == "extra" and not s5:
                continue
            cfg = [chosen]
            seeds = range(1, 5) if mode == "extra" else [0]
        for rep in seeds:
            for c in cfg:
                yield r, c, rep


@lru_cache(5)
def loadmap(run):
    return prepare_cache(Path(os.environ["BASE"]), "B", run)[0]


def loadcase(root, row):
    src = root / "snapshots" / (row["name"] + ".npz")
    verify(src, row["source"])
    with np.load(src) as f:
        z = dict(f)
    fit, fix = rebuild(z["xyz"], z["rot"])
    p = fit[0]
    v, i = np.unique(p.at, return_index=True)
    env = Scene(
        loadmap(row["label"][2:]),
        z["rig"],
        z["dims"],
        z["offset"],
        z["actors"],
        z["sizes"],
        parent_u=v,
        rear_z=np.r_[0.0, z["xyz"][:, 2]][i],
    )
    return z, fit, env


def solve(task):
    root, dest, r, c, rep = task
    name = r["name"] + "-" + c + "-s" + str(rep)
    start = time.perf_counter()
    z, fit, env = loadcase(root, r)
    t = time.perf_counter()
    seed = seed_for(r["label"][2:], int(r["step"]), rep)
    rec, path, o, l = optimize(fit, z, env, seed, CONFIGS[c])
    rec.update(name=name, input_sha=r["source"])
    text = json.dumps(rec, allow_nan=False, separators=(",", ":")).encode()
    trace = dest / "trials" / (name + ".json.gz")
    file = dest / "paths" / (name + ".npz")
    with trace.open("xb") as f:
        f.write(gzip.compress(text, compresslevel=2, mtime=0))
    with file.open("xb") as f:
        np.savez_compressed(
            f,
            **vars(path),
            at=fit[0].at,
            road=l.grid_m,
            gap=l.gap_m,
            valid=l.valid & o.valid,
            suspect=l.suspect_outside,
            obs=o.grid_m,
            obs_gap=o.gap_m,
        )
    a = rec["all_trials"]
    i = rec["selected"]
    v = rec["feasible"]
    winner = a[i] if i >= 0 else rec["raw"]
    out = {
        k: r[k]
        for k in (
            "name",
            "label",
            "step",
            "session",
            "sent",
            "t0_us",
            "sha256",
            "obs_sha",
            "smoke",
            "fit_fix",
        )
    }
    return dict(
        out,
        artifact=name,
        replicate=rep,
        variant=c,
        seed=seed,
        output_kind="original" if i < 0 else ("zero" if not i else "optimized"),
        selected=i,
        chosen_kind=winner.get("kind", "raw"),
        best_J=a[rec["lowest"]]["J"],
        best_feasible=a[v]["J"] if v is not None else "",
        feasible_id=v,
        lowest_id=rec["lowest"],
        diff_J=winner["J"] - a[rec["lowest"]]["J"],
        last_J=a[rec["current"]]["J"],
        zero_J=a[0]["J"],
        margin_hit=int((l.grid_m[1:] <= 0.5).any()),
        max_offset=abs(path.offset).max(),
        parent_arc=path.u[-1],
        new_arc=path.s[-1],
        end_shift=abs(path.offset[-1]),
        endpoint_err=np.linalg.norm(path.rear[-1] - z["xyz"][-1, :2]),
        kmax=abs(path.kappa).max(),
        load_ms=(t - start) * 1000,
        total_ms=(time.perf_counter() - start) * 1000,
        path_sha=sha(file),
        trace_sha=sha(trace),
        **winner,
        **{
            k: rec[k]
            for k in (
                "config_id",
                "trials",
                "repair",
                "valid",
                "search_ms",
                "guard_ms",
                "final_ms",
                "solve_ms",
            )
        },
    )


def run(mode, dest, chosen, workers):
    root = Path(os.environ["Z"])
    dest.mkdir(exist_ok=False)
    for k in ["trials", "paths"]:
        (dest / k).mkdir()
    tasks = list(matrix(mode, rows(root / "roster.csv"), chosen))
    before = time.perf_counter()
    library()
    print(
        "compile", time.perf_counter() - before, "jobs", len(tasks), "workers", workers, flush=True
    )
    out = []
    with ProcessPoolExecutor(max_workers=workers) as pool, (dest / "results.jsonl").open("x") as f:
        for row in pool.map(solve, [(root, dest, *a) for a in tasks]):
            out.append(row)
            f.write(json.dumps(row, allow_nan=False) + "\n")
            f.flush()
            if len(out) % 100 == 0:
                print(len(out), round(time.perf_counter() - before, 2), flush=True)
    table(dest / "runs.csv", out)
    (dest / "SEALED").write_text(sha(dest / "runs.csv"))
    print("SEALED", len(out), time.perf_counter() - before)


if __name__ == "__main__":
    run(sys.argv[1], Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
