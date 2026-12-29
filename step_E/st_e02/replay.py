"""Run one branch per clean process. No access to truth-side metrics."""

import json
import os
import resource
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..stomp_e01.layers import library
from ..stomp_e01.replay import rows
from .geometry import map_for, read, require
from .planner import Planner, ms
from .search import CONFIG, LABELS, STATS


def encode(x):
    return json.dumps(
        x, default=lambda val: val.item(), allow_nan=False, sort_keys=True
    )


def solve(pair):
    folder, r, dest = pair
    name = r["name"]
    path = dest / r["artifact"]
    path.mkdir(exist_ok=True)
    log = path / "record.json"
    if log.exists():
        return json.loads(log.read_text())
    try:
        start = time.perf_counter()
        z = read(folder / (name + ".npz"))
        arc = read(folder / "geom" / (r["artifact"] + ".npz"))
        static = map_for(folder / (name.split("-")[1] + ".npz"))
        io = ms(start)
        t = time.perf_counter()
        p = Planner(z, static)
        m = p.run(json.loads(r["c"]), float(r["near"]), arc, r["replicate"] == "0")
        m["times"].update(input=io, compute=ms(t))
        t = time.perf_counter()
        np.savez(path / "plans.npz", **p.arrays)
        m["times"]["save_plans"] = ms(t)
        m["input"] = r
        np.savez(path / "tree.npz", **p.tree)
        (path / "pool.json").write_text(encode(p.pool))
        m["times"]["elapsed"] = ms(start)
        m["rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        temp = path / "partial.json"
        temp.write_text(encode(m))
        temp.replace(log)
        return m
    except Exception:
        (path / "error.txt").write_text(traceback.format_exc())
        return None


def run(branch, group, dest, workers):
    folder = Path(os.environ["V"]) / "feed" / branch
    out = Path(dest) / (branch + ("x" if group == "extra" else ""))
    out.mkdir(parents=True, exist_ok=True)
    names = (
        set((folder / (group + ".txt")).read_text().splitlines())
        if group not in ("main", "extra")
        else None
    )
    tasks = [
        (folder, r, out)
        for r in rows(folder / "paths.csv")
        if (r["replicate"] != "0") == (group == "extra")
        and (names is None or r["name"] in names)
    ]
    require(
        len(tasks)
        == (len(names) if names is not None else 448 if group == "extra" else 560),
        "size",
    )
    start = time.perf_counter()
    library()
    forbidden = [
        m
        for m in sys.modules
        if m.split(".")[0] in {"alpasim_eval", "eval"} or "alpasim.evaluation" in m
    ]
    require(not forbidden, forbidden)

    def guard(event, args):
        if event == "open" and isinstance(args[0], str):
            file = Path(args[0]).absolute()
            if str(file).startswith(
                ("/media/", str(Path(os.environ["V"])), str(Path(os.environ["K"])))
            ):
                require(file.is_relative_to(folder), "unauthorized input " + str(file))
        if event == "import" and args[0].split(".")[0] in ("alpasim_eval", "eval"):
            raise ImportError("evaluator forbidden in planner")

    sys.addaudithook(guard)
    print(
        "begin",
        branch,
        group,
        len(tasks),
        workers,
        "build",
        ms(start),
        "forbidden",
        forbidden,
        flush=True,
    )
    (out / "config.json").write_text(
        encode(dict(config=CONFIG, stats=STATS, labels=LABELS))
    )
    bad = []
    with ProcessPoolExecutor(workers) as pool:
        for i, m in enumerate(
            map(solve, tasks) if workers == 1 else pool.map(solve, tasks), 1
        ):
            if m is None:
                bad.append(tasks[i - 1][1]["artifact"])
            if i % 25 == 0 or i == len(tasks):
                print(
                    branch, group, i, len(bad), round(ms(start) / 1000, 3), flush=True
                )
    print("errors", bad)
    require(not bad, "incomplete")


if __name__ == "__main__":
    b, group, dest, workers = sys.argv[1:]
    run(b, group, dest, int(workers))
