"""Measure geometric intrusion of the native rounded polygons, after the official verdict."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import shapely as sh

from .inspect import ROOT, VEH, at_native, check, data_for, preload, rows, table


def one(task):
    folder, row, _ = task
    rec, z, shape, env, vector, vm, sc, tree = data_for(task)
    key = row["artifact"]
    u = []
    for prefix in ("review_", "sweep_"):
        f = ROOT / (prefix + folder.name) / "paths" / (key + ".npz")
        if f.exists():
            with np.load(f) as g:
                u.extend(g["u"][g["native"]])
    u = np.unique(u)
    geom = shape.evaluate(u)
    flag, poly = at_native(vm, sc, VEH[rec["label"]], geom)
    check(flag.all(), "native replay")
    # Keep only same-layer segments intersecting the rounded footprint.
    i, j = tree.query(poly, predicate="intersects")
    ok = (abs(env.map.edges[j, :, 2] - geom["world"][i, 2, None]) < 3).all(axis=1)
    check(ok.all(), "mixed layer")
    a, b = poly[i], tree.geometries[j]

    def value(polys, lines):
        lo, hi = 0.0, 2.0
        for _ in range(26):
            mid = (lo + hi) / 2
            if sh.intersects(sh.buffer(polys, -mid), lines).any():
                lo = mid
            else:
                hi = mid
        return lo

    initial = value(a[i == 0], b[i == 0])
    # First form a lower bound on a subset, then check the remaining candidates.
    step = max(1, len(a) // 80)
    floor = value(a[::step], b[::step])
    keep = sh.intersects(sh.buffer(a, -floor), b)
    peak = max(floor, value(a[keep], b[keep]))
    loc = sh.intersects(sh.buffer(a, -max(0.0, peak - 1.0e-7)), b)
    return dict(
        artifact=key,
        n_native=len(u),
        initial_inset=initial,
        max_inset=peak,
        worst_parent_u=u[i[loc][0]] if loc.any() else "",
        unscaled_start=rec["name"],
    )


if __name__ == "__main__":
    preload({"B-S5", "C-S5"})
    tasks = []
    for mode in ["main", "extra"]:
        active = {
            r["artifact"]
            for r in rows(ROOT / f"sweep_{mode}/sweep.csv")
            if int(r["native_anchor"]) or int(r["native_hit"])
        }
        tasks.extend(
            (ROOT / mode, r, None)
            for r in rows(ROOT / mode / "runs.csv")
            if r["artifact"] in active
        )
    with ProcessPoolExecutor(max_workers=6) as pool:
        data = list(pool.map(one, tasks))
    table(Path(sys.argv[1]), data)
    print("Native peak", len(data), max(x["max_inset"] for x in data))
