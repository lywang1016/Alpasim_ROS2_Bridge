"""Independent reconstruction of the DE03 failure and all-infeasible inputs. Never imported online."""

import csv
import json
import os
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import grid
import numpy as np
from independent import check, close, compare6, plans
from local_replay import (
    FIX,
    R27,
    Initial,
    World,
    angles,
    checked,
    map_for,
    optimize_current,
    read,
    route_progress,
    sc,
    to_feed,
)

T, K, ORIG, G, F = [Path(os.environ[n]) for n in ("T", "K", "ORIG", "G", "F")]
OUT = T / "history"
FOCUS = {("D-S2", 107), ("E-S4", 106), ("D-S4", 80)}


def write(dst, rows):
    with dst.open("w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for m in rows for k in m))
        )
        w.writeheader()
        w.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True)
    meta = defaultdict(list)
    for m in read("ranking.csv"):
        meta[m["label"], int(m["step"])].append(m)
    maps = json.loads((FIX / "cache.json").read_text())
    tables, checks, cases, assets = [], [], [], {}
    for item in read("input_index.csv"):
        label = item["label"]
        name = label[2:]
        rel = Path(item["path"])
        i = int(rel.stem.split("_")[-1])
        key = label, i
        if key not in FOCUS:
            continue
        if name not in assets:
            path = checked(F / "cache" / (name + ".npz"), maps[name + ".npz"])
            with np.load(path) as a:
                road = {
                    k: a[k]
                    for k in ("edge", "split", "lane", "extent", "dims", "offset")
                }
            assets[name] = (
                map_for(path),
                grid.map_info(road),
                road,
                json.loads((G / f"history/{name}.json").read_text()),
            )
        static, mp, road, clock = assets[name]
        fault = rel.stem.startswith("fault")
        with np.load(checked(ORIG / rel, item["sha256"]), allow_pickle=False) as z:
            f = to_feed(z, fault)
            x, r = f["xyz"], f["rot"]
            check(
                f["t0"] == clock["first"] + 100000 * i
                and f["times"][-1] <= clock["source_last"],
                key,
            )
            check(np.array_equal(f["times"], f["t0"] + 100000 * np.arange(1, 65)), key)
            off = road["offset"]
            pose = np.dstack((x[:, :, :2], angles(r)))
            center = x + r @ off
            data = dict(
                road,
                actors=np.concatenate(
                    (np.full_like(f["actors"][:1], np.nan), f["actors"])
                ),
                channel=f["channels"],
                sizes=f["sizes"],
                valid=np.r_[False, np.ones(64, bool)],
                rig=f["rig"][None],
                poses=pose[None],
                centers=center[None],
            )
            l, _ = grid.evaluate_grid(grid.environment(data, 0, mp))
            cpp = World(f, *static).query(x, r)
            ctx = route_progress(f["route"], off, center)
            scores = sc.score(
                pose,
                Initial(*f["state"]),
                l["obs"],
                l["road"],
                ctx,
                signed_o=l["signed_o"],
                signed_r=l["signed_r"],
            )
            rows = sorted(meta[key], key=lambda a: int(a["k"]))
            (edge,) = [j for j, m in enumerate(rows) if int(m["edge"])]
            k = f["sent"] = sc.choose(scores, edge)
            err, six = compare6(l, cpp, scores, edge, k)
            check(list(six["F"]) == [a["F"] == "True" for a in rows], key)
            close(six["Q"], [float(a["Q"]) for a in rows], key)
            if not fault:
                for n in ("road", "obs"):
                    close(l[n], z[n], n)
            common = dict(
                label=label,
                step=i,
                t0_us=f["t0"],
                terminal=int(i == clock["intervals"]),
            )
            checks.append(
                dict(**common, **err, feasible=int(sum(six["F"])), winner=k, edge=edge)
            )
            for j in range(6):
                tables.append(
                    dict(
                        **common,
                        idx=j,
                        edge=int(edge == j),
                        old_win=rows[j]["win"],
                        win=int(j == k),
                        S1=rows[j]["S"],
                        **{a: b[j] for a, b in six.items()},
                    )
                )
            if fault:
                check(not (f["channels"] == 3).any(), "static requires current frame")
            boxes = (
                (np.empty((0, 7)), np.empty((0, 3)))
                if fault
                else (z["static_pose"], z["static_size"])
            )
            s = R27(name, i, *boxes)
            d, p = optimize_current(
                f,
                static,
                lambda: s(f, static),
                scores=scores,
                clock=SimpleNamespace(issue_control=lambda t: t == f["t0"]),
            )
            status = p.diagnostics["S_v2"]
            st = int(status["st_called"])
            count = plans(
                p.tree,
                p.results,
                p.pool,
                k,
                six,
                s.calls,
                st,
                d.reasons,
                d.gap0,
                d.method,
                d.branch,
                status,
            )
            check(
                d.output
                and d.output["F"]
                and d.output["eligible"]
                and st
                and (name != "S4" or s.calls == 1),
                key,
            )
            prefix = OUT / f"{label}_{i}"
            np.savez_compressed(
                str(prefix) + ".npz",
                **p.arrays,
                **{"tree_" + a: b for a, b in p.tree.items() if "_trace_" in a},
            )
            prefix.with_suffix(".json").write_text(
                json.dumps(
                    dict(
                        results=p.results,
                        pool=p.pool,
                        status=status,
                        diagnostics=p.diagnostics,
                        r27=s.result,
                        fit=s.fit_fix,
                        reasons=d.reasons,
                        gap=d.gap0,
                        calls=s.calls,
                        branch=d.branch,
                        method=d.method,
                    ),
                    default=lambda a: a.tolist(),
                    allow_nan=False,
                )
            )
            cases.append(
                dict(
                    **common,
                    winner=k,
                    F_count=int(sum(six["F"])),
                    calls=s.calls,
                    st=st,
                    reasons="|".join(d.reasons),
                    scored=count,
                    method=d.method,
                    fit_fix=s.fit_fix,
                    **{
                        n + "_" + a: b[a]
                        for n, b in [("P", d.parent), ("OUT", d.output)]
                        for a in (
                            "F",
                            "S",
                            "Q",
                            "first_c",
                            "first_r",
                            "raw_c",
                            "raw_tick",
                            "monotone",
                            "in_bounds",
                            "road_ok",
                            "eligible",
                            "reject",
                            "end_s",
                            "min_box_r",
                        )
                    },
                )
            )
            print("FOCUS", key, cases[-1], flush=True)
    check(len(cases) == len(FOCUS), "count")
    for name, rows in (("focus", cases), ("six", tables), ("checks", checks)):
        write(OUT / (name + ".csv"), rows)
    print("PASS", len(cases))


if __name__ == "__main__":
    main()
