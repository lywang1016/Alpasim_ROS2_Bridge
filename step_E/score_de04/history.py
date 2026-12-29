"""Independent reconstruction of the original six and fixed S5 pairs. Never imported online."""

from collections import defaultdict
from pathlib import Path
import csv
import json
import os
from types import SimpleNamespace

import numpy as np
import grid
from local_replay import (
    checked,
    read,
    to_feed,
    FIX,
    Initial,
    sc,
    World,
    R27,
    optimize_current,
    angles,
    map_for,
    route_progress,
)
from independent import check, close, compare6, plans, metrics

T, K, ORIG, G, F = [Path(os.environ[n]) for n in ("T", "K", "ORIG", "G", "F")]
OUT = T / "history"
FOCUS = {
    ("D-S2", 45): [0, 2, 3, 5],
    ("D-S2", 107): [1],
    ("D-S4", 80): [4],
    ("E-S4", 106): [2],
}


def write(dst, rows):
    with dst.open("w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for m in rows for k in m))
        )
        w.writeheader()
        w.writerows(rows)


def array_traces(x):
    return {k: x[k] for k in ("obs", "road", "box_o", "box_r", "om", "rm")} | dict(
        hit_c=x["obs"] <= 0.5, hit_r=x["road"] <= 0.5
    )


def main():
    OUT.mkdir(exist_ok=True)
    meta = defaultdict(list)
    for m in read("ranking.csv"):
        meta[m["label"], int(m["step"])].append(m)
    rerank = {
        (r["label"], int(r["step"])): r
        for r in csv.DictReader((T / "all/de03_v2.csv").open())
    }
    frozen = {
        (r["label"], int(r["step"])): r
        for r in csv.DictReader((T / "all/de03_fixed_pairs.csv").open())
    }
    maps = json.loads((FIX / "cache.json").read_text())
    tables, checks, cases, pairs, assets = [], [], [], [], {}
    prior = defaultdict(int)
    traces = defaultdict(list)
    for item in read("input_index.csv"):
        label = item["label"]
        name = label[2:]
        rel = Path(item["path"])
        i = int(rel.stem.split("_")[-1])
        key = label, i
        check(prior[label] == i, key)
        prior[label] += 1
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
            check(k == int(rerank[key]["new"]), key)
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
            for a, b in array_traces(cpp).items():
                traces["raw_" + a].append(b)
            if key in frozen:
                for n in ["P", "T"]:
                    layer = {
                        a: z[n + "_" + a][None]
                        for a in ("obs", "road", "box_o", "box_r", "om", "rm")
                    }
                    row = frozen[key]
                    out = metrics(layer, [float(row[n + "_Q"])])
                    close(out["S"], [float(row[n + "_S"])], key)
                    pairs.append(
                        dict(
                            **common,
                            plan=n,
                            Q=row[n + "_Q"],
                            accepted=n == row["new"],
                            **{a: b[0] for a, b in out.items()},
                        )
                    )
                    for a, b in array_traces(layer).items():
                        traces["fixed_" + a].append(b[0])
            if key in FOCUS:
                check(k in FOCUS[key] and (name != "S4" or not any(six["F"])), key)
                if fault:
                    check(
                        not (f["channels"] == 3).any(), "static requires current frame"
                    )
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
                close(d.output["S"], float(rerank[key]["S_out"]), key)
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
        if len(checks) % 200 == 0:
            print("steps", len(checks), flush=True)
    check((len(checks), len(pairs), len(cases)) == (1125, 212, 4), "count")
    for file, rows in [
        ("six", tables),
        ("checks", checks),
        ("pairs", pairs),
        ("focus", cases),
    ]:
        write(OUT / (file + ".csv"), rows)
    np.savez_compressed(
        OUT / "traces.npz", **{a: np.stack(b) for a, b in traces.items()}
    )
    print("PASS", dict(prior), {k: max(t[k] for t in checks) for k in err})


if __name__ == "__main__":
    main()
