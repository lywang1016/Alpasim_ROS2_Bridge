"""Lossless per-artifact numeric evidence and auditable tables from the sealed runs."""

import csv
import gzip
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..path_cost.spatial import spline_knots
from ..stomp_e01.replay import rows
from ..stomp_r2.prepare import rebuild
from .geometry import map_for, original, read
from .search import STATS

ROOT = Path(os.environ["D"])
V = ROOT / "validation"
OUT = Path(os.environ["O"])
KIT = Path(os.environ["K"])
TAB = OUT / "tables"
MAIN = "P Z0 G ZT T OUT".split()
EXTRA = "G T OUT".split()
HEADER = (KIT / "audit/gate_header.csv").read_text().strip().split(",")


def write(name, data, fields=None):
    fields = fields or list(dict.fromkeys(k for r in data for k in r))
    with open(TAB / (name + ".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(data)


def project(c, line, off):
    line = line[np.isfinite(line).all(1), :2]
    starts = line[:-1]
    e = np.diff(line, axis=0)
    length = np.linalg.norm(e, axis=1)
    unit = e / length[:, None]
    path = np.vstack([off[:2], c[:, :2]])
    dp = path[:, None] - starts
    t = np.clip((dp * unit).sum(2), 0, length)
    d2 = ((dp - t[:, :, None] * unit) ** 2).sum(2)
    idx = d2.argmin(1)
    a = np.arange(65)
    return np.c_[
        idx, t[a, idx] + np.r_[0.0, np.cumsum(length)][idx], np.sqrt(d2[a, idx])
    ]


def pure(plan, prefix, ids):
    return {
        k[len(prefix) + 1 :]: v
        for k, v in plan.items()
        if k.startswith(prefix + "_") and k[len(prefix) + 1 :] in ids
    }


def pack(job):
    b, art = job
    src = ROOT / "final" / b / art
    rec = json.loads((src / "record.json").read_text())
    name = rec["input"]["name"]
    folder = V / "feed" / b[0]
    z = read(folder / (name + ".npz"))
    _, dims, off = map_for(folder / (name.split("-")[1] + ".npz"))
    x, r = original(z)
    (parent, fit, arc, t), fix = rebuild(x, r)
    near = float(rec["input"]["near"])
    path = read(src / "plans.npz")
    c = json.loads(rec["input"]["c"])
    data = dict(
        t0=z["t0"],
        time=z["times"],
        state=z["state"],
        rig=z["rig"],
        route=z["route"],
        sent=z["sent"],
        offset=off,
        dims=dims,
        actors=z["keys"],
        c=c,
        near=near,
        knots=spline_knots(parent.u[-1], near),
        base_c=fit.c,
        base_x=fit.x,
        fit_arc=arc,
        fit_t=t,
        at=parent.at,
        parent_u=parent.u,
        **path,
    )
    if len(b) == 1:
        data.update(six_x=z["xyz"], six_r=z["rot"])
    for mode in rec["results"]:
        if rec["results"][mode] and rec["progress_ok"]:
            data[mode + "_projection"] = project(
                path[mode + "_center"], z["route"], off
            )
    stats = []
    candidates = []
    with np.load(src / "tree.npz") as tree:
        for mode in ["G"] if len(b) > 1 else ["Z0", "G"]:
            data[mode + "_h"] = rec["metrics"][mode]["step"]
            for k in ("ref",):
                data[mode + "_axis_" + k] = tree[mode + "_" + k]
            out = "T" if mode == "G" else "ZT"
            for level in ("base", "strong"):
                tag = out + "_" + level
                if tag + "_counts" not in tree:
                    continue
                counts = tree[tag + "_counts"]
                for i, a in enumerate(counts):
                    stats.append([art, tag, i + 1, *a.tolist()])
                for field in ("schedules", "valid", "known", "est", "ids", "counts"):
                    if tag + "_" + field in tree:
                        data[tag + "_" + field] = tree[tag + "_" + field]
        # All constant-verdict segments, including starts and the minimum gap.
        # The dense profile in metres remains in the sealed tree.
        for key in ["P", "G"] if len(b) > 1 else ["P", "Z0", "G"]:
            distance, margin, mask = (
                tree[key + "_" + k] for k in ("distance", "margin", "mask")
            )
            changed = np.where((np.diff(margin <= 0)) | (np.diff(mask) != 0))[0]
            take = np.unique(
                np.r_[0, changed, changed + 1, len(mask) - 1, margin.argmin()]
            )
            data[key + "_events"] = np.c_[
                take, distance[take], margin[take], mask[take]
            ]
    post = ROOT / "post" / b / art
    frames = read(post / "frames.npz")
    data.update({"audit_" + k: v for k, v in frames.items()})
    out = OUT / "plans" / (art + ".npz")
    np.savez_compressed(out, **data)
    pool = json.loads((src / "pool.json").read_text())
    choices = []
    for branch in ["ZT", "T"] if len(b) == 1 else ["T"]:
        options = [q for q in pool if q["key"].startswith(branch + "_")]
        ref = rec["results"]["G" if branch == "T" else "Z0"]
        estimate = [q for q in options if q["estimate"] is not None and q["eligible"]]
        best = max(estimate, key=lambda x: x["estimate"], default=None)
        actual = max(estimate, key=lambda x: (x["S"], x["Q"]), default=None)
        q = rec["results"][branch]
        choices.append(
            dict(
                artifact=art,
                mode=branch,
                reference=ref["eligible"],
                rescored=len(options),
                legal=sum(m["eligible"] for m in options),
                better=sum(
                    m["eligible"] and (m["S"], m["Q"]) > (ref["S"], ref["Q"])
                    for m in options
                ),
                estimated_eligible=len(estimate),
                estimate_top=best["plan_hash"] if best else None,
                rank_top=actual["plan_hash"] if actual else None,
                flip=int(actual["plan_hash"] != best["plan_hash"]) if actual else None,
                actual_delta=actual["S"] - best["S"] if actual else None,
                chosen=q["source"] if q else "NONE",
                reason=q["reason"] if q else "no_eligible_schedule",
                first_legal=rec["metrics"][ref["key"]]["first_legal"],
            )
        )
        for o in options:
            if name[2:4] == "S4":
                o["phase"] = o["lead_s"] - ref["lead_s"]
                o["behavior"] = (
                    "ahead"
                    if o["phase"] > 0.2
                    else "yield"
                    if o["phase"] < -0.2
                    else "hold"
                )
        for action in ("ahead", "yield", "hold"):
            opt = [o for o in options if o.get("behavior") == action]
            if opt:
                top = max(opt, key=lambda o: (o["eligible"], o["S"], o["Q"]))
                candidates.append(dict(artifact=art, mode=branch, n=len(opt), **top))
    return stats, choices, candidates, pool, out.stat().st_size


def build():
    TAB.mkdir(exist_ok=True, parents=True)
    (OUT / "plans").mkdir(exist_ok=True)
    jobs = [
        (r["branch"] + ("x" if int(r["replicate"]) else ""), r["artifact"])
        for f in ("scope", "scope_s5_extra")
        for r in rows(KIT / (f + ".csv"))
    ]
    opts = []
    s4 = []
    n = 0
    with (
        ProcessPoolExecutor(10) as workers,
        gzip.open(TAB / "layers.csv.gz", "wt", newline="", compresslevel=2) as f,
        gzip.open(TAB / "candidates.csv.gz", "wt", newline="", compresslevel=2) as g,
    ):
        writer = csv.writer(f)
        writer.writerow(["artifact", "tag", "tick"] + STATS)
        poolwriter = None
        for i, (stats, choice, comp, data, size) in enumerate(workers.map(pack, jobs)):
            art = jobs[i][1]
            writer.writerows(stats)
            opts.extend(choice)
            s4.extend(comp)
            n += size
            if not poolwriter and data:
                fields = list(data[0]) + ["phase", "behavior"]
                poolwriter = csv.DictWriter(
                    g, fieldnames=["artifact"] + list(dict.fromkeys(fields))
                )
                poolwriter.writeheader()
            if data:
                poolwriter.writerows(dict(artifact=art, **r) for r in data)
            if i % 100 == 0:
                print(i + 1, art, n, flush=True)
    write("search_selection", opts)
    write("S4_competition", s4)
    print("all plans", len(jobs), n)


if __name__ == "__main__":
    build()
