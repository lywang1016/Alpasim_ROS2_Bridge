"""Join the sealed optimization output to the diagnostic pass for analysis only."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .replay import SCENES, check, rows, table

MEASURES = ("native", "touch", "raw", "vector", "halo", "miss")
COMPARE = (
    ("raw64", "zero64"),
    ("zero64", "best64"),
    ("zeroeq", "besteq"),
    ("zerodense", "bestdense"),
    ("zeroeq", "zerodense"),
    ("besteq", "bestdense"),
    ("zero64", "zerodense"),
    ("best64", "bestdense"),
)
KEYS = ["label", "session", "step", "replicate", "artifact"]


def groups(data):
    yield "ALL", data
    for g in "CB":
        subset = [r for r in data if r["group"] == g]
        yield g, subset
        for k in SCENES:
            sub = [r for r in subset if r["run"] == k]
            if sub:
                yield g + "-" + k, sub


def band(i):
    if i < 22:
        return "00-21"
    if i == 22:
        return "22"
    if i < 31:
        return "23-30"
    if i < 36:
        return "31-35"
    if i < 42:
        return "36-41"
    if i < 53:
        return "42-52"
    return "53-111"


def index(records, keys):
    out = {tuple(r[k] for k in keys): r for r in records}
    check(len(out) == len(records), "duplicate " + str(keys))
    return out


def join(evd, mode):
    main = mode == "full"
    root = evd / mode
    hist = index(rows(evd / "historical_native.csv"), ("session", "step"))
    events = index(rows(evd / "events.csv"), ("session", "ts"))
    geo = index([r for f in sorted(root.glob("audit_*.csv")) for r in rows(f)], KEYS)
    it = index(rows(root / "trace_summary.csv"), ["artifact"])
    out = []
    for r in rows(root / "decisions.csv"):
        i = int(r["step"])
        live = events[r["session"], r["t0_us"]]
        source = hist[r["session"], r["step"]]
        check(
            source["k"] == r["sent"] and source["stored"] == source["observed"],
            "raw native binding",
        )
        r.update(
            source_first=source["observed"],
            source_collision=source["native_collision"],
            historical_offroad=live["offroad"],
            historical_collision=live["collision_any"],
            band=band(i) if r["run"] == "S5" else "",
        )
        if r["status"] == "ok":
            flags = geo.pop(tuple(r[k] for k in KEYS))
            check(
                not any(v for k, v in flags.items() if k.endswith("_invalid")),
                "unassessed dense points",
            )
            if main:
                check(flags["raw64_native_first"] == r["source_first"], "original anchor")
            r.update(flags)
            r.update(it.pop((r["artifact"],)))
        out.append(r)
    check(not geo and not it, "unmatched evidence")
    return out


def transitions(label, subset):
    for x, y in COMPARE:
        for metric in MEASURES:
            c = Counter(
                (int(r[x + "_" + metric]), int(r[y + "_" + metric]))
                for r in subset
                if r["status"] == "ok"
            )
            yield {
                "scope": label,
                "reference": x,
                "test": y,
                "event": metric,
                "n": sum(c.values()),
                "clear": c[0, 0],
                "removed": c[1, 0],
                "added": c[0, 1],
                "persistent": c[1, 1],
                "before": c[1, 0] + c[1, 1],
                "after": c[0, 1] + c[1, 1],
            }


def counts(label, subset):
    valid = [r for r in subset if r["status"] == "ok"]

    def total(k):
        return sum(int(r[k]) for r in valid)

    rec = {
        "scope": label,
        "windows": len(subset),
        "ok": len(valid),
        "coverage": len(valid) / len(subset),
        "rejected": len(subset) - len(valid),
        "source_native": sum(int(r["source_first"]) > 0 for r in subset),
        "source_collision": sum(int(r["source_collision"]) > 0 for r in subset),
        "J_drop": total("improved"),
        "tier_drop": sum(int(r["best_tier"]) < int(r["zero_tier"]) for r in valid),
        "merged_windows": sum(int(r["merged"]) > 0 for r in valid),
    }
    for k in (
        "weighted",
        "sample",
        "sample_lower",
        "hold",
        "static_boxes",
        "valid_draws",
        "invalid_draws",
        "all_invalid",
        "empty_rounds",
        "rejected",
        "evaluations",
        "merged",
    ):
        rec["trials_rejected" if k == "rejected" else k] = total(k)
    for p in ("raw64", "zero64", "best64", "zeroeq", "besteq", "zerodense", "bestdense"):
        for k in MEASURES:
            rec[p + "_" + k] = total(p + "_" + k)
        for k in ("native_m", "touch_m", "vector_m", "halo_m"):
            rec[p + "_" + k] = sum(float(r[p + "_" + k]) for r in valid)
    return rec


def profiles(scope, data, fields):
    for k in fields:
        a = [float(r[k]) for r in data if r.get(k, "") != ""]
        if a:
            yield {
                "scope": scope,
                "item": k,
                "n": len(a),
                "mean": np.mean(a),
                "p50": np.percentile(a, 50),
                "p95": np.percentile(a, 95),
                "p99": np.percentile(a, 99),
                "peak": max(a),
            }


def examples(main):
    out = []
    for r in main:
        if r["status"] != "ok" or r["improved"] != "1":
            continue
        for suffix in ("64", "eq", "dense"):
            for k in ("native", "native_m", "touch", "touch_m", "depth_m", "vector_m", "min_m"):
                a = float(r["zero" + suffix + "_" + k])
                b = float(r["best" + suffix + "_" + k])
                delta = a - b if k == "min_m" else b - a
                if delta > 1.0e-8:
                    out.append(
                        {
                            key: r[key]
                            for key in KEYS + ["zero_J", "best_J", "band", "historical_offroad"]
                        }
                        | {"sample": suffix, "item": k, "before": a, "after": b, "worse": delta}
                    )
    return out


def seed_report(root, allrows):
    grouped = defaultdict(list)
    for r in allrows:
        grouped[r["label"], r["step"]].append(r)
    output = []
    for (label, step), rr in grouped.items():
        rr.sort(key=lambda r: int(r["replicate"]))
        check(
            [r["replicate"] for r in rr] == list("01234") and len({r["seed"] for r in rr}) == 5,
            "repeats",
        )
        check(len({(r["zero_J"], r["sha256"], r["sent"]) for r in rr}) == 1, "changed baseline")
        a = {"label": label, "step": step}
        for name in (
            "best_J",
            "best_max_abs_d",
            "bestdense_depth_m",
            "bestdense_native_m",
            "bestdense_touch_m",
        ):
            v = np.array([float(r[name]) for r in rr])
            a.update(
                {
                    name + "_" + k: x
                    for k, x in {
                        "main": v[0],
                        "mean": v.mean(),
                        "sd": v.std(),
                        "span": np.ptp(v),
                    }.items()
                }
            )
        for key in (
            "best64_native",
            "besteq_native",
            "bestdense_native",
            "bestdense_touch",
            "bestdense_halo",
            "improved",
        ):
            sig = "".join(r[key] for r in rr)
            a[key + "_pattern"] = sig
            a[key + "_changes"] = int(len(set(sig)) > 1)
        output.append(a)
    table(root / "s5_stability.csv", output)
    table(
        root / "s5_by_seed.csv",
        [
            counts(
                g + "-r" + seed, [r for r in allrows if r["group"] == g and r["replicate"] == seed]
            )
            for g in "CB"
            for seed in "01234"
        ],
    )


def run(root):
    evd = root / "evidence"
    dest = root / "tables"
    dest.mkdir(exist_ok=False)
    main = join(evd, "full")
    extra = join(evd, "sensitivity")
    check(len(main) == 1120 and len(extra) == 896, "total records")
    table(dest / "main.csv", main)
    table(dest / "by_scene.csv", [counts(*a) for a in groups(main)])
    table(dest / "transitions.csv", [r for a in groups(main) for r in transitions(*a)])
    phases = rows(evd / "full/phases.csv")
    shape = [
        "fit_xy_m",
        "fit_yaw_rad",
        "best_max_abs_d",
        "zero_peak_k",
        "best_peak_k",
        "zero_dk_max",
        "best_dk_max",
        "zero_dk_rms",
        "best_dk_rms",
        "zero_end_err",
        "end_err_m",
        "end_shift_m",
        "end_yaw_err",
        "end_yaw_shift",
        "zero_arc_err",
        "zero_arc_m",
        "best_arc_m",
        "zero_J",
        "best_J",
        "besteq_depth_m",
        "bestdense_depth_m",
        "zerodense_depth_m",
        "bestdense_max_ds",
    ]
    table(
        dest / "shape_and_cost.csv", [x for g, sub in groups(main) for x in profiles(g, sub, shape)]
    )
    prof = []
    for mode, rr in [("full", main), ("sensitivity", extra)]:
        phase = phases if mode == "full" else rows(evd / mode / "phases.csv")
        for group, sub in groups(phase):
            prof.extend(
                profiles(mode + "/" + group, sub, [k for k in phase[0] if k.endswith("_ms")])
            )
        for group, sub in groups(rr):
            prof.extend(profiles(mode + "/" + group, sub, ["ms"]))
    table(dest / "timing.csv", prof)
    table(dest / "counterexamples.csv", examples(main))
    failures = []
    for g, sub in groups(main):
        c = Counter()
        for r in sub:
            if r["status"] == "ok":
                c.update(json.loads(r["reasons"]))
        for key in [
            "BEV coverage",
            "map support rm6",
            "road extent rm5",
            "steering curvature bound",
        ]:
            c.setdefault(key, 0)
        for k, v in c.items():
            failures.append({"scope": g, "kind": "trial", "reason": k, "count": v})
        c = Counter(r["reason"] for r in sub if r["status"] != "ok")
        for key in (
            "irregular parent tangent",
            "insufficient forward geometry",
            "reverse segment",
            "parent reconstruction residual",
            "map support rm6",
            "BEV coverage",
            "road extent rm5",
        ):
            c.setdefault(key, 0)
        for k, v in c.items():
            failures.append({"scope": g, "kind": "parent", "reason": k, "count": v})
        failures.append(
            {
                "scope": g,
                "kind": "window",
                "reason": "all draws invalid",
                "count": sum(int(r["all_invalid"]) for r in sub if r["status"] == "ok"),
            }
        )
    table(dest / "rejections.csv", failures)
    s5 = [r for r in main if r["run"] == "S5"]
    lookup = index(s5, ("session", "step"))
    for r in extra:
        base = lookup[r["session"], r["step"]]
        for k, v in base.items():
            if k.startswith(("raw64", "zero")) or k in ("merged", "start_yaw", "start_xy"):
                check(k not in r or r[k] == v, "changed zero")
                r[k] = v
    table(dest / "s5_all_seeds.csv", s5 + extra)
    seed_report(dest, s5 + extra)
    bands = []
    ts = []
    for g in "CB":
        subset = [r for r in s5 if r["group"] == g]
        windows = {
            b: [r for r in subset if r["band"] == b] for b in sorted({r["band"] for r in subset})
        }
        windows["pre42"] = subset[:42]
        windows["from42"] = subset[42:]
        for b, rr in windows.items():
            key = g + "-S5/" + b
            bands.append(counts(key, rr))
            ts.extend(transitions(key, rr))
    table(dest / "s5_bands.csv", bands)
    table(dest / "s5_transitions.csv", ts)
    table(
        dest / "s5_focus.csv",
        [
            {
                k: r[k]
                for k in KEYS
                + [
                    "band",
                    "sent",
                    "historical_offroad",
                    "source_first",
                    "zero_J",
                    "best_J",
                    "best_max_abs_d",
                    "end_shift_m",
                ]
                + [
                    p + "_" + m
                    for p in ("raw64", "zero64", "best64", "zerodense", "bestdense")
                    for m in (
                        "native_first",
                        "native_m",
                        "touch_m",
                        "min_m",
                        "depth_m",
                        "worst_s",
                        "vector_m",
                        "grid_min",
                    )
                ]
            }
            for r in s5
        ],
    )
    print("coverage", len(main), "S5", len(s5 + extra), "outcome rows", len(ts))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
