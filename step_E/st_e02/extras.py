"""Report exploration merit against recalculated S, risk shifts and true progress."""

import csv
import gzip
import json
from collections import Counter, defaultdict

import numpy as np

from .export import OUT, ROOT, TAB, V, rows, write


def main():
    records = []
    totals = defaultdict(list)
    with (
        gzip.open(TAB / "candidates.csv.gz", "rt") as f,
        gzip.open(TAB / "merit.csv.gz", "wt", compresslevel=3) as g,
    ):
        out = csv.writer(g)
        out.writerow("artifact key index hash eligible merit S S_minus_merit Q".split())
        for r in csv.DictReader(f):
            if not r["estimate"]:
                continue
            s = float(r["S"])
            e = float(r["estimate"])
            out.writerow(
                [r[k] for k in ["artifact", "key", "index", "plan_hash", "eligible"]]
                + [e, s, s - e, r["Q"]]
            )
            totals[
                (r["artifact"][0], r["artifact"][-1], r["key"], r["eligible"])
            ].append(abs(s - e))
    write(
        "merit_errors",
        [
            dict(
                group=b,
                seed=seed,
                level=key,
                eligible=ok,
                n=len(x),
                median=np.median(x),
                max=max(x),
                average=np.mean(x),
            )
            for (b, seed, key, ok), x in totals.items()
        ],
    )
    for b in ("E", "D"):
        for r in rows(V / (b + "_scores.csv")):
            records.append(dict(branch=b, **r))
    write("original_six", records)
    hard = []
    output = []
    for a in rows(TAB / "modes.csv"):
        b = a["branch"] + ("x" if a["replicate"] != "0" else "")
        if a["mode"] != "OUT" and not (
            a["name"] in ("B-S5-041", "B-S5-042", "B-S5-045", "B-S5-048")
            and a["mode"] == "T"
            and len(b) == 1
        ):
            continue
        art = a["artifact"]
        tag = a["alias"]
        path = ROOT / "post" / b / art
        with np.load(path / "dense.npz") as f:
            t, s, v, ax, k = f[tag].T
        i = abs(k).argmax()
        vel = np.sqrt(6 / np.maximum(1e-15, abs(k)))
        with np.load(path / "frames.npz") as f:
            ticks = f[tag + "_native_road"]
            gap = f[tag + "_body_gap"]
        with np.load(OUT / "plans" / (art + ".npz")) as f:
            a0 = f["state"][-1]
            measured_v = f[a["mode"] + "_v"]
            s_k = f[a["mode"] + "_s"]
            axd = f[a["mode"] + "_ax"]
            cmd = f[a["mode"] + "_b"]
            R = np.exp(-1.0)
            inferred = a0 + (axd[:2] - a0) / np.array([1 - 2 * R, 1 - (1 - R) ** 2])
        # Dense runs below 5 cm/s, and genuine stop-and-restart episodes.
        stopped = abs(v) < 0.05
        ix = np.where(np.diff(np.r_[False, stopped, False]))[0]
        waits = []
        for lo, hi in ix.reshape(-1, 2):
            enter = t[lo]
            leave = t[hi] if hi < len(t) else 6.4
            if leave > enter:
                waits.append([enter, leave])
        record = dict(
            artifact=art,
            branch=b,
            mode=a["mode"],
            method=a["method"],
            clock=a["dense_method"],
            progress_ok=a["progress_ok"],
            starts_offroad=int(ticks[0]),
            t0_body=gap[0],
            min_v=min(v),
            v_peak=v[i],
            v_lat_peak=vel[i],
            k_peak=abs(k[i]),
            end_v=v[-1],
            end_s=s[-1],
            still_moving=int(v[-1] > 0.05),
            max_lateral=abs(v * v * k).max(),
            max_joint=a["dense_joint"],
            t_peak=t[i],
            waits=json.dumps(waits),
            wait_s=sum(h - l for l, h in waits),
            restart=int(any(end < 6.4 for _, end in waits)),
            inferred_1=inferred[0],
            inferred_2=inferred[1],
            b1=cmd[0] if np.isfinite(cmd[0]) else None,
            b2=cmd[1] if np.isfinite(cmd[1]) else None,
            min_observed_v=measured_v.min(),
            min_station_change=np.diff(np.r_[0.0, s_k]).min(),
            body_min=a["body_min"],
            review=a["dense_flags"],
        )
        if a["mode"] == "OUT":
            output.append(record)
        else:
            hard.append(record)
    write("OUT_motion", output)
    write("four_windows", hard)
    x = rows(TAB / "S5_direct_1ms.csv")
    print("direct S5 samples", len(x), "decisions", len(output), "hard", len(hard))
    print(
        "Checks",
        Counter(x["branch"] for x in output if x["still_moving"]),
        Counter(x["branch"] for x in output if x["restart"]),
    )


if __name__ == "__main__":
    main()
