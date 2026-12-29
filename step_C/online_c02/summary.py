"""Descriptive decision counts, including terminal-free exposure and execution costs."""

import csv
import sys
from pathlib import Path

import numpy as np


def load(root, name):
    with (root / (name + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def summarize(root):
    choices = load(root, "choices")
    ctrl = load(root, "controls")
    scores = load(root, "scores")
    counts = []
    for z in load(root, "clocks"):
        n = int(z["intervals"])
        seq = [q for q in choices if q["session"] == z["session"] and q["terminal"] == "False"]
        steps = [s for s in scores if s["session"] == z["session"] and int(s["step"]) < n]
        if len(steps) != 6 * n or len(seq) != n:
            raise ValueError(z)
        stats = {k: z[k] for k in ("label", "session", "intervals")}
        stats["progress_missing"] = sum(q["progress_ok"] == "False" for q in seq)
        stats["reordered"] = sum(q["winner"] != q["edge"] for q in seq)
        stats["published_change"] = sum(q["sent"] != q["edge"] for q in seq)
        stats["all_buffered"] = sum(int(q["all_risky"]) for q in seq)
        stats["all_unfeasible"] = sum(
            all(r["F"] == "False" for r in steps[6 * i : 6 * i + 6]) for i in range(n)
        )
        for k, criteria in [
            ("grid", ("obs_raw", "road_raw")),
            ("buffer", ("obs_halo", "road_halo")),
            ("rectangle", ("box_o_raw", "box_r_raw")),
            ("native", ("native_collision", "native_offroad")),
        ]:
            hit = np.array([any(int(v[f]) > 0 for f in criteria) for v in steps]).reshape(n, 6)
            idx = np.arange(n)
            original = hit[idx, [int(q["edge"]) for q in seq]]
            chosen = hit[idx, [int(q["winner"]) for q in seq]]
            sent = hit[idx, [int(q["sent"]) for q in seq]]
            stats.update(
                {
                    k + "_" + name: int(np.sum(arr))
                    for name, arr in [
                        ("all_six", hit.all(1)),
                        ("edge", original),
                        ("winner", chosen),
                        ("sent", sent),
                        ("avoided", original & ~chosen),
                        ("introduced", chosen & ~original),
                    ]
                }
            )
        counts.append(stats)
    with (root / "risk_by_session.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(counts[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(counts)
    for s in counts:
        print(
            s["label"],
            *[
                s[k]
                for k in (
                    "reordered",
                    "published_change",
                    "progress_missing",
                    "all_buffered",
                    "native_edge",
                    "native_winner",
                    "native_all_six",
                    "native_avoided",
                    "native_introduced",
                )
            ],
        )
    active = [
        (q, c)
        for q, c in zip(choices, ctrl, strict=True)
        if q["group"] == "C" and q["terminal"] == "False"
    ]
    for field in (
        "model_ms",
        "query_score_ms",
        "hook_ms",
        "issue_ms",
        "solve_ms",
        "ctrl_rpc_ms",
        "request_to_cmd_ms",
    ):
        ms = np.array(
            [
                (int(c["rpc_end_ns"]) - int(q["driver_start_ns"])) / 1e6
                if field == "request_to_cmd_ms"
                else float((q if field in q else c)[field])
                for q, c in active
            ]
        )
        print(
            field,
            "n",
            len(ms),
            "p50 p95 max",
            np.round(np.percentile(ms, [50, 95, 100]), 4),
            "over100",
            int((ms > 100).sum()),
        )
    print(
        "mean U",
        np.array(
            [[float(z[h]) for h in ("A_U_common", "C_U_common")] for z in load(root, "local_pairs")]
        ).mean(axis=0),
    )


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
