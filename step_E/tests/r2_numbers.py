"""Cross-check reported totals, historical joins and development-case links."""

import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np


def read(f):
    with f.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def require(condition, context):
    if not condition:
        raise ValueError(context)


def check(folder):
    tab = folder / "tables"
    report = (folder / "REPORT.md").read_text()
    main = read(tab / "main.csv")
    extra = read(tab / "extra.csv")
    all_rows = main + extra
    cases = read(folder / "cases/index.csv")
    seen = set()
    proofs = read(folder / "proofs/start.csv")
    for p in proofs:
        key = p["artifact"], p["rule"]
        require(
            key not in seen and float(p["recovery_m"]) > 0 and p["again"] == "0", key
        )
        seen.add(key)
        for k in ("case_png", "case_npz"):
            require((folder / p[k]).is_file(), p[k])
    require(
        seen
        == {
            (x["artifact"], p)
            for x in all_rows
            for p in ("native", "body")
            if int(x[p + "0"])
        },
        "initial exception index",
    )
    for item in cases:
        require((folder / "cases" / (item["file"] + ".png")).is_file(), item["file"])
    for group in (main, extra, all_rows):
        times = [float(r["solve_ms"]) for r in group]
        q = np.percentile(times, [50, 95, 99, 100])
        text = " | ".join(format(v, ".2f") for v in q)
        values = [
            str(sum(float(x) > 100 for x in times)) + "/" + str(len(times)),
            str(sum(int(x["trials"]) for x in group)),
            str(sum(int(x["valid"]) for x in group)),
        ]
        repair = [
            sum(int(x["repair"]) > 0 for x in group),
            sum(int(x["repair"]) for x in group),
            sum(x["chosen_kind"] == "repair" for x in group),
        ]
        values.append(" / ".join(map(str, repair)))
        require(
            text + " | " + " | ".join(values) in report, "timing " + str(len(group))
        )
        print(len(group), Counter(x["output_kind"] for x in group), text, values)
    pair = read(tab / "four_way.csv")
    require(len(pair) == 2016, "pairs")
    for source in ("original", "zero", "e01", "r2"):
        values = []
        for key in ("native", "body", "margin", "vector"):
            cl = source + "_" + key
            hits = sum(r[cl + "_hit"] == "1" for r in pair[:1120])
            extent = sum(float(r[cl + "_length"] or 0.0) for r in pair[:1120])
            values.append(
                f"{hits} / {extent:.3f}"
                if key in ("native", "body")
                else f"{extent:.3f}"
            )
        require(" | ".join(values) in report, source)
        print(source, values)
    for seed in range(5):
        group = [
            r
            for r in all_rows
            if r["replicate"] == str(seed) and r["label"].endswith("S5")
        ]
        require(len(group) == 224, seed)
        counts = [
            sum(
                x["label"] == g + "-S5" and x["output_kind"] == "optimized"
                for x in group
            )
            for g in ("B", "C")
        ]
        for k in ("native", "body"):
            n = sum(int(x[k + "0"]) for x in group)
            counts.extend([224 - n, n])
        counts.extend(
            sum(int(x[k]) for x in group)
            for k in (
                "audit_margin_hit",
                "audit_margin_again",
                "gap_gain",
                "gain_steer_up",
            )
        )
        line = (
            f"| {seed} | 112 / 112 | "
            + " | ".join(
                f"{l} / {r}" for l, r in zip(counts[::2], counts[1::2], strict=True)
            )
            + " |"
        )
        require(line in report, line)
    for row in read(tab / "ablation.csv"):
        if row["tag"].startswith("S5_"):
            sig = f"| {row['native_hit']} / {row['native_fail']} | {row['body_hit']} / {row['body_fail']} | {float(row['body_exposure']):.3f} | {float(row['J_mean']):.6f} | {float(row['solve_ms_p50']):.2f} |"
            require(sig in report, sig)
    improved = [
        x for x in pair if float(x["r2_min_gap"]) - float(x["zero_min_gap"]) > 1e-8
    ]
    more = sum(
        float(x["r2_near_shift"]) - float(x["zero_near_shift"]) > 1e-8 for x in improved
    )
    require(f"{more}/{len(improved)}" in report, "steering")
    print(
        "PASS report, cases",
        len(cases),
        "proof keys",
        len(seen),
        "steering",
        more,
        len(improved),
    )


if __name__ == "__main__":
    check(Path(sys.argv[1]))
