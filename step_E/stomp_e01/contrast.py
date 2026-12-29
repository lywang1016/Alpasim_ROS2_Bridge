"""Cross-environment reference differences and short-interval sampling checks."""

import json
import os
from pathlib import Path

import numpy as np

from ..controlled import fixture
from ..path_cost import path_cost
from .replay import check, rows, table


def run():
    kit = Path(os.environ["K"]) / "review"
    out = Path(os.environ["O"])
    work = Path(os.environ["Z"])
    ev = out / "evidence"
    report = []
    for name in ["archive/free_space.csv", "controlled/controlled.csv"]:
        ours, given = rows(ev / name), rows(kit / name)
        check(len(ours) == len(given), "reference rows")
        for key in ours[0]:
            if key == "ms":
                continue
            diff = [
                abs(float(a[key]) - float(b[key])) for a, b in zip(ours, given) if a[key] != b[key]
            ]
            report.append(
                {
                    "table": name,
                    "field": key,
                    "n": len(ours),
                    "changed": len(diff),
                    "over_1e_minus10": sum(v > 1e-10 for v in diff),
                    "maximum": max(diff, default=0),
                }
            )
    table(ev / "reference_compare.csv", report)
    probe = []
    rep = json.loads((kit / "controlled/rep0.json").read_text())
    fresh = json.loads((ev / "controlled/rep0.json").read_text())
    for case in rep:
        p, env = fixture(case)
        for i, (a, b) in enumerate(zip(rep[case]["trace"], fresh[case]["trace"], strict=True)):
            geom = p.trial(np.asarray(a["controls"]))
            fixed = path_cost(geom, *env(geom))
            check(abs(fixed["J"] - a["J"]) < 1.0e-10, "reference cost")
            probe.append(
                {
                    "case": case,
                    "iteration": i,
                    "kit_J": a["J"],
                    "same_controls_J": fixed["J"],
                    "rerun_J": b["J"],
                    "max_control_diff": np.max(abs(np.subtract(a["controls"], b["controls"]))),
                }
            )
    table(ev / "controlled/kit_controls.csv", probe)
    main = {r["artifact"]: r for r in rows(out / "tables/main.csv") if r["status"] == "ok"}
    refine = []
    for g in "CB":
        for r in rows(work / "audit_refine" / (g + "-S5.csv")):
            m = main[r["artifact"]]
            row = {k: r[k] for k in ("label", "session", "step", "artifact")}
            for k in (
                "native",
                "touch",
                "halo",
                "raw",
                "vector",
                "min_m",
                "depth_m",
                "native_m",
                "touch_m",
                "vector_m",
                "worst_s",
                "max_ds",
                "gap_err",
            ):
                for v, src in [("cm5", m), ("mm5", r)]:
                    for stage in ("zero", "best"):
                        row[v + "_" + stage + "_" + k] = src[stage + "dense_" + k]
                    if k in ("depth_m", "native_m", "touch_m", "vector_m"):
                        row[v + "_diff_" + k] = float(src["bestdense_" + k]) - float(
                            src["zerodense_" + k]
                        )
            refine.append(row)
    check(len(refine) == 27, "refinement cases")
    table(out / "tables/refine.csv", refine)
    print("validated reference controls", len(probe), "refined windows", len(refine))


if __name__ == "__main__":
    run()
