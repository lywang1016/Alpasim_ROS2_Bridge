"""Build a compact export from immutable search logs and out-of-process checks."""

import json
import os
from collections import Counter
from pathlib import Path
from shutil import copy2, copytree

import numpy as np

from .replay import check, lines, rows, table


def traces(root, dest):
    dest.mkdir()
    by_window = []
    detail = []
    for r in lines(root / "decisions.jsonl"):
        if r["status"] != "ok":
            continue
        with np.load(root / "paths" / r["artifact"]) as z:
            history = json.loads(str(z["history"]))
            check(
                len(history) == 8 and np.all(z["zero_controls"] == 0),
                "iteration count/zero binding",
            )
            check(np.array_equal(z["controls"], history[-1]["controls"]), "last accepted controls")
        fail = Counter()
        sources = Counter()
        valid = []
        for i, h in enumerate(history):
            check(h["iteration"] == i and 0 <= h["valid"] <= 16, "iterations")
            fail.update(h["rejected"])
            sources[h["accepted"]] += 1
            valid.append(h["valid"])
            check(
                h["J"] <= h["old"] and (h["accepted"] == "hold") == (h["J"] == h["old"]),
                "monotonicity",
            )
            detail.append(
                dict(
                    artifact=r["artifact"],
                    **{
                        k: json.dumps(v, sort_keys=True, separators=(",", ":"))
                        if isinstance(v, (list, dict))
                        else v
                        for k, v in h.items()
                    },
                )
            )
        check(
            fail == Counter(json.loads(r["reasons"])) and sum(fail.values()) == r["rejected"],
            "rejects",
        )
        by_window.append(
            {
                "artifact": r["artifact"],
                "weighted": sources["weighted"],
                "sample": sources["sample"],
                "hold": sources["hold"],
                "valid_draws": sum(valid),
                "invalid_draws": 128 - sum(valid),
                "all_invalid": int(max(valid) == 0),
                "min_valid": min(valid),
                "empty_rounds": valid.count(0),
                "sample_lower": sum(h["best_sample"] < h["old"] for h in history),
            }
        )
    table(dest / "iterations.csv", detail)
    table(dest / "trace_summary.csv", by_window)
    for name in (
        "decisions.csv",
        "decisions.jsonl",
        "coverage.json",
        "config.json",
        "setup.json",
        "phases.csv",
        "summary.csv",
    ):
        copy2(root / name, dest / name)
    print(root.name, len(by_window), "windows", len(detail), "iterations")


def export(p, work, dest):
    dest.mkdir(exist_ok=False)
    for folder in ("input", "regression", "controlled", "archive", "audit_history"):
        copytree(work / folder, dest / folder)
    for mode in ("full", "sensitivity"):
        check((work / ("audit_" + mode) / "PASS").exists(), "incomplete independent review")
        traces(p / mode, dest / mode)
        for f in (work / ("audit_" + mode)).glob("*.csv"):
            copy2(f, dest / mode / ("audit_" + f.name))
    hist = []
    for s in rows(work / "input/sessions.csv"):
        hist.extend(rows(work / "audit_history" / (s["label"] + ".csv")))
    table(dest / "historical_native.csv", hist)
    for mode in ("check", "smoke"):
        copytree(p / mode, dest / mode, ignore=lambda d, names: ["paths"])
    a = lines(p / "smoke/decisions.jsonl")
    lookup = {(r["session"], r["step"]): r for r in lines(p / "full/decisions.jsonl")}

    def score(r):
        return {k: v for k, v in r.items() if k not in ("ms", "total_ms")}

    points = []
    for s in a:
        b = lookup[s["session"], s["step"]]
        check(score(s) == score(b), "smoke mismatch")
        with (
            np.load(p / "smoke/paths" / s["artifact"]) as x,
            np.load(p / "full/paths" / s["artifact"]) as y,
        ):
            for k in set(x.files) - {"history"}:
                np.testing.assert_array_equal(x[k], y[k])
            for xh, yh in zip(
                json.loads(str(x["history"])), json.loads(str(y["history"])), strict=True
            ):
                check(all(yh[k] == v for k, v in xh.items()), "smoke trace")
            points.append(
                {
                    "label": s["label"],
                    "step": s["step"],
                    "sent": s["sent"],
                    "artifact": s["artifact"],
                    "matched_fields": len(score(s)),
                    "matched_arrays": len(x.files) - 1,
                    "matched_rounds": 8,
                    "zero_J": s["zero_J"],
                    "best_J": s["best_J"],
                    "identical": 1,
                }
            )
    table(dest / "smoke_repeat.csv", points)
    bp = Path(os.environ["BP"]) / "return"
    events = [
        {
            k: r[k]
            for k in (
                "label",
                "session",
                "ts",
                "offroad",
                "collision_any",
                "collision_front",
                "collision_rear",
                "collision_lateral",
            )
        }
        for r in rows(bp / "events.csv")
        if r["group"] in ("B", "C")
    ]
    table(dest / "events.csv", events)
    copy2(bp / "tests/technical/run-1798337195626830670/failure.json", dest / "regression")
    print("smoke PASS", len(points), "historical", len(hist), "nodes", len(events))


if __name__ == "__main__":
    export(*(Path(os.environ[k]) for k in ("P", "Z")), Path(os.environ["O"]) / "evidence")
