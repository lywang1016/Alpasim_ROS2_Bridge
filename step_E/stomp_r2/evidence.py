"""Collect sealed inputs for offline table reproduction. Never read live simulation outputs."""

import os
from pathlib import Path
from shutil import copyfile, copytree


def collect(root, old, kit, out, aux):
    tests = out / "tests"
    ev = out / "evidence"
    copytree(kit / "audit", tests / "audit")
    copyfile(kit / "scope.csv", tests / "scope.csv")
    ev.mkdir()
    for sub in ("input", "snapshots", "regression", "audit_history", "e01_controlled"):
        copytree(root / sub, ev / sub)
    for item in ("config.json", "roster.csv", "final_controlled.csv"):
        copyfile(root / item, ev / item)
    for src, dest in (
        ("full/decisions.csv", "e01_main"),
        ("sensitivity/decisions.csv", "e01_extra"),
        ("results/evidence/full/iterations.csv", "e01_iterations"),
    ):
        copyfile(old / src, ev / (dest + ".csv"))
    for mode in (
        "smoke",
        "main",
        "extra",
        "compare",
        "knots_final",
        "refs",
        "oldextra",
    ):
        folder = ev / mode
        folder.mkdir()
        if (root / mode).is_dir():
            for name in ("runs.csv", "SEALED"):
                copyfile(root / mode / name, folder / name)
        if mode in ("main", "extra", "smoke"):
            copytree(root / mode / "trials", folder / "trials")
            copytree(root / mode / "paths", folder / "paths")
        if mode != "smoke":
            rev = root / ("review_" + mode)
            copyfile(rev / "review.csv", folder / "review.csv")
            copyfile(rev / "SEALED", folder / "REVIEWED")
            base = root if mode in ("main", "extra") else aux
            copyfile(base / ("sweep_" + mode) / "sweep.csv", folder / "sweep.csv")
    copyfile(aux / "native_depth.csv", ev / "native_depth.csv")
    copytree(root / "diagnostics", ev / "diagnostics")
    previous = Path(os.environ["PREV"]) if "PREV" in os.environ else root
    for mode in (
        "pilot",
        "ablate",
        "knots",
        "span",
        "ablation",
        "matrix",
        "stress",
        "probe25",
        "probe26",
    ):
        if not (previous / mode).exists():
            continue
        dest = ev / "development" / mode
        dest.mkdir(parents=True)
        for prefix, name in [("", "runs"), ("review_", "review"), ("sweep_", "sweep")]:
            path = previous / (prefix + mode) / (name + ".csv")
            if path.exists():
                copyfile(path, dest / path.name)


if __name__ == "__main__":
    collect(*(Path(os.environ[k]) for k in ("Z", "OLD", "K", "O", "AUX")))
