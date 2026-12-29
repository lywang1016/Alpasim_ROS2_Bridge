"""Verify version and case linkage and derive the start-contact evidence index."""

import json
import sys
from pathlib import Path

import numpy as np

from .export import check, only, read, unique, write


def start_table(out):
    g = out / "proofs"
    g.mkdir()
    index = read(out / "cases/index.csv")
    files = {x["artifact"]: x["file"] for x in index if not x["prior"]}
    for r in index:
        f = out / "cases" / r["file"]
        with np.load(f.with_suffix(".npz")) as data:
            check(
                len(data["r2_idx64"]) == 64
                and len(data["edges"]) > 0
                and data["r2_valid"].all(),
                f,
            )
            check(np.linalg.norm(data["r2_rear"][0]) < 1e-9, f)
            if r["has_e01"] == "1":
                check(len(data["e01_idx64"]) == 64, f)
        with f.with_suffix(".png").open("rb") as image:
            check(image.read(8) == b"\x89PNG\r\n\x1a\n", f)
    records = []
    for r in read(out / "tables/main.csv") + read(out / "tables/extra.csv"):
        for p in ("body", "native"):
            if r[p + "0"] != "1":
                continue
            a = r["artifact"]
            with np.load(out / "evidence/snapshots" / (r["name"] + ".npz")) as geom:
                pose, dim, off = [
                    json.dumps(geom[k].tolist()) for k in ("rig", "dims", "offset")
                ]
            name = "cases/" + files[a]
            records.append(
                dict(
                    **only(
                        r,
                        [
                            "label",
                            "session",
                            "step",
                            "t0_us",
                            "sent",
                            "replicate",
                            "artifact",
                            "config_id",
                        ],
                    ),
                    rule=p,
                    rig=pose,
                    dimensions=dim,
                    offset=off,
                    trigger="actual_start",
                    initial_depth_m=r["native_initial_inset"]
                    if p == "native"
                    else -float(r["audit_initial_gap"]),
                    peak_m=r["native_max_inset"] if p == "native" else r["audit_peak"],
                    recovery_m=r["audit_" + p + "_return_s"],
                    exposure_m=r["audit_" + p + "_length"],
                    intervals=r["audit_" + p + "_intervals"],
                    again=r[p + "_again"],
                    native0=r["native0"],
                    body0=r["body0"],
                    case_png=name + ".png",
                    case_npz=name + ".npz",
                )
            )
    check(
        all(r["recovery_m"] and r["again"] == "0" for r in records), "unresolved prefix"
    )
    write(g / "start.csv", records)
    print("cases", len(index), "start evidence", len(records))


def versions(old, new, target):
    data = []
    for name in ("smoke", "main", "extra", "compare", "knots_final"):
        x, y = [unique(read(q / name / "runs.csv")) for q in (old, new)]
        check(x.keys() == y.keys(), name)
        for k, r in y.items():
            q = x[k]
            check(q["path_sha"] == r["path_sha"] and q["J"] == r["J"], k)
            data.append(
                dict(
                    mode=name,
                    artifact=k,
                    v26=q["config_id"],
                    v27=r["config_id"],
                    v26_path=q["path_sha"],
                    v27_path=r["path_sha"],
                    J=r["J"],
                )
            )
    write(target, data)
    print("version matches", len(data))


if __name__ == "__main__":
    out = Path(sys.argv[1])
    start_table(out)
    if len(sys.argv) > 2:
        versions(
            Path(sys.argv[2]),
            Path(sys.argv[3]),
            out / "evidence/development/real_paths.csv",
        )
