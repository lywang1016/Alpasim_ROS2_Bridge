"""Authenticate dense R2.7 samples by independent inventory, including sweep refinements."""

import csv
import hashlib
import io
import os
import zipfile
from pathlib import Path

import numpy as np

from ..stomp_e01.replay import check, rows, table
from ..stomp_r2.prepare import sha


def main():
    root, z, h = [Path(os.environ[k]) for k in ("D", "Z", "HOME")]
    check(
        sha(root / "final/manifest.csv") == (root / "final/SEALED").read_text(), "seal"
    )
    out = root / "roads"
    out.mkdir(exist_ok=True)
    inventory = h / "Downloads/E01_R2_STOMP_Return.zip"
    with zipfile.ZipFile(inventory) as f:
        data = f.read("local_files.csv")
        check(
            hashlib.sha256(data).hexdigest().encode() in f.read("SHA256SUMS"),
            "R2 inventory",
        )
    ref = {r["relative"]: r for r in csv.DictReader(io.StringIO(data.decode()))}
    result = []
    for group in ("main", "extra", "refs"):
        items = rows(z / ("sweep_" + group) / "sweep.csv")
        jobs = []
        for r in items:
            art = r["artifact"]
            if "-e01-" in art:
                continue
            check(
                not any(int(r[k]) for k in ("suspect", "anchor_fail", "unverified")),
                art,
            )
            for kind in ("review", "sweep"):
                f = z / (kind + "_" + group) / "paths" / (art + ".npz")
                if kind == "sweep" and not int(r["extra"]):
                    continue
                jobs.append((f, art, kind, r))
        for i, (f, art, kind, r) in enumerate(jobs):
            rec = ref[str(f.relative_to(z.parent))]
            blob = f.read_bytes()
            check(hashlib.sha256(blob).hexdigest() == rec["sha256"], f)
            with np.load(io.BytesIO(blob)) as u:
                saved = {k: u[k] for k in ("u", "native", "body", "gap", "valid")}
                if kind == "review":
                    saved["at"] = u["u"][u["idx64"]]
                    saved["rg"] = (
                        u["rounded_gap"]
                        if "rounded_gap" in u
                        else np.full(len(u["u"]), np.nan)
                    )
            check(saved["valid"].all(), art)
            np.savez(out / (art + "_" + kind + ".npz"), **saved)
            result.append(
                dict(**rec, group=group, kind=kind, artifact=art, count=len(saved["u"]))
            )
            if i % 300 == 0:
                print(group, i, len(jobs), flush=True)
    table(root / "road_evidence.csv", result)
    print("Verified", len(result), sum(r["kind"] == "review" for r in result))


if __name__ == "__main__":
    main()
