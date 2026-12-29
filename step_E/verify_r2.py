"""Independent portable integrity pass. No imports from the solver or SDK."""

import csv
import gzip
import hashlib
import json
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np


def require(valid, message):
    if not valid:
        raise ValueError(message)


def rows(p):
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def flags(a):
    return tuple(
        map(int, (a[0], a[1:].any(), int(a[0]) + int(np.sum(a[1:] & ~a[:-1])) > 1))
    )


def audit_points(base, mode, art, gate, raw, at):
    file = art + ".npz"
    with np.load(base / f"review_{mode}" / "paths" / file) as f:
        body = f["gap"] <= 0
        native = f["native"]
        u = f["u"]
        s = f["s"]
        require(
            f["valid"].all()
            and not f["suspect"].any()
            and np.array_equal(f["body"], body),
            art,
        )
        require(
            np.max(np.diff(s)) <= 0.050000001 and np.max(abs(f["k"])) <= 0.35000001, art
        )
        require(abs(f["yaw"][0]) < 1e-9 and np.linalg.norm(f["rear"][0]) < 1e-9, art)
        require(np.array_equal(u[f["idx64"]], at[1:]), art)
    refine = base / f"sweep_{mode}" / "paths" / file
    if refine.exists():
        with np.load(refine) as ff:
            require(ff["valid"].all(), art + " extra mask")
            keys = np.r_[u, ff["u"]]
            order = np.argsort(keys)
            require(np.all(np.diff(keys[order]) > 0), art)
            body = np.r_[body, ff["gap"] <= 0][order]
            native = np.r_[native, ff["native"]][order]
    for p, a in (("native", native), ("body", body)):
        require(
            flags(a)
            == tuple(int(gate[p + suffix]) for suffix in ("0", "_hit", "_again")),
            art + p,
        )
    if mode == "main":
        with np.load(
            base
            / "review_refs/paths"
            / (gate["label"] + "-%03d-original-s0.npz" % int(gate["step"]))
        ) as f:
            require(np.array_equal(f["native"][f["idx64"]], raw), art + " raw mask")
            require(
                bool(native[0]) == bool(f["native"][0])
                and bool(body[0]) == bool(f["body"][0]),
                art,
            )
    return len(body)


def verify(src, base=None):
    ev = src / "evidence"
    checksum = src / "SHA256SUMS"
    if checksum.exists():
        inventory = {line[66:]: line[:64] for line in checksum.read_text().splitlines()}
        files = {
            f.relative_to(src).as_posix()
            for f in src.rglob("*")
            if f.is_file() and f != checksum
        }
        require(files == set(inventory), "inventory mismatch")
        for k, v in inventory.items():
            require(digest(src / k) == v, k)
        print("SHA256SUMS verified", len(files))
    gate = rows(src / "gate.csv")
    keys = ("label", "step", "replicate")
    lookup = {tuple(r[k] for k in keys): r for r in gate}
    hist = {}
    for file in (ev / "audit_history").glob("*.csv"):
        for r in rows(file):
            require(r["stored"] == r["observed"], r)
        with np.load(file.with_suffix(".npz")) as z:
            hist[file.stem] = z["native"]
    require(sum(x.size for x in hist.values()) == 71680, "native masks")
    scope = rows(src / "tests/scope.csv")
    require(len(gate) == len(lookup) == 2016 and len(scope) == 1120, "coverage")
    config = json.loads((ev / "config.json").read_text())
    require(
        hashlib.sha256(
            json.dumps(config["config"], sort_keys=True).encode()
        ).hexdigest()[:16]
        == config["config_id"],
        "fingerprint",
    )
    counts = Counter()
    rejects = Counter()
    samples = []
    for mode in ["main", "extra"]:
        runs = rows(ev / mode / "runs.csv")
        require(len(runs) == (1120 if mode == "main" else 896), mode)
        for r in runs:
            row = lookup[tuple(r[k] for k in keys)]
            art = r["artifact"]
            f = ev / mode / "trials" / (art + ".json.gz")
            p = ev / mode / "paths" / (art + ".npz")
            require(digest(f) == r["trace_sha"] and digest(p) == r["path_sha"], art)
            trace = json.loads(gzip.decompress(f.read_bytes()))
            seed = "E01/v1/{}/{}/{}".format(r["label"][2:], r["step"], r["replicate"])
            expected = int.from_bytes(
                hashlib.sha256(seed.encode()).digest()[:8], "little"
            )
            require(
                expected == trace["seed"] == int(r["seed"])
                and trace["config"] == config["config"],
                art,
            )
            require(
                trace["input_sha"] == digest(ev / "snapshots" / (r["name"] + ".npz")),
                art,
            )
            v = trace["all_trials"]
            ids = [i for i, a in enumerate(v) if "J" in a]
            feasible = [i for i in ids if v[i]["feasible"]]
            require(
                len(v) == trace["trials"] == int(r["trials"])
                and len(ids) == int(r["valid"]),
                art,
            )
            require(
                len(trace["iterations"]) == 8
                and sum(a["kind"] == "sample" for a in v) == 128,
                art,
            )
            require(sum(a["kind"] == "repair" for a in v) == int(r["repair"]), art)
            rejects.update(a["reject"] for a in v if "reject" in a)
            for i in ids:
                a = v[i]
                cost = (
                    8 * a["static"]
                    + 4 * a["road"]
                    + a["clearance"]
                    + a["reference"]
                    + 0.1 * a["curvature"]
                    + 0.2 * a["curvature_change"]
                )
                j = 2 * a["hit_static"] + a["hit_road"] + cost / (1 + cost)
                require(
                    abs(j - a["J"]) < 1e-12 and abs(cost - a["A"]) < 1e-12,
                    art + " cost",
                )
            best = min(ids, key=lambda i: v[i]["J"])
            safe = min(feasible, key=lambda i: v[i]["J"])
            pick = int(r["selected"])
            require(
                trace["lowest"] == best == int(r["lowest_id"])
                and trace["feasible"] == safe == int(r["feasible_id"]),
                art + " cache",
            )
            require(
                v[best]["J"] == float(r["best_J"])
                and v[safe]["J"] == float(r["best_feasible"]),
                art,
            )
            require(
                v[pick]["J"] == float(r["J"])
                and pick == trace["selected"]
                and v[pick]["checked"]
                and v[safe]["checked"],
                art,
            )
            if v[0]["anchor"]:

                def rank(i, v=v):
                    a = v[i]
                    return (
                        a["recovery"]
                        + 0.25 * (a["recovery"] > a["first_span"] and a["onset"] > 0.2),
                        -a["minimum"],
                        a["J"],
                    )

                require(min(feasible, key=rank) == pick, art + " recovery")
            else:
                require(pick == safe, art + " lost feasible")
            counts["attempts"] += len(v)
            counts["repairs"] += int(r["repair"])
            counts["valid"] += len(ids)
            counts["selections"] += 1
            counts["recovery_over_min_J"] += int(safe != pick)
            counts["feasibility_over_min_J"] += int(safe != best)
            samples.append(float(r["solve_ms"]))
            with np.load(p) as g:
                at = g["at"]
                require(
                    len(at) == 65
                    and at[0] == 0
                    and at[-1] == g["u"][-1]
                    and np.all(np.diff(at) >= 0),
                    art + " coverage",
                )
                require(
                    g["valid"].all()
                    and not g["suspect"].any()
                    and np.all(np.diff(g["s"]) > 0),
                    art,
                )
                require(
                    np.linalg.norm(g["rear"][0]) < 1e-9 and abs(g["yaw"][0]) < 1e-9, art
                )
                require(
                    np.max(abs(g["offset"])) <= 1.50000001
                    and np.max(abs(g["kappa"])) <= 0.35000001,
                    art,
                )
                require(
                    int(row["margin_hit"]) == int((g["road"][1:] <= 0.5).any()), art
                )
            if base:
                raw = hist[r["label"]][int(r["step"])]
                counts["union_points"] += audit_points(base, mode, art, row, raw, at)
    print(dict(counts), dict(rejects), "ms", np.percentile(samples, [50, 95, 99, 100]))
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp)
        rebuild = src / "code/step_E/stomp_r2/export.py"
        if not rebuild.exists():
            rebuild = Path(__file__).parent / "stomp_r2/export.py"
        subprocess.run(
            [sys.executable, "-I", "-B", str(rebuild), str(src), str(target)],
            check=True,
        )
        for f in [target / "gate.csv", *sorted((target / "tables").glob("*.csv"))]:
            require(digest(f) == digest(src / f.relative_to(target)), f)
        res = subprocess.check_output(
            [
                sys.executable,
                "-B",
                str(src / "tests/audit/check_r2.py"),
                str(target / "gate.csv"),
            ]
        )
        require(
            json.loads(res) == json.loads((src / "gate_check.json").read_text()),
            "gate summary",
        )
        if (src / "REPORT.md").exists():
            report = (src / "REPORT.md").read_text()
            summary = json.loads(res)["summary"]
            for d in summary.values():
                for prefix, title in (("native", "原生越界"), ("body", "完整矩形触线")):
                    line = f"| {title} | {d[prefix + '_clear']} | {d[prefix + '_already_at_start']} | 0 | 0 | 0 | 0 | 0 |"
                    require(line in report, line)
            for v in [
                str(counts["attempts"]),
                str(counts["repairs"]),
                *(f"{x:.2f}" for x in np.percentile(samples, [50, 95, 99, 100])),
            ]:
                require(v in report.replace(",", ""), "report " + v)
    print(
        "PASS all attempts, winners, coverage, regenerated tables and independent gate checker"
    )


if __name__ == "__main__":
    verify(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)
