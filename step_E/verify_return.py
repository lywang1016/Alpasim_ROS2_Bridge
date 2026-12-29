"""Read-only verifier for an extracted E01 bundle. Dependencies: Python 3 and numpy.
Does not import the optimizer, native runtime or the producer of the CSV files.
"""

import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sha_tree(root):
    expected = {}
    for item in (root / "SHA256SUMS").read_text().splitlines():
        h, rel = item.split("  ", 1)
        require(rel not in expected, "duplicate hash")
        expected[rel] = h
    actual = {
        str(p.relative_to(root)): digest(p)
        for p in root.rglob("*")
        if p.is_file() and p != root / "SHA256SUMS"
    }
    require(actual == expected, "manifest or content changed")
    return len(actual)


def idx(rows, fields):
    pairs = {tuple(r[k] for k in fields): r for r in rows}
    require(len(pairs) == len(rows), "duplicate keys")
    return pairs


def recompute(root):
    hist = idx(read(root / "evidence/historical_native.csv"), ["session", "step"])
    frames = idx(read(root / "evidence/events.csv"), ["session", "ts"])
    inputs = idx(read(root / "evidence/input/inputs.csv"), ["session", "step"])
    cases = {"S2": 112, "S4": 113, "S5": 112, "S1c": 111, "S3": 112}
    expected = {(g + "-" + s, str(i)) for g in "CB" for s, n in cases.items() for i in range(n)}
    require(len(inputs) == len(hist) == 1120 and len(frames) == 1130, "coverage")
    require({(r["label"], r["step"]) for r in inputs.values()} == expected, "nonterminal set")
    for label, n in [(g + "-" + s, n) for g in "CB" for s, n in cases.items()]:
        with np.load(root / f"evidence/audit_history/{label}.npz") as f:
            mask = f["native"]
        require(mask.shape == (n, 64), label)
        for r in (r for r in hist.values() if r["label"] == label):
            a = mask[int(r["step"])]
            require(
                int(r["stored"]) == int(r["observed"]) == (int(a.argmax()) + 1 if a.any() else 0),
                "native first",
            )
    main = idx(read(root / "tables/main.csv"), ["session", "step"])
    extra = idx(read(root / "tables/s5_all_seeds.csv"), ["session", "step", "replicate"])
    require(set(main) == set(inputs) == set(hist) and len(extra) == 1120, "complete main")
    for key, r in main.items():
        if r["run"] == "S5":
            require(extra.pop((*key, "0")) == r, "main seed")
    for mode, target in [("full", main), ("sensitivity", extra)]:
        src = root / "evidence" / mode
        raw = [json.loads(t) for t in (src / "decisions.jsonl").read_text().splitlines()]
        check_csv = read(src / "decisions.csv")
        require(len(raw) == len(check_csv) == len(target), "source count")
        geo = idx([r for f in src.glob("audit_*.csv") for r in read(f)], ["artifact"])
        trace = defaultdict(list)
        for r in read(src / "iterations.csv"):
            trace[r["artifact"]].append(r)
        seen = set()
        for b, source in zip(raw, check_csv, strict=True):
            require(
                {k: str(v) for k, v in b.items()} == {k: v for k, v in source.items() if v != ""},
                "source export",
            )
            sk = (b["session"], b["step"])
            key = sk if mode == "full" else (*sk, str(b["replicate"]))
            require(key not in seen, "repeat")
            seen.add(key)
            bind = inputs[sk]
            i = int(b["step"])
            require(
                (b["label"], b["step"]) in expected
                and all(b[k] == bind[k] for k in ("sha256", "label", "t0_us"))
                and bind["static_boxes"] == "0"
                and b["winner"] == bind["k"] == b["sent"] == hist[sk]["k"],
                "parent binding",
            )
            event = frames[b["session"], b["t0_us"]]
            bands = [
                (22, "00-21"),
                (23, "22"),
                (31, "23-30"),
                (36, "31-35"),
                (42, "36-41"),
                (53, "42-52"),
                (112, "53-111"),
            ]
            rebuilt = dict(
                source,
                source_first=hist[sk]["observed"],
                source_collision=hist[sk]["native_collision"],
                historical_offroad=event["offroad"],
                historical_collision=event["collision_any"],
                band=next(v for end, v in bands if i < end) if b["run"] == "S5" else "",
            )
            if mode == "sensitivity":
                require(b["replicate"] in range(1, 5) and b["run"] == "S5", "replicate")
                rebuilt.update(
                    {
                        k: v
                        for k, v in main[sk].items()
                        if k.startswith(("raw64", "zero"))
                        or k in ("merged", "start_yaw", "start_xy")
                    }
                )
            if b["status"] == "ok":
                h = hashlib.sha256(f"E01/v1/{b['run']}/{i}/{b['replicate']}".encode()).digest()
                require(int.from_bytes(h[:8], "little") == b["seed"], "seed mismatch")
                ident = b["artifact"]
                controls = trace.pop(ident)
                require(len(controls) == 8, "eight iterations")
                count = Counter()
                rejected = Counter()
                prev = b["zero_J"]
                valid = []
                better = 0
                for j, row in enumerate(controls):
                    require(
                        j == int(row["iteration"]) and prev == float(row["old"]) >= float(row["J"]),
                        "nonmonotone",
                    )
                    better += float(row["best_sample"]) < prev
                    prev = float(row["J"])
                    count[row["accepted"]] += 1
                    rejected.update(json.loads(row["rejected"]))
                    valid.append(int(row["valid"]))
                require(
                    prev == b["best_J"]
                    and int(prev < b["zero_J"]) == b["improved"]
                    and rejected == Counter(json.loads(b["reasons"]))
                    and sum(rejected.values()) == b["rejected"],
                    "search audit",
                )
                rebuilt.update(geo.pop((ident,)))
                rebuilt.update(
                    weighted=count["weighted"],
                    sample=count["sample"],
                    hold=count["hold"],
                    all_invalid=int(sum(valid) == 0),
                    min_valid=min(valid),
                    valid_draws=sum(valid),
                    invalid_draws=128 - sum(valid),
                    empty_rounds=valid.count(0),
                    sample_lower=better,
                )
                for stage in ("zero", "best"):
                    p = stage + "_"
                    loss = sum(
                        weight * b[p + k]
                        for k, weight in zip(
                            (
                                "static",
                                "road",
                                "clearance",
                                "reference",
                                "curvature",
                                "curvature_change",
                            ),
                            (8, 4, 1, 1, 0.1, 0.2),
                        )
                    )
                    tier = 2 * b[p + "hit_static"] + b[p + "hit_road"]
                    require(
                        abs(loss - b[p + "A"]) < 1e-10
                        and tier == b[p + "tier"]
                        and abs(tier + loss / (1 + loss) - b[p + "J"]) < 1e-10,
                        "fixed cost",
                    )
                    require(
                        int(rebuilt[stage + "eq_halo"]) == b[p + "hit_road"]
                        and b[p + "hit_static"] == 0
                        and float(rebuilt[stage + "dense_max_ds"]) <= 0.0500001,
                        "grid and spacing",
                    )
            normalized = {k: str(v) for k, v in rebuilt.items() if v != ""}
            actual = {k: v for k, v in target[key].items() if v != ""}
            require(
                normalized == actual, ("rebuilt mismatch", key, normalized.keys() ^ actual.keys())
            )
        require(seen == set(target) and not trace and not geo, "unused evidence")
    return list(main.values())


def aggregate(root, main):
    by = read(root / "tables/by_scene.csv")
    transitions = read(root / "tables/transitions.csv")
    require(len(by) == 13 and len(transitions) == 13 * 48, "summary rows")
    for row in by:
        g = row["scope"]
        sub = [r for r in main if g in ("ALL", r["label"], r["group"])]
        ok = [r for r in sub if r["status"] == "ok"]
        require(
            len(sub) == int(row["windows"])
            and len(ok) == int(row["ok"])
            and sum(int(r["improved"]) for r in ok) == int(row["J_drop"]),
            "summary support",
        )
        for t in (r for r in transitions if r["scope"] == g):
            a, b = (k + "_" + t["event"] for k in [t["reference"], t["test"]])
            counts = Counter(r[a] + r[b] for r in ok)
            require(
                [counts[k] for k in ("00", "10", "01", "11")]
                == [int(t[k]) for k in ("clear", "removed", "added", "persistent")],
                "transition counts",
            )
            for field, ref in [(a, "before"), (b, "after")]:
                require(sum(int(r[field]) for r in ok) == int(t[ref]) == int(row[field]), field)
        if g in ("ALL", "C", "B", "C-S5", "B-S5"):
            print(
                g,
                len(sub),
                "valid",
                len(ok),
                "lower J",
                row["J_drop"],
                "dense native",
                row["zerodense_native"],
                "->",
                row["bestdense_native"],
            )
    technical = read(root / "evidence/regression/technical_S4.csv")
    require(
        len(technical) == 384
        and [(int(r["k"]), int(r["tick"])) for r in technical if int(r["rm"])]
        == [(4, i) for i in range(43, 65)],
        "rm6",
    )
    smoke = read(root / "evidence/smoke/decisions.csv")
    require(len(smoke) == 46, "smoke count")
    index = idx(main, ["session", "step"])
    for r in smoke:
        source = index[r["session"], r["step"]]
        require(all(r[k] == source[k] for k in r if k not in ("ms", "total_ms")), "smoke repeat")


def geometry(root, main):
    cases = read(root / "cases/index.csv")
    index = idx(main, ["session", "step"])
    for c in cases:
        r = index[c["session"], c["step"]]
        with np.load(root / "cases" / c["geometry"]) as a, np.load(root / "cases" / c["path"]) as p:
            require(
                np.allclose(p["reference"][0], p["rear"][0]) and abs(p["heading"][0]) < 1e-8,
                "fixed initial pose",
            )
            for pre in ("raw64", "zero64", "best64", "zeroeq", "besteq", "zerodense", "bestdense"):
                first = 0 if pre.endswith("64") else 1
                gap, grid, s, off = [
                    a[pre + "_" + k][first:] for k in ("gap", "grid", "s", "native")
                ]
                ds = np.diff(np.r_[0.0, s])
                require(math.isclose(min(gap), float(r[pre + "_min_m"]), abs_tol=1e-9), "min gap")
                for kind, mask in [
                    ("touch", gap <= 0),
                    ("vector", gap <= 0.5),
                    ("raw", grid == 0),
                    ("halo", grid <= 0.5),
                    ("native", off),
                ]:
                    k = pre + "_" + kind
                    require(
                        int(mask.any()) == int(r[k])
                        and math.isclose(float(np.sum(ds[mask])), float(r[k + "_m"]), abs_tol=1e-8),
                        k,
                    )
    print("case arrays", len(cases))


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    print("hashed files", sha_tree(folder))
    main = recompute(folder)
    aggregate(folder, main)
    geometry(folder, main)
    print(
        "PASS. Rebuilt 1120 primary decisions and 896 supplemental runs, including 46 smoke matches."
    )
