#!/usr/bin/env python3
"""Offline AE01 contract checks. No simulator, account, network or third-party packages."""
import argparse
import csv
import hashlib
import io
import json
import math
import re
import statistics
import sys
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "contract"
MAN = "pai_curated_val_441.csv"
DIGEST = "67ac9b0239fdae5cd16736f36193afe2cf07602df0bb54ecdf4c2f98629726ce"
GROUPS = "ABCDE"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def as_csv(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline="")))


def parse(data):
    def pairs(items):
        out = dict(items)
        check(len(out) == len(items), "duplicate JSON key")
        return out

    def reject(c):
        raise ValueError(f"invalid JSON number {c}")
    return json.loads(data, object_pairs_hook=pairs, parse_constant=reject)


def reference():
    spec = parse((ROOT / "freeze.json").read_bytes())
    data = (ROOT / MAN).read_bytes()
    fields = (ROOT / "fields.csv").read_bytes()
    check(sha(data) == DIGEST == spec["manifest_sha256"], "manifest digest")
    check(sha(fields) == spec["fields_sha256"], "column dictionary digest")
    rows = as_csv(data)
    check(Counter(r["revision"] for r in rows) == {"26.01": 177, "26.04": 264}, "split")
    check(Counter(r["split"] for r in rows) == {"validation": 220, "test": 221}, "split labels")
    check(len({r["scene_id"] for r in rows}) == len({r["uuid"] for r in rows}) == 441, "scene keys")
    fields = as_csv(fields)
    index = {r["column"] for r in fields if r["mode"] == "录入"}
    check(len(index) == 183 and len({r["column"] for r in fields}) == 217, "workbook columns")
    return spec, rows, index


def check_scenes(rows, baseline, group):
    check(len(rows) == 441, f"{group} has {len(rows)} rows")
    expected = {r["scene_id"]: r for r in baseline}
    seen = set()
    for r in rows:
        name = r["scene_id"]
        check(name in expected and name not in seen, f"unexpected or duplicate {name}")
        seen.add(name)
        check(r["group"] == group, f"{name} wrong group")
        for key in ["uuid", "revision"]:
            check(r[key] == expected[name][key], f"{name} wrong {key}")


def real(x):
    return type(x) in (int, float) and math.isfinite(x)


def close(a, b, col):
    check(real(a) and math.isclose(a, b, abs_tol=1e-8, rel_tol=1e-8), f"{col} != {b}")


def pct(samples, p):
    # Linear interpolation on sorted samples at rank p*(n-1).
    j = p * (len(samples) - 1)
    lo, hi = math.floor(j), math.ceil(j)
    return samples[lo] + (j - lo) * (samples[hi] - samples[lo])


def verify_zip(z):
    names = z.namelist()
    check(len(names) == len(set(names)), "duplicate member")
    for name in names:
        check(name and not name.startswith("/") and ".." not in name.split("/") and
              "\\" not in name and not re.match("^[A-Za-z]:", name), "bad path")
    files = {i.filename for i in z.infolist() if not i.is_dir()}
    required = {"README.md", "run.json", "master_row.json", "field_audit.json", "scenes.jsonl",
                "attempts.csv", "checks.json", "cost.json", MAN, "SHA256SUMS"}
    check(required <= files, f"missing {required - files}")
    hashes = {}
    for line in z.read("SHA256SUMS").decode().splitlines():
        digest, name = line.split("  ", 1)
        check(name not in hashes and name in files, "bad checksum index")
        hashes[name] = digest
    check(set(hashes) == files - {"SHA256SUMS"}, "incomplete checksum index")
    for name, digest in hashes.items():
        check(sha(z.read(name)) == digest, f"bad SHA256 {name}")
    check(hashes[MAN] == DIGEST, "wrong manifest")
    return hashes


def verify_package(path, spec, baseline, cols, synthetic=False):
    with zipfile.ZipFile(path) as z:
        verify_zip(z)
        run, row, audit, qc, cost = [parse(z.read(f"{n}.json")) for n in
                                     ("run", "master_row", "field_audit", "checks", "cost")]
        scenes = [parse(line) for line in z.read("scenes.jsonl").splitlines() if line.strip()]
        attempts = as_csv(z.read("attempts.csv"))
        check(attempts and cost and z.read("README.md").strip(), "empty evidence")
    g = run["group"]
    check(g in spec["groups"] and run["method"] == spec["groups"][g], "method")
    check(run["schema"] == spec["schema"] and run["status"] == "COMPLETE", "schema/status")
    check(run["mode"] == ("SYNTHETIC" if synthetic else "FORMAL"), "wrong mode")
    check(run["native_commit"] == spec["native_commit"] and run["model_sdk_commit"] ==
          spec["model_sdk_commit"], "native or SDK revision")
    check(re.fullmatch(r"[0-9a-f]{40}", run["bridge_commit"]), "bridge commit")
    check(run["source_manifest_sha256"] == DIGEST, "manifest digest")
    check(qc["coverage_ok"] is True and qc["official_score_ok"] is True and
          qc["access_ok"] is True and qc["cost_ok"] is True, "required QC missing")
    check(set(row) == set(audit) == cols, "expected exact 183 columns in row and audit")
    check(row["V"] is None and row["EY"] is None, "human review must remain pending")
    for col in cols:
        item = audit[col]
        check(item.get("source") and item.get("rule"), f"{col} missing source/rule")
        if row[col] is None:
            check(item.get("reason"), f"{col} null without reason")
        else:
            check(real(row[col]) or (isinstance(row[col], str) and row[col].strip()),
                  f"{col} invalid value")
    for col, name in [("GL", "protocol_id"), ("GM", "manifest_id")]:
        check(row[col] and row[col] == run[name], f"{col} inconsistent")
    check(row["GK"] and row["W"] and row["U"], "provenance")
    if g in ("C", "E"):
        check(row["U"] == "未来真值", "wrong input label")
    check_scenes(scenes, baseline, g)
    ids = {(r["scene_id"], r["attempt_id"]) for r in attempts}
    check(len(ids) == len(attempts) and all(r["group"] == g and r["scene_id"] in
          {s["scene_id"] for s in baseline} and r["attempt_id"] for r in attempts),
          "invalid attempt ledger")
    for s in scenes:
        name = s["scene_id"]
        check((name, s["attempt_id"]) in ids and s["valid"] is True, f"unresolved {name}")
        check(s["score_verified"] is True and real(s["official_u"]) and
              0 <= s["official_u"] <= 1, f"U {name}")
        close(s["recomputed_u"], s["official_u"], name)
        for k in ("collision", "fault", "offroad", "early_end"):
            check(type(s[k]) is bool, f"{k} missing {name}")
        check(not s["fault"] or s["collision"], f"fault without collision {name}")
        check(isinstance(s["driver_rpc_ms"], list) and
              all(real(t) and t >= 0 for t in s["driver_rpc_ms"]), f"RPC {name}")
    samples = sorted(t for s in scenes for t in s["driver_rpc_ms"])
    check(samples, "no timings")
    counts = dict(N=177, O=264, P=441, T=0, FH=len(samples), FI=sum(t > 100 for t in samples),
                  AO=sum(s["fault"] or s["offroad"] for s in scenes))
    for col, k in [("AL", "collision"), ("AM", "fault"), ("AN", "offroad"), ("R", "early_end")]:
        counts[col] = sum(s[k] for s in scenes)
    for col, n in counts.items():
        check(type(row[col]) is int and row[col] == n, f"{col} != {n}")
    close(row["X"], statistics.fmean(s["official_u"] for s in scenes), "X")
    close(row["FJ"], statistics.fmean(samples), "FJ")
    for col, p in (("FK", .5), ("FL", .95), ("FM", .99)):
        close(row[col], pct(samples, p), col)
    return g, run["mode"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options = p.add_mutually_exclusive_group()
    options.add_argument("--plans", type=Path, help="directory with dry-run A.csv through E.csv")
    options.add_argument("--package", type=Path, help="one FORMAL return zip")
    options.add_argument("--synthetic", type=Path, help="one SYNTHETIC test zip only")
    args = p.parse_args()
    spec, base, cols = reference()
    print("Contract checked: 441 scenes (177 + 264), 183 input fields")
    if args.plans:
        keys = set()
        for g in GROUPS:
            rows = as_csv((args.plans / f"{g}.csv").read_bytes())
            check_scenes(rows, base, g)
            for row in rows:
                key = row["key"]
                check(key and key not in keys, f"{g} missing or duplicate dispatch key")
                keys.add(key)
        print(f"A-E plans checked: {len(keys)} unique keys (5 x 441). No simulation executed.")
    elif args.package or args.synthetic:
        g, mode = verify_package(args.package or args.synthetic, spec, base, cols,
                                 synthetic=bool(args.synthetic))
        print(f"{mode} {g}: structure and selected aggregates checked. Not manual approval.")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        sys.exit(f"FAIL {type(error).__name__}: {error}")
