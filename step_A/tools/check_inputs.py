#!/usr/bin/env python3
"""Read-only checks for the approved inputs. No network or simulation."""

import argparse
import csv
import hashlib
import json
import subprocess
import tempfile
import sys
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path, git_blob=False):
    h = hashlib.sha1() if git_blob else hashlib.sha256()
    if git_blob:
        h.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as f:
        for part in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def check_manifest(lock):
    root = BASE / "manifests"
    for name, fingerprint in lock["manifest_sha256"].items():
        require(digest(root / name) == fingerprint, f"Unexpected manifest bytes: {name}")

    def rows(name):
        with (root / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    def table(name, n):
        data = rows(name)
        by_id = {r["scene_id"]: r for r in data}
        require(
            len(by_id) == len(data) == len({r["uuid"] for r in data}) == n,
            f"Check duplicate rows or missing IDs in {name}",
        )
        return by_id

    pai = table("pai_curated_val_441", 441)
    edge = table("edge_public_875", 875)
    pool = table("fit_dev_pool_1070", 1070)
    dev = table("smoke_dev", 2)
    common = pai.keys() & edge.keys()
    public = {**pai, **edge}
    require(len(common) == 173 and all(pai[k] == edge[k] for k in common), "Suite overlap mismatch")
    require(
        Counter(r["revision"] for r in pai.values()) == {"26.01": 177, "26.04": 264},
        "PAI revisions mismatch",
    )
    require(all(r["revision"] == "26.01" for r in edge.values()), "Edge revision mismatch")
    require(not pool.keys() & public.keys(), "Fit/dev clip also used in evaluation")
    require(
        len({r["uuid"] for r in [*pool.values(), *public.values()]}) == 2213, "Asset identity conflict"
    )
    require(
        all(pool.get(k) == r and r["split"] == "train" for k, r in dev.items())
        and {r["revision"] for r in dev.values()} == {"26.01", "26.04"},
        "Smoke samples must come from the development pool",
    )
    seen = set()
    for i, row in enumerate(rows("rollout_plan_DRAFT"), start=1):
        sid = row["scene_id"]
        item = public[sid]
        rep = int(row["replicate"])
        phase = (
            ("P1" if sid in pai else "P2")
            if rep == 1
            else ("P3", "P4")[rep - 2]
            if sid in edge
            else ("P5_optional", "P6_optional")[rep - 2]
        )
        require(
            row["order"] == str(i)
            and row["phase"] == phase
            and row["status"] == "DRAFT_NO_LAUNCH"
            and rep in (1, 2, 3)
            and row["uuid"] == item["uuid"]
            and row["revision"] == item["revision"]
            and row["report_PAI441"] == str(int(sid in pai))
            and row["report_Edge875"] == str(int(sid in edge))
            and (sid, rep) not in seen,
            f"Invalid draft row {i}",
        )
        seen.add((sid, rep))
    require(len(seen) == 3429, "Incomplete shared draft")
    print("PASS  441 + 875 - 173 = 1143 public clips | pool 1070 | dev probes 2 | 3429 draft rows")


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def check_native(root, lock):
    root = root.expanduser().resolve(strict=True)
    require(Path(git(root, "rev-parse", "--show-toplevel")).resolve() == root, "Use native repo root")
    require(git(root, "rev-parse", "HEAD") == lock["native_commit"], "Native commit mismatch")
    for rel, expected in lock["native_files_sha256"].items():
        require(digest(root / rel) == expected, f"Native file mismatch: {rel}")
    print(f"PASS  native commit and {len(lock['native_files_sha256'])} locked files")
    # Other working tree changes are reported separately. Never reset them.
    with tempfile.TemporaryDirectory(prefix="a-lfs-") as storage:
        changes = git(
            root,
            "-c",
            f"lfs.storage={storage}",
            "--no-optional-locks",
            "status",
            "--porcelain",
            "--untracked-files=normal",
        )
    if changes:
        print("REVIEW  local native changes present, resolve in a separate checkout before running")
        raise ValueError("Native tree has local changes")


def check_nav(root, lock):
    folder = root.expanduser() / "data/nav/v5_anonymized"
    for shard, expected in lock["nav_lfs_pointer_git_oids"].items():
        f = folder / f"route_indices_{shard}.json"
        size = f.stat().st_size
        with f.open("rb") as stream:
            require(
                not stream.read(40).startswith(b"version https://git-lfs."), f"LFS pointer: {f.name}"
            )
        payload = (
            f"version https://git-lfs.github.com/spec/v1\noid sha256:{digest(f)}\nsize {size}\n".encode()
        )
        git_oid = hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest()
        require(git_oid == expected, f"Navigation shard mismatch: {f.name}")
    print("PASS  V5 navigation LFS content (256 shards)")


def check_weights(folder, lock):
    for name, meta in lock["model_snapshot"].items():
        f = folder.expanduser() / name
        require(meta["algorithm"] in {"git_blob_sha1", "sha256"}, "Unknown digest scheme")
        require(
            f.stat().st_size == meta["bytes"]
            and digest(f, meta["algorithm"] == "git_blob_sha1") == meta["digest"],
            f"Weight snapshot mismatch: {name}",
        )
    print("PASS  Edge snapshot (12 files)")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native", type=Path, help="Also verify the official checkout")
    p.add_argument("--nav", action="store_true", help="Also verify materialized LFS routes")
    p.add_argument("--weights", type=Path, help="Also verify the pinned model snapshot directory")
    args = p.parse_args()
    if args.nav and not args.native:
        p.error("--nav requires --native")
    lock = json.loads((BASE / "config/reference.lock.json").read_text(encoding="utf-8"))
    check_manifest(lock)
    if args.native:
        check_native(args.native, lock)
    if args.nav:
        check_nav(args.native, lock)
    if args.weights:
        check_weights(args.weights, lock)
    print("Input audit only. No runtime, GPU, school storage or release approval implied.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, IndexError, KeyError, subprocess.SubprocessError) as exc:
        sys.exit(f"FAILED  {exc}")
