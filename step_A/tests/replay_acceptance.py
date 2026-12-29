"""Opt-in offline replay of A01R. Set PYTHONPATH to the checkout under test."""

import argparse
import csv
import json
import shutil
from pathlib import Path
from unittest.mock import patch

import serial
from a_pilot.common import digest, one, readj, require, savej
from experiment import fingerprint


def stage(src, archive, cache, *, rebuild=False):
    """Copy files, never follow input links for writes. Rebind only private cache paths."""
    task = readj(src / "attempt.json")["task"]
    job = serial.parent(archive, task) / src.name
    omit = {"manifest.json", "complete.json", ".complete.part", "failure.json"}
    if rebuild:
        omit.update(("evaluation.json", "report", "aggregation", "geometry", "qc", "tables", "lfs"))
    job.mkdir(parents=True)
    for f in sorted(src.rglob("*")):
        rel = f.relative_to(src)
        if rel.parts[0] in omit:
            continue
        out = job / rel
        if f.is_symlink():
            target = f.resolve(strict=True)
            if target.is_relative_to(src):
                out.symlink_to(job / target.relative_to(src))
            else:
                require(target.name == task["scene"]["uuid"] + ".usdz", "Unexpected external link")
                asset = cache / target.name
                if not asset.exists():
                    shutil.copyfile(target, asset)
                out.symlink_to(asset)
        elif f.is_dir():
            out.mkdir()
        else:
            shutil.copyfile(f, out)
    for f in job.rglob("*"):
        require(f.resolve(strict=True).is_relative_to(cache.parent), "Link outside scratch")
        if f.is_file():
            require(
                f.stat().st_nlink == 1 and not f.samefile(src / f.relative_to(job)), "Shared inode"
            )
    setup = job / "setup/verified.json"
    meta = readj(setup)
    asset = cache / Path(meta["cache"]).name
    require(digest(asset) == meta["asset_sha256"], "USDZ copy mismatch")
    meta["cache"] = str(asset)
    setup.write_text(json.dumps(meta))
    if (job / "launch.json").exists():
        launch = readj(job / "launch.json")
        launch["asset"]["path"] = str(asset)
        (job / "launch.json").write_text(json.dumps(launch))
    return job, task


def baseline(sources, archive, cache):
    src = sources["S5"]
    record = readj(src / "attempt.json")
    require(record["task"]["identity"]["protocol"] == fingerprint(), "Wrong reference version")
    require(readj(src / "failure.json")["stage"] == "publish", "Expected publish rejection")
    stored = serial.files(src)
    del stored["failure.json"]
    require(stored == readj(src / "manifest.json"), "Original file set differs")
    job, task = stage(src, archive, cache)
    try:
        serial.publish(job, task, lambda: None)
    except ValueError as exc:
        require(str(exc) == "Evaluation identity or gate differs", "Wrong original rejection")
        error = str(exc)
    else:
        raise AssertionError("Reference code unexpectedly accepted S5")
    done, issues = serial.scan(archive, [task], record["software"])
    require(not done and len(issues) == 1 and not (job / "complete.json").exists(), "Old scan")
    prior = {}
    for label, other in sources.items():
        if label != "S5":
            # verify is read-only. Use the original paths to check the historical manifest.
            old = serial.verify(other, readj(other / "attempt.json")["task"], record["software"])
            prior[label] = {"score": old["score"], "native_status": old["native_status"]}
    return {
        "protocol": fingerprint(),
        "error": error,
        "verified": len(done),
        "issues": issues,
        "other_receipts": prior,
    }


def replay(sources, archive, cache, native):
    from evaluate import evaluate

    runs, tasks = {}, []
    software = readj(sources["S5"] / "attempt.json")["software"]
    for label in ("S5", "S4", "S1c", "S2", "S3", "R1"):
        src = sources[label]
        print("REPLAY", label, flush=True)
        if label == "S4":
            first = one((d for d in src.parent.glob("attempt-*") if d != src), "S4 launch failure")
            failed, task = stage(first, archive, cache)
            shutil.copyfile(first / "failure.json", failed / "failure.json")
            require(
                "address pools have been fully subnetted" in (failed / "launch.log").read_text()
                and not list(failed.rglob("*.asl")),
                "Wrong S4 startup failure",
            )
            done, issues = serial.scan(archive, [task], software)
            require(not done and one(issues, "startup failure")["stage"] == "native", "S4 failure")
            try:
                serial.publish(failed, task, lambda: None)
            except ValueError as exc:
                require("Technical failure" in str(exc), "Unexpected rejection")
            else:
                raise AssertionError("Failed launch was published")
        job, task = stage(src, archive, cache, rebuild=True)
        tasks.append(task)
        result = evaluate(job, job, native, cache, job / "plan")
        saved = readj(src / "evaluation.json")
        require(all(result[k] == v for k, v in saved.items()), f"Original fields changed: {label}")
        prior = readj(src / "report/summary.json")
        current = readj(job / "report/summary.json")
        for key in ("score", "events", "motion", "plan", "execution"):
            require(prior[key] == current[key], f"Report changed: {label}/{key}")
        for name in ("windows", "controls", "pairs", "decisions", "plan-metrics"):
            rel = f"report/{name}.csv"
            require(digest(src / rel) == digest(job / rel), f"Table changed: {label}/{name}")
        receipt = serial.publish(job, task, lambda: None)
        accepted = serial.verify(job, task, software)
        require(
            receipt == readj(job / "complete.json") and receipt["status"] == "verified",
            "Missing standard receipt",
        )
        with (job / "tables/runs.csv").open(newline="") as f:
            row = one(csv.DictReader(f), "run table")
        with (src / "tables/runs.csv").open(newline="") as f:
            old_row = one(csv.DictReader(f), "old run table")
        require(
            all(row[k] == v for k, v in old_row.items() if k not in ("status", "reason")),
            "Changed historical run metrics",
        )
        name = row["status"]
        if label == "S5":
            require(
                not accepted["passed"]
                and accepted["failure_reason"] == "offroad"
                and accepted["score"] == accepted["recomputed_U"] == 0
                and name == "有效驾驶失败",
                "Lost S5 failure",
            )
        elif label == "S4":
            require(
                accepted["passed"]
                and accepted["score"] == 0.7944834808290125
                and accepted["score_end_s"] == 5.9
                and "fault" in row["full_events"]
                and name == "有效驾驶",
                "S4 window or label",
            )
        else:
            require(accepted["passed"] and accepted["score"] == 1, "Normal driving regression")
        runs[label] = {
            k: accepted[k]
            for k in (
                "native_status",
                "passed",
                "failure_reason",
                "n_failed_rollouts",
                "score",
                "recomputed_U",
                "max_error",
                "score_frames",
                "score_end_s",
                "decisions",
                "candidates",
                "dist_traveled_m",
                "offroad_or_collision_at_fault",
                "event_counts",
                "rng",
                "selected",
            )
        }
        runs[label].update(
            receipt=receipt,
            gate=readj(job / "qc/gate.json"),
            old_label=old_row["status"],
            label=name,
            full_events=row["full_events"],
            contacts=current["score"]["after_handover"]["collision_any"],
            fault=current["score"]["after_handover"]["fault"],
            offroad=current["score"]["after_handover"]["offroad"],
        )
        print("VERIFIED", label, accepted["score"], flush=True)

    # Preserve historical keys. Supply only the dev subset as the reporting universe.
    ids = [t["scene"]["scene_id"] for t in tasks if t["identity"]["replicate_id"] == 1]
    require(len(set(ids)) == len(ids) == 5, "Expected five independent scenes")
    phase = "A01R_DIAGNOSTIC"
    scan = serial.scan
    dev = serial.inventory()[2]

    def scan_with_smokes(root, requested, software):
        if requested[0]["phase"] == "smoke":
            return {"mock-26.01": {}, "mock-26.04": {}}, []
        return scan(root, requested, software)

    with (
        patch.object(serial, "PHASES", (phase,)),
        patch.object(serial, "inventory", return_value=(ids, ids, dev)),
    ):
        state = serial.progress(archive, tasks, phase, software)
        health = {"mount+quota": {"mount_id": "mock"}, "software": software}
        with (
            patch("serial.inspect"),
            patch("serial.scan", scan_with_smokes),
            patch("serial.attempt", side_effect=AssertionError("Unexpected run")) as attempt,
        ):
            serial.dispatch(
                {"storage": {"archive": archive}}, health, "resume", tasks, phase, "offline", False
            )
            attempt.assert_not_called()
    done = state.pop("records")
    require(state["verified"] == 6 and not state["pending_keys"], "Resume queue")
    require(one(state["attempt_issues"], "S4 failed attempt")["stage"] == "native", "Retry count")
    require(state["PAI441"]["U"] == (3 + runs["S4"]["score"]) / 5, "Five scene mean")
    require(state["Edge875"]["complete_rounds"][0]["incidents"] == 1, "Offroad dropped")
    pair = {(label, 1): done[tasks[i]["key"]] for i, label in [(0, "S5"), (2, "S1c")]}
    stats = serial.aggregate(pair, ["S5", "S1c"], ["S5", "S1c"])
    require(stats["PAI441"]["U"] == 0.5, "Lost zero score")
    return {
        "runs": runs,
        "progress": state,
        "pair": stats,
        "code": fingerprint(),
        "resume_calls": attempt.call_count,
        "historical_protocol": tasks[0]["identity"]["protocol"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("scratch", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--baseline", action="store_true")
    mode.add_argument("--native", type=Path)
    args = parser.parse_args()
    raw = args.batch.resolve(strict=True) / "raw"
    work = args.scratch.resolve()
    require(not work.is_relative_to(raw.parent), "Scratch must be outside A01R")
    work.mkdir(mode=0o700)
    archive, cache = work / "archive", work / "cache"
    archive.mkdir()
    cache.mkdir()
    with (raw / "jobs.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    sources = {r["run"]: (raw / r["job_dir"]).resolve(strict=True) for r in rows}
    require(len(rows) == 6 and all(p.is_relative_to(raw) for p in sources.values()), "Batch paths")
    if args.baseline:
        evidence = baseline(sources, archive, cache)
    else:
        evidence = replay(sources, archive, cache, args.native.resolve(strict=True))
    savej(work / "evidence.json", evidence)
    print("PASS", work / "evidence.json")


if __name__ == "__main__":
    main()
