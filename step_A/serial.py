"""Serial attempts and verified, immutable receipts on a single persistent volume."""

import csv
import fcntl
import json
import os
import statistics
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from a_pilot.common import digest, one, readj, require, savej
from acceptance import scoring_rows, verified_score
from experiment import PHASES, ROOT, fingerprint, inventory, pin, smoke
from tools.check_storage import inspect


def gate(job):
    status = readj(job / "qc/gate.json")
    require(
        status["passed"] is True
        and status["failed"] == []
        and status["report"] == "report"
        and status["review_sha256"] == digest(job / status["report"] / "summary.json"),
        "QC gate failed or report digest differs",
    )


def parent(archive, task):
    return (
        archive
        / ("smoke" if task["phase"] == "smoke" else "formal")
        / task["identity"]["protocol"]
        / task["key"]
    )


def mkdir_under(root, folder):
    for part in folder.relative_to(root).parts:
        require(part not in ("..", "."), "Invalid archive path")
        root = root / part
        require(not root.is_symlink(), "Refusing linked archive directory")
        root.mkdir(exist_ok=True)


@contextmanager
def exclusive(archive):
    fd = os.open(archive / ".step-A.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "r+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def begin(archive, task, software, plan_hash):
    root = parent(archive, task)
    mkdir_under(archive, root)
    attempts = sorted(root.glob("attempt-*"))
    require(not any((d / "complete.json").exists() for d in attempts), "Already accepted")
    job = root / ("attempt-" + str(time.time_ns()) + "-" + uuid.uuid4().hex[:8])
    job.mkdir()
    savej(
        job / "attempt.json",
        dict(
            task=task,
            software=software,
            plan=plan_hash,
            attempt=job.name,
            replaces=attempts[-1].name if attempts else None,
        ),
    )
    return job


def files(job, sync=False):
    result = {}
    for f in sorted(job.rglob("*")):
        key = f.relative_to(job).as_posix()
        if key in ("manifest.json", "complete.json", ".complete.part"):
            continue
        if f.is_symlink():
            require(f.resolve(strict=True).is_file(), "Broken output link")
            result[key] = dict(target=os.readlink(f))
        elif not f.is_dir():
            require(f.is_file(), "Unexpected special file " + key)
            if sync:
                with f.open("rb") as stream:
                    os.fsync(stream.fileno())
            result[key] = dict(bytes=f.stat().st_size, sha256=digest(f))
    return result


def verify(job, task, software=None, receipt=None):
    require(not (job / "failure.json").exists(), "Technical failure recorded for this attempt")
    gate(job)
    record = readj(job / "attempt.json")
    require(
        task["key"] == pin(task["identity"])
        and record["task"] == task
        and job.name == record["attempt"],
        "Attempt identity drift",
    )
    if software is not None:
        require(software == record["software"], "Software/device mismatch. Review before reuse")
    if receipt is None:
        receipt = readj(job / "complete.json")
    require(
        receipt["manifest"] == digest(job / "manifest.json")
        and receipt["key"] == task["key"]
        and receipt["attempt"] == job.name
        and receipt["status"] == "verified",
        "Invalid completion",
    )
    expected = readj(job / "manifest.json")
    require(
        receipt["files"] == len(expected)
        and receipt["bytes"] == sum(x.get("bytes", 0) for x in expected.values()),
        "Completion totals differ from manifest",
    )
    require(
        files(job) == expected,
        "Stored file size, hash or link mismatch. Preserve and inspect accepted attempt",
    )
    result = readj(job / "evaluation.json")
    require(
        result["scene_id"] == task["scene"]["scene_id"]
        and result["gate_sha256"] == digest(job / "qc/gate.json"),
        "Evaluation identity or gate differs",
    )
    require(
        all(
            result[k] and result[k] == receipt[k]
            for k in ("run_uuid", "aggregate_run_uuid", "rollout_id", "asl_sha256")
        ),
        "Missing runtime identities",
    )
    asl = one((job / "native").glob("rollouts/*/*/rollout.asl"), "original ASL")
    require(
        asl.parent.name == result["rollout_id"]
        and result["asl_sha256"] == expected[str(asl.relative_to(job))]["sha256"],
        "Wrong native source",
    )
    parquet = str(asl.with_name("metrics.parquet").relative_to(job))
    for k in (
        "native/aggregate/results-summary.json",
        "aggregation/results-summary.json",
        "report/sources.json",
        "report/official-original.json",
        "report/windows.csv",
        "launch.json",
        "setup/verified.json",
        "setup/containers.json",
        "trace/evidence.json",
        "trace/model-loaded.json",
        "report/aligned.npz",
        "qc/visibility.npz",
        "tables/runs.csv",
        "tables/resources.csv",
        parquet,
    ):
        require(k in expected and expected[k].get("bytes", 0) > 0, "Missing data: " + k)
    launch = readj(job / "launch.json")
    require(type(launch["exit_code"]) is int and launch["exit_code"] == 0, "Native launch failed")
    sources = readj(job / "report/sources.json")
    require(
        sources["asl"]["sha256"] == result["asl_sha256"]
        and sources["parquet"]["sha256"] == expected[parquet]["sha256"]
        and sources["summary"]["sha256"]
        == expected["native/aggregate/results-summary.json"]["sha256"]
        == expected["report/official-original.json"]["sha256"],
        "Native source digest differs from evaluation",
    )
    for name, sha in sources["trace_sha256"].items():
        require(
            expected.get("trace/" + name, {}).get("sha256") == sha,
            "Missing or changed trace: " + name,
        )
    for name, source in sources.items():
        if name.startswith("run_file/"):
            path = "native/" + name.removeprefix("run_file/")
            require(
                path in expected and expected[path].get("sha256") == source["sha256"],
                "Missing or changed native input: " + path,
            )
    original = readj(job / "native/aggregate/results-summary.json")
    evidence = verified_score(
        original,
        readj(job / "aggregation/results-summary.json"),
        readj(job / "report/summary.json")["score"],
        result["run_uuid"],
        scoring_rows(job / "report"),
    )
    require(
        original["rollouts"][0]["scene_key"]
        == asl.parent.parent.name
        == task["identity"]["scene_id"] + "@t0=" + task["identity"]["start"]
        and pin(evidence) == pin({k: result[k] for k in evidence}),
        "Evaluation score, identity or driving outcome differs from evidence",
    )
    trace = [k for k in expected if k.startswith("trace/sdk_") and k.endswith(".npz")]
    n = result["decisions"]
    require(
        type(n) is int
        and n > 0
        and n == launch["expected_driven_steps"]
        and len(trace) == n == result["selected"] == result["rng"]
        and result["links"] == 22 * n
        and result["candidates"] == 6 * n
        and result["calibration_count"] == 6,
        "Incomplete decisions",
    )
    meta = readj(job / "setup/verified.json")
    asset = Path(meta["cache"])
    require(
        meta["clip"] == result["scene_id"]
        and meta["expected"] == n
        and launch["asset"]["sha256"] == meta["asset_sha256"]
        and meta["common"] == task["identity"]["protocol"]
        and meta["replicate_id"] == task["identity"]["replicate_id"]
        and asset.stem == task["scene"]["uuid"] == task["identity"]["asset_uuid"]
        and digest(asset) == meta["asset_sha256"],
        "Asset/protocol mismatch",
    )
    return dict(result, attempt=job.name, software=record["software"], manifest=receipt["manifest"])


def publish(job, task, guard):
    guard()
    require(not any(job.parent.glob("attempt-*/complete.json")), "Duplicate completion")
    require(not (job / "failure.json").exists(), "Technical failure recorded for this attempt")
    listing = files(job, sync=True)
    savej(job / "manifest.json", listing)
    result = readj(job / "evaluation.json")
    receipt = dict(
        status="verified",
        key=task["key"],
        attempt=job.name,
        manifest=digest(job / "manifest.json"),
        files=len(listing),
        bytes=sum(x.get("bytes", 0) for x in listing.values()),
        **{k: result[k] for k in ("run_uuid", "aggregate_run_uuid", "rollout_id", "asl_sha256")},
    )
    with (job / "manifest.json").open("rb") as f:
        os.fsync(f.fileno())
    guard()
    verify(job, task, receipt=receipt)
    guard()
    staged = job / ".complete.part"
    savej(staged, receipt)
    with staged.open("rb") as stream:
        os.fsync(stream.fileno())
    require(readj(staged) == receipt, "Receipt failed readback")
    require(not any(job.parent.glob("attempt-*/complete.json")), "Duplicate completion")
    guard()
    staged.rename(job / "complete.json")
    directory = os.open(job, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    require(readj(job / "complete.json") == receipt, "Unconfirmed receipt")
    guard()
    return receipt


def scan(archive, tasks, software=None):
    accepted = {}
    failures = []
    seen = set()
    for t in tasks:
        key = t["key"]
        require(key not in seen and key == pin(t["identity"]), "Duplicate or invalid key")
        seen.add(key)
        path = parent(archive, t)
        require(path.resolve() == path, "Unexpected archive link")
        for job in sorted(path.glob("attempt-*")):
            require(job.is_dir() and not job.is_symlink(), "Unexpected attempt path")
            if (job / "complete.json").is_file():
                require(key not in accepted, "Duplicate accepted attempts")
                accepted[key] = verify(job, t, software)
            else:
                f = job / "failure.json"
                failures.append(
                    dict(
                        key=key,
                        attempt=job.name,
                        stage=readj(f)["stage"] if f.exists() else "incomplete",
                    )
                )
    for field in ("run_uuid", "asl_sha256"):
        require(
            len({v[field] for v in accepted.values()}) == len(accepted), "Reused raw record across keys"
        )
    require(
        len({(v["run_uuid"], v["rollout_id"]) for v in accepted.values()}) == len(accepted),
        "Reused session",
    )
    require(len({v["software"] for v in accepted.values()}) <= 1, "Mixed machine environments")
    return accepted, failures


def aggregate(records, pai, edge):
    def complete(ids, rep):
        rows = [records[(s, rep)] for s in ids if (s, rep) in records]
        return rows if len(rows) == len(ids) else []

    u = {}
    km = []
    for rep in (1, 2, 3):
        rows = complete(pai, rep)
        if rows:
            u[rep] = statistics.fmean(r["score"] for r in rows)
        rows = complete(edge, rep)
        if rows:
            distance = sum(r["dist_traveled_m"] for r in rows) / 1000
            incidents = sum(r["offroad_or_collision_at_fault"] for r in rows)
            km.append(
                dict(
                    rep=rep,
                    total_km=distance,
                    incidents=incidents,
                    km_per_incident=distance / incidents if incidents else None,
                )
            )
    ratios = [r["km_per_incident"] for r in km]
    full = len(km) == 3 and None not in ratios
    return dict(
        PAI441=dict(
            complete_rounds=u,
            U=statistics.fmean(statistics.fmean(records[(s, i)]["score"] for i in u) for s in pai)
            if u
            else None,
        ),
        Edge875=dict(
            complete_rounds=km,
            mean=statistics.fmean(ratios) if full else None,
            sample_std=statistics.stdev(ratios) if full else None,
        ),
    )


def progress(archive, tasks, phase, software=None):
    todo = [t for t in tasks if PHASES.index(t["phase"]) <= PHASES.index(phase)]
    done, failures = scan(archive, todo, software)
    rows = {
        (t["scene"]["scene_id"], t["identity"]["replicate_id"]): done[t["key"]]
        for t in todo
        if t["key"] in done
    }
    require(len(rows) == len(done), "Repeat collision")
    pai, edge, _ = inventory()
    pending = [t for t in todo if t["key"] not in done]
    return dict(
        through=phase,
        verified=len(done),
        expected=len(todo),
        prior_missing=sum(t["phase"] != phase for t in pending),
        pending_keys=[t["key"] for t in pending],
        attempt_issues=failures,
        **aggregate(rows, pai, edge),
        records=done,
    )


def attempt(data, health, task, plan_hash, guard, fetch):
    from assets import acquire
    from native_run import prepare, execute
    from evaluate import evaluate

    repo = data["host"]["native"]
    storage = data["storage"]
    guard()
    require(task["identity"]["protocol"] == fingerprint(), "Code changed after freeze")
    job = begin(storage["archive"], task, health["software"], plan_hash)
    print("ATTEMPT", job, flush=True)
    start = time.monotonic()
    stage = "asset"
    try:
        savej(job / "health.json", health)
        asset = acquire(repo, storage["usdz"], task["scene"], fetch, guard)
        stage = "configuration"
        guard()
        begin_launch = time.monotonic()
        settings = prepare(repo, data["host"]["hf_home"], job, task, asset, health["GPU"]["uuid"])
        stage = "native"
        execute(job, settings, guard)
        savej(
            job / "launch.json",
            dict(
                exit_code=0,
                wall_s=time.monotonic() - begin_launch,
                expected_driven_steps=settings["expected"],
                asset=asset,
                adapter_sha256=digest(ROOT / "native_run.py"),
                manifest_sha256=digest(job / "native/scene-manifest.yaml"),
            ),
        )
        stage = "evaluation"
        guard()
        result = evaluate(job, job, repo, storage["usdz"], job / "plan")
        with (job / "tables/resources.csv").open(newline="") as f:
            usage = one(csv.DictReader(f), "resource row")
        stage = "storage"
        require(task["identity"]["protocol"] == fingerprint(), "Source changed during attempt")
        savej(job / "duration.json", dict(through_evaluation_s=time.monotonic() - start))
        receipt = publish(job, task, guard)
        print(
            json.dumps(
                dict(
                    score=result["score"],
                    native_status=result["native_status"],
                    passed=result["passed"],
                    failure_reason=result["failure_reason"],
                    score_frames=result["score_frames"],
                    gate="PASS",
                    decisions=result["decisions"],
                    candidates=result["candidates"],
                    peak_MiB=usage["gpu_used_peak_MiB"],
                    elapsed_s=time.monotonic() - start,
                    readback=receipt,
                )
            ),
            flush=True,
        )
    except BaseException as exc:
        guard()
        if not (job / "complete.json").exists():
            savej(
                job / "failure.json",
                dict(stage=stage, kind=type(exc).__name__, elapsed_s=time.monotonic() - start),
            )
        raise


def dispatch(data, health, command, tasks, phase, plan_hash, fetch):
    storage = data["storage"]
    archive = storage["archive"]

    def guard():
        return inspect(storage, expected_id=health["mount+quota"]["mount_id"])

    guard()
    with exclusive(archive):
        guard()
        if command == "smoke":
            dev = list(inventory()[2])
            if tasks[0]["scene"]["scene_id"] == dev[1]:
                prior, _ = scan(archive, [smoke(dev[0])], health["software"])
                require(len(prior) == 1, "Accept 26.01 first")
            done, _ = scan(archive, tasks, health["software"])
            require(not done, "Smoke already accepted")
            queue = tasks
        else:
            samples = [smoke(s) for s in inventory()[2]]
            smokes, _ = scan(archive, samples, health["software"])
            require(
                len(smokes) == 2, "Both development releases require verified technical receipts"
            )
            status = progress(archive, tasks, phase, health["software"])
            require(status["prior_missing"] == 0, "Complete preceding phase first")
            queue = [t for t in tasks if t["phase"] == phase and t["key"] in status["pending_keys"]]
            if command == "run":
                require(
                    not any(parent(archive, t).exists() for t in tasks if t["phase"] == phase),
                    "Phase already started. Use resume",
                )
        for task in queue:
            guard()
            if (archive / ".pause-A").exists():
                print("PAUSED before", task["key"])
                return
            attempt(data, health, task, plan_hash, guard, fetch)
        print("Finished requested scope", len(queue))
