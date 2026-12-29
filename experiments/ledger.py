"""Append-only identities and attempts. Re-evaluation never re-drives a completed scene."""

import os
import time
import traceback
import uuid

from a_pilot.common import digest, readj, savej
from release import RELEASE, require


def publish(path, data):
    require(not path.exists(), "Refusing replacement " + path.name)
    tmp = path.with_name("." + path.name + "." + uuid.uuid4().hex)
    savej(tmp, data)
    with tmp.open("rb") as f:
        os.fsync(f.fileno())
    tmp.rename(path)


def bind(path, data):
    if path.exists():
        record = readj(path)
        require(
            record == data,
            "Identity drift at "
            + str(path)
            + " "
            + str([k for k in data if data[k] != record.get(k)]),
        )
    else:
        publish(path, data)


def allocation(root):
    return sum(
        p.stat().st_blocks * 512
        for p in root.rglob("*")
        if not p.is_symlink() and p.is_file()
    )


def proof(job):
    return {
        str(p.relative_to(job)): digest(p)
        for p in sorted(job.rglob("*"))
        if p.is_file() and not p.is_symlink()
    }


def check(job):
    attempt = job.parent
    seal = readj(attempt / "seal.json")
    result = readj(attempt / "end.json")
    require(result["seal_sha256"] == digest(attempt / "seal.json"), "modified seal")
    observed = proof(job)
    if seal != observed:
        changes = [
            k
            for k in sorted(seal.keys() | observed.keys())
            if seal.get(k) != observed.get(k)
        ]
        raise ValueError("Evidence changed: " + repr(changes[:10]))
    return result


def drive_evidence(job):
    return (
        (job / "live/no_output.json").exists()
        or (job / "returned.json").exists()
        or any((job / "native").glob("rollouts/*/*/rollout.asl"))
        or any((job / "trace").glob("model*.jsonl"))
        or any((job / "trace").glob("sdk_*.npz"))
        or (job / "live/choices.jsonl").exists()
    )


def close(attempt, state, reason):
    job = attempt / "raw"
    publish(attempt / "seal.json", proof(job))
    result = dict(
        state=state,
        reason=reason,
        end_ns=time.time_ns(),
        seal_sha256=digest(attempt / "seal.json"),
        allocated_bytes=allocation(job),
    )
    publish(attempt / "end.json", result)
    return result


def recover(attempt):
    job = attempt / "raw"
    if (attempt / "end.json").exists():
        return check(job)
    require((attempt / "start.json").exists(), "Incomplete claim; inspect attempt")
    if (job / "live/no_output.json").exists():
        state = "NO_VALID_OUTPUT"
    elif (job / "returned.json").is_file():
        state = "CAPTURED"
    elif drive_evidence(job):
        state = "REVIEW"
    else:
        state = "TECHNICAL"
    if (attempt / "seal.json").exists():
        require(readj(attempt / "seal.json") == proof(job), "Interrupted seal differs")
        publish(
            attempt / "end.json",
            dict(
                state=state,
                reason="interrupted at seal",
                end_ns=time.time_ns(),
                seal_sha256=digest(attempt / "seal.json"),
                allocated_bytes=allocation(job),
            ),
        )
        return check(job)
    return close(attempt, state, "interrupted")


def history(folder, row, identity, *, read_only=False):
    attempts = []
    for attempt in sorted(
        folder.glob("try-*"), key=lambda a: readj(a / "start.json")["start_ns"]
    ):
        data = readj(attempt / "start.json")
        require(
            data["row"] == row
            and data["run"] == identity
            and data["attempt_id"] == attempt.name,
            "attempt identity",
        )
        require(
            not attempts or attempts[-1][1]["state"] == "TECHNICAL",
            "duplicate terminal record",
        )
        require(
            data["retry_of"] == (attempts[-1][0].name if attempts else None),
            "broken retry chain",
        )
        if read_only:
            require((attempt / "end.json").is_file(), "Attempt is not sealed")
            result = check(attempt / "raw")
        else:
            result = recover(attempt)
        attempts.append((attempt, result))
    return attempts


def collect(root, row, identity, guard, run):
    guard()
    require(
        row["mode"] in ("FORMAL", "SMOKE"),
        "Synthetic jobs cannot enter the native scheduler",
    )
    folder = root / "scenes" / row["key"]
    receipts = root / "receipts" / row["key"]
    receipts.mkdir(parents=True, exist_ok=True)
    for receipt in receipts.glob("try-*"):
        attempt = folder / receipt.name
        require(
            attempt.is_dir()
            and digest(attempt / "start.json") == readj(receipt)["start"],
            "Missing or altered attempt " + receipt.name,
        )
        if (receipts / ("closed-" + receipt.name)).exists():
            require((attempt / "end.json").is_file(), "Missing end receipt")
    folder.mkdir(parents=True, exist_ok=True)
    bind(folder / "scene.json", row)
    previous = history(folder, row, identity)
    for prior, _ in previous:
        bind(receipts / prior.name, dict(start=digest(prior / "start.json")))
        bind(receipts / ("closed-" + prior.name), dict(end=digest(prior / "end.json")))
    while len(previous) < RELEASE["max_attempts"] and (
        not previous or previous[-1][1]["state"] == "TECHNICAL"
    ):
        guard()
        attempt = folder / ("try-" + uuid.uuid4().hex)
        temp = folder / ("." + attempt.name)
        (temp / "raw").mkdir(parents=True)
        publish(
            temp / "start.json",
            dict(
                row=row,
                run=identity,
                attempt_id=attempt.name,
                retry_of=previous[-1][0].name if previous else None,
                start_ns=time.time_ns(),
            ),
        )
        temp.rename(attempt)
        bind(receipts / attempt.name, dict(start=digest(attempt / "start.json")))
        job = attempt / "raw"
        try:
            run(job, row)
        except Exception as exc:
            guard()
            state = "REVIEW" if drive_evidence(job) else "TECHNICAL"
            if (job / "live/no_output.json").exists():
                state = "NO_VALID_OUTPUT"
            reason = type(exc).__name__
            detail = (
                str(exc)[:200]
                if isinstance(exc, (ValueError, RuntimeError))
                else reason
            )
            if any(
                v in detail.lower()
                for v in ("token", "http", "hf_", "bearer", "secret")
            ):
                detail = reason
            print("FAIL", attempt, reason, detail, flush=True)
            publish(
                attempt / "incident.json",
                dict(
                    where=[f.name for f in traceback.extract_tb(exc.__traceback__)],
                    kind=reason,
                    detail=detail,
                ),
            )
        else:
            reason = None
            state = "CAPTURED"
        guard()
        previous.append((attempt, close(attempt, state, reason)))
        bind(
            receipts / ("closed-" + attempt.name),
            dict(end=digest(attempt / "end.json")),
        )
    return previous
