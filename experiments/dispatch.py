"""Serial group-level gate. Never re-run a drive in response to an evaluation error."""

import argparse
import os
import signal
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import ledger
from a_pilot.common import savej, readj
from environment import config, native_python
from release import HERE, METHODS, clean, pin, plan, preview, require
from school import LOCAL, doctor, exclusive
from tools.check_storage import inspect


def execute(cfg, rows, capture_only, revision):

    group = rows[0]["group"]
    mode = rows[0]["mode"]
    store = cfg["storage"]
    mount_id = inspect(store)["mount_id"]

    def guard():
        inspect(store, expected_id=mount_id)

    sha = clean()
    root = store["archive"] / mode / sha / group
    print("RUN", mode, group, root, "Resume with the same command", flush=True)
    with exclusive(store["archive"] / ".ae01.lock"), TemporaryDirectory() as tmp:
        guard()
        root.mkdir(exist_ok=True, parents=True)
        if mode == "FORMAL":
            ledger.bind(
                store["archive"] / mode / (group + ".lock.json"),
                dict(commit=sha, plan=pin(rows), root=pin(str(root))),
            )
        try:
            return run_locked(root, rows, cfg, guard, Path(tmp), capture_only, revision)
        except (Exception, KeyboardInterrupt) as exc:
            guard()
            incident = root / f"PARTIAL-interruption-{time.time_ns()}.json"
            remaining = [
                r["scene_id"]
                for r in rows
                if not any(
                    readj(p)["state"] == "CAPTURED"
                    for p in (root / "scenes" / r["key"]).glob("try-*/end.json")
                )
            ]
            ledger.publish(
                incident,
                dict(
                    status="PARTIAL",
                    kind=type(exc).__name__,
                    remaining=remaining,
                    action="Resolve the discrepancy, then resume with the identical command. Do not delete attempts.",
                ),
            )
            print("PARTIAL", incident, flush=True)
            raise


def run_locked(root, rows, cfg, guard, stage, capture_only, revision):
    from capture import record
    from deliver import finish

    group, mode = rows[0]["group"], rows[0]["mode"]
    health = doctor(cfg, stage, [rows[0]["world"]])
    guard()
    identity = dict(
        commit=clean(),
        group=group,
        mode=mode,
        plan=pin(rows),
        software=health["software"],
        protocol_id=rows[0]["protocol_id"],
        method_id=rows[0]["method_id"],
        location=pin(str(root)),
        configuration=pin(
            {k: {a: str(v) for a, v in d.items()} for k, d in cfg.items()}
        ),
    )
    ledger.bind(root / "identity.json", identity)
    ledger.bind(root / "dispatch.json", rows)
    log = root / "checks"
    log.mkdir(exist_ok=True)
    savej(log / f"{time.time_ns()}.json", health)

    def launch(job, row):
        record(job, row, cfg, health, stage, guard)

    records = []
    failed = 0
    for i, row in enumerate(rows, 1):
        if revision and row["revision"] != revision:
            continue
        print(f"{i}/{len(rows)}", row["key"], row["revision"], flush=True)
        prev = ledger.collect(root, row, pin(identity), guard, launch)
        records.append(prev)
        state = prev[-1][1]["state"]
        print(state, prev[-1][0].name, flush=True)
        failed += int(state != "CAPTURED")
    guard()
    if capture_only:
        require(not failed, "Inspect smoke failures, never replace a drive")
        return 0

    return finish(root, rows, records, health, guard)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("group", choices=tuple(METHODS))
    p.add_argument("--config", type=Path, default=LOCAL)
    p.add_argument(
        "--revision", choices=["26.01", "26.04"], help="Development capture only"
    )
    opt = p.add_mutually_exclusive_group()
    opt.add_argument("--dry-run", action="store_true")
    opt.add_argument("--smoke", action="store_true")
    opt.add_argument(
        "--collect-smoke",
        action="store_true",
        help="Only seal the two development recordings for release audit",
    )
    args = p.parse_args()
    if args.revision and not args.collect_smoke:
        p.error("--revision requires --collect-smoke")
    rows = plan(args.group, "SMOKE" if args.smoke or args.collect_smoke else "FORMAL")
    if args.dry_run:
        preview(rows)
        return 0
    cfg = config(args.config)
    os.environ["HF_HOME"] = str(cfg["host"]["hf_home"])
    binary = native_python(cfg["host"])
    if Path(sys.executable) != binary:
        os.execv(binary, [str(binary), "-B", str(HERE / "dispatch.py"), *sys.argv[1:]])
    return execute(cfg, rows, args.collect_smoke, args.revision)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    sys.exit(main())
