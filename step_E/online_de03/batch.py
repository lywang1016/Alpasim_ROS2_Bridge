"""Resume only sealed checks or missing runs, without replacing an earlier drive."""

import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(os.environ["P"])
ORDER = tuple(g + "-" + r for g in "ED" for r in ("S2", "S4", "S5", "S1c", "S3"))


def stage(name, label):
    cmd = [sys.executable, "-u", "-B", "-m", "step_E.online_de03." + name, label]
    start = time.time_ns()
    key = f"{label}-{name}-{start}"
    print(datetime.datetime.now().isoformat(), key, flush=True)
    log = ROOT / "log" / (key + ".log")
    with log.open("x") as f:
        status = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    (ROOT / "attempts" / (key + ".json")).write_text(
        json.dumps(
            dict(command=cmd, start=start, end=time.time_ns(), log=str(log), rc=status),
            indent=2,
        )
    )
    if status:
        print(log.read_text(errors="replace")[-1100:], flush=True)
        raise RuntimeError(key)


def known_stop(label, path):
    faults = list(path.glob("run-*/live/fault_*.npz"))
    if len(faults) != 1 or not label.startswith("D-"):
        return False
    job = faults[0].parents[1]
    if "step_E.path_cost.spatial.Rejected: reverse segment" not in (
        job / "launch.log"
    ).read_text(errors="replace"):
        return False
    seal = ROOT / "reviews" / label / job.name / "stop_seal.json"
    if not seal.exists():
        stage("stop_seal", label)
    stage("stop", label)
    return True


def run(args):
    for label in ORDER:
        path = ROOT / "runs" / label
        final = ROOT / "reviews" / label / "gate.json"
        if not final.exists():
            finished = list(path.glob("*/finished.json"))
            if not finished and not known_stop(label, path):
                if path.exists() and list(path.glob("run-*")) and args.retry != label:
                    raise RuntimeError(
                        "inspect existing attempt before --retry " + label
                    )
                try:
                    stage("launch", label)
                except RuntimeError:
                    if not known_stop(label, path):
                        raise
            if not final.exists():
                (done,) = path.glob("*/finished.json")
                if (done.parent / "live/no_output.json").exists():
                    stage("failure", label)
                else:
                    stage("validate", label)
        gate = json.loads(final.read_text())
        if gate["label"] != label or gate["status"] not in {
            "PASS",
            "NO_VALID_OUTPUT",
            "ISOLATED_FAULT",
        }:
            raise RuntimeError(gate)
        print(
            label,
            gate["status"],
            gate["nodes"],
            gate["intervals"],
            gate.get("pilot"),
            flush=True,
        )
        if label == args.until:
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--retry", choices=ORDER)
    parser.add_argument("--until", choices=ORDER, default=ORDER[-1])
    with (ROOT / "log/batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(parser.parse_args())
