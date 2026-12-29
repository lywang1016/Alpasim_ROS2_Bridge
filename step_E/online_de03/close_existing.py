"""Finalize a still-running job after its outer CLI exited. Never starts or restarts services."""

import datetime as dt
import json
from pathlib import Path
import subprocess
import sys
import time

from environment import device, output
import native_run
from step_C.online_c02.local import P, read, save, sha, require
from .batch import ORDER


def finish(job):
    label = job.parent.name
    req = read(job / "request.json")
    conf = read(job / "setup/verified.json")
    project = conf["project"]
    path = job / "setup/compose-a.yaml"
    require(
        job.parent.parent == P / "runs"
        and label in ORDER
        and label == req["label"]
        and sha(path) == conf["compose_sha256"]
        and not (job / "sealed.json").exists(),
        "unrecognized project",
    )
    base = job / "recovery"
    recovery = read(base / "resume.json")
    dc = ["docker", "compose", "-p", project, "-f", str(path)]
    runtime = recovery["runtime"]
    require(runtime == project + "-runtime-0-1", "different runtime")
    begin = time.time_ns()
    (original_log,) = (P / "log").glob(label + "-launch-*.log")
    start = int(original_log.stem.split("-")[-1])
    require(str(job) in original_log.read_text(), "wrong attempt")
    tick = base / "runtime_exit.json"
    print("Waiting for existing runtime exit", runtime, flush=True)
    while not tick.exists():
        if (P / "PAUSE").exists() or time.time_ns() - begin > 1200e9:
            raise RuntimeError("inspect the original project")
        time.sleep(0.5)
    outcome = read(tick)
    state = json.loads(output("docker", "inspect", "-f", "{{json .State}}", runtime))
    require(
        state["Status"] == "exited"
        and state["ExitCode"] == outcome["exit"] == 0
        and state["FinishedAt"] == outcome["finished"]
        and not state["OOMKilled"]
        and (job / "live/complete.json").is_file(),
        "unsuccessful runtime",
    )
    # Only this exact project, bound to the overlay, session and output directory.
    actual = json.loads(output("docker", "inspect", "-f", "{{json .Mounts}}", runtime))
    require(
        any(
            m["Source"] == str(job / "extension") and m["Destination"] == "/opt/de03"
            for m in actual
        ),
        "different job directory",
    )
    require(
        set(output(*dc, "ps", "-a", "--services").split()) == set(conf["images"]),
        "unexpected services",
    )
    require(
        all(
            int(output("docker", "inspect", "-f", "{{.RestartCount}}", cid)) == 0
            for cid in output(*dc, "ps", "-a", "-q").split()
        ),
        "unexpected service restart",
    )
    stamp = output("stat", "-c", "%w", str(job / "gpu.csv"))
    launched = dt.datetime.fromisoformat(stamp).timestamp()
    with (base / "stop.log").open("xb") as log:
        subprocess.run(
            dc + ["stop", "--timeout", "20"],
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    ended = time.time()
    with (base / "docker.log").open("xb") as log:
        subprocess.run(
            dc + ["logs", "--no-color", "--timestamps"],
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    info = device(conf["device"])
    native_run.evidence(job, dc, conf, ended - launched, info)
    with (base / "down.log").open("xb") as log:
        subprocess.run(
            dc + ["down", "--timeout", "20"],
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    closed = time.time_ns()
    elapsed = closed / 1e9 - (job / "request.json").stat().st_mtime
    save(
        base / "support.json",
        dict(
            label=label,
            project=project,
            launcher_exit=143,
            sampler_gap_s=recovery["resumed"] - recovery["prior_last_gpu"],
            sampling_restart=recovery["resumed"],
            last_external_audit=recovery["prior_last_audit"],
            last_launcher_log=recovery["prior_last_log"],
            host_device_capture="after own services stopped",
            runtime_restarts=0,
            compose_begin_file="gpu.csv birth time",
            compose_start=launched,
            compose_stop=ended,
            compose_s=ended - launched,
            wall_source="request.json mtime through reattached down",
            wall_s=elapsed,
            raw_log="launch.log plus recovery/docker.log (overlap)",
            control_retry=False,
        ),
    )
    index = {
        str(f.relative_to(job)): sha(f)
        for f in sorted(job.rglob("*"))
        if f.is_file() and not f.is_symlink() and ".usdz" not in f.name
    }
    save(job / "sealed.json", index)
    save(
        job / "finished.json",
        dict(
            label=label,
            wall_s=elapsed,
            project=project,
            seal=sha(job / "sealed.json"),
            monitor_reattached=True,
        ),
    )
    save(
        P / "attempts" / (original_log.stem + ".json"),
        dict(
            command=[
                sys.executable,
                "-u",
                "-B",
                "-m",
                "step_E.online_de03.launch",
                label,
            ],
            start=start,
            end=round(recovery["prior_last_log"] * 1e9),
            log=str(original_log),
            rc=143,
            end_source="approximate, last attached log update",
        ),
    )
    save(
        P / "attempts" / f"{label}-close_existing-{begin}.json",
        dict(
            command=[
                sys.executable,
                "-B",
                "-u",
                "-m",
                "step_E.online_de03.close_existing",
                str(job),
            ],
            label=label,
            start=begin,
            end=time.time_ns(),
            log=str(base / "support.json"),
            rc=0,
        ),
    )
    print("SAME SESSION SEALED", label, len(index), elapsed, flush=True)


if __name__ == "__main__":
    finish(Path(sys.argv[1]))
