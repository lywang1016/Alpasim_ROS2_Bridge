"""Finish an active B-S1c project after losing only its parent Compose client.

Wait for native success. Never launch, alter the driver, or replace a missing
sample. The original launcher log, occupancy file and GPU file remain intact.
"""

import csv
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import native_run

from step_C.online_c02.local import G, P, read, require, save, sha


def run(job):
    label = "B-S1c"
    settings = read(job / "setup/verified.json")
    request = read(job / "request.json")
    project = settings["project"]
    require(
        job.parent == P / "runs" / label
        and request["label"] == label
        and settings["mode"] == "B"
        and not (job / "finished.json").exists(),
        "active S1c only",
    )
    cfg = job / "setup/compose-a.yaml"
    require(sha(cfg) == settings["compose_sha256"], "composition")
    dc = ["docker", "compose", "-p", project, "-f", str(cfg)]
    runtime = project + "-runtime-0-1"
    live = job / "live"
    monitor = G / "s1c_recovery"
    device = read(G / "host.json")["device"]
    require(device["uuid"] == settings["device"], "GPU")

    def state():
        return json.loads(
            subprocess.check_output(
                ["docker", "inspect", "-f", "{{json .State}}", runtime], text=True
            )
        )

    require(
        subprocess.check_output(
            [
                "docker",
                "inspect",
                "-f",
                '{{index .Config.Labels "com.docker.compose.project"}}',
                runtime,
            ],
            text=True,
        ).strip()
        == project,
        "project label",
    )
    print(project, job, "waiting for natural runtime completion", flush=True)
    with (monitor / "occupancy_resume.csv").open("x") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["time", "stage", "own_processes", "external_mib", "unresolved"]
        )
        while state()["Running"]:
            writer.writerow(
                [
                    time.strftime("%Y-%m-%d %H:%M:%S"),
                    project,
                    *native_run.gpu_counts(project, settings["device"]),
                ]
            )
            f.flush()
            time.sleep(4)
    final = state()
    save(
        monitor / "runtime_exit.json",
        {
            k: final[k]
            for k in ("Status", "StartedAt", "FinishedAt", "ExitCode", "OOMKilled")
        },
    )
    require(
        final["Status"] == "exited"
        and final["ExitCode"] == 0
        and not final["OOMKilled"],
        "native exit",
    )
    require(
        read(live / "complete.json")["steps"] == request["clock"]["nodes"] == 112,
        "actual terminal",
    )
    with (job / "compose_resume.log").open("xb") as f:
        subprocess.run(
            dc + ["logs", "--no-color", "--timestamps"],
            stdout=f,
            stderr=subprocess.STDOUT,
            check=True,
        )
    lines = (job / "compose_resume.log").read_text()
    require(
        "Session COMPLETED:" in lines and "Rollout FAILED:" not in lines,
        "rollout did not complete",
    )
    with (monitor / "stop.log").open("xb") as log:
        subprocess.run(
            dc + ["stop", "--timeout", "20"],
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    stop = time.time()

    def created(p):
        stamp = int(subprocess.check_output(["stat", "-c", "%W", str(p)]))
        require(stamp > 0, "missing birth time")
        return stamp

    compose = stop - created(job / "launch.log")
    gpu = job / "gpu.csv"
    for name in ("resume.csv", "occupancy_resume.csv"):
        shutil.copyfile(monitor / name, job / name)
    samples = list(csv.reader((job / "resume.csv").open()))
    resume = time.mktime(
        time.strptime(samples[0][0][:19], "%Y/%m/%d %H:%M:%S")
    ) + float("0." + samples[0][0].split(".")[-1])
    info = dict(
        label=label,
        project=project,
        initial_client_status=143,
        elapsed_method="host wall clock, floor of file birth (1s resolution) through sibling stop",
        native_exit=final["ExitCode"],
        original_samples=len(gpu.read_text().splitlines()),
        resumed_samples=len(samples),
        original_last_write_epoch=gpu.stat().st_mtime,
        first_resumed_epoch=resume,
        gap_between_samples_s=resume - gpu.stat().st_mtime,
        compose_s=compose,
        restart_driver=False,
        device_source="same GPU preflight; not a second idle probe",
    )
    save(job / "recovery.json", info)
    save(monitor / "recovery.json", info)
    native_run.evidence(job, dc, settings, compose, device)
    with (monitor / "down.log").open("xb") as log:
        subprocess.run(
            dc + ["down", "--timeout", "20"],
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    elapsed = time.time() - created(job)
    sealed = {
        str(path.relative_to(job)): sha(path)
        for path in sorted(job.rglob("*"))
        if path.is_file() and not path.is_symlink() and ".usdz" not in path.name
    }
    save(job / "sealed.json", sealed)
    save(
        job / "finished.json",
        dict(
            label=label,
            wall_s=elapsed,
            seal=sha(job / "sealed.json"),
            project=project,
            wall_clock_reconstructed=True,
        ),
    )
    print(label, "recovered", info, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
