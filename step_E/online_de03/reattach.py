"""Observe a still running Compose project after the launcher process was interrupted."""

import csv
import json
from pathlib import Path
import subprocess
import sys
import time

from environment import output
from step_C.online_c02.local import P, G, read, save, sha, require
from native_run import gpu_counts


def attach(job):
    conf = read(job / "setup/verified.json")
    project = conf["project"]
    gpu = conf["device"]
    require(
        job.parent.parent == P / "runs"
        and sha(job / "setup/compose-a.yaml") == conf["compose_sha256"]
        and not (job / "finished.json").exists(),
        "scope",
    )
    runtime = project + "-runtime-0-1"
    require(
        output(
            "docker",
            "inspect",
            "-f",
            '{{index .Config.Labels "com.docker.compose.project"}}',
            runtime,
        )
        == project,
        "wrong project",
    )
    base = job / "recovery"
    base.mkdir()
    receipt = dict(
        runtime=runtime,
        prior_last_gpu=(job / "gpu.csv").stat().st_mtime,
        prior_last_audit=(job / "occupancy.csv").stat().st_mtime,
        prior_last_log=(job / "launch.log").stat().st_mtime,
        resumed=time.time(),
    )
    save(base / "resume.json", receipt)
    with (
        (base / "gpu.csv").open("x") as stats,
        (base / "occupancy.csv").open("x") as audit,
    ):
        obs = subprocess.Popen(
            [
                "nvidia-smi",
                "--id=" + gpu,
                "--query-gpu=memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
                "-l",
                "1",
            ],
            stdout=stats,
        )
        try:
            watcher = subprocess.Popen(
                ["docker", "wait", runtime], stdout=subprocess.PIPE, text=True
            )
            while watcher.poll() is None:
                csv.writer(audit).writerow(
                    [
                        time.strftime("%Y-%m-%d %H:%M:%S"),
                        project,
                        *gpu_counts(project, gpu),
                    ]
                )
                audit.flush()
                try:
                    watcher.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
            require(
                watcher.returncode == 0 and obs.poll() is None, "watcher or sampler"
            )
            result = int(watcher.stdout.read().strip())
        finally:
            obs.terminate()
            obs.wait(timeout=10)
    state = json.loads(output("docker", "inspect", "-f", "{{json .State}}", runtime))
    save(
        base / "runtime_exit.json",
        dict(
            time=time.time(),
            exit=result,
            started=state["StartedAt"],
            finished=state["FinishedAt"],
            oom=state["OOMKilled"],
        ),
    )
    require(
        state["ExitCode"] == result == 0 and not state["OOMKilled"],
        "actual runtime exit",
    )


if __name__ == "__main__":
    attach(Path(sys.argv[1]))
