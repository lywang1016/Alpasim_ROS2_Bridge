"""Observed samples only. Account for the gap when the original client was interrupted."""

import numpy as np

from step_C.online_c02.local import read, require, rows


def samples(job):
    a = np.atleast_2d(np.loadtxt(job / "gpu.csv", delimiter=","))
    if (job / "recovery.json").exists():
        proof = read(job / "recovery.json")
        b = np.atleast_2d(np.loadtxt(job / "resume.csv", delimiter=",", usecols=(1, 2)))
        require(
            len(b) == proof["resumed_samples"] and len(a) == proof["original_samples"],
            "recovered counters",
        )
        a = np.concatenate([a, b])
    return a


def telemetry(job, cost):
    if not (job / "recovery.json").exists():
        cost.update(host_recovery=False, wall_basis="launcher_monotonic")
        return
    a = samples(job)
    proof = read(job / "recovery.json")
    audit = rows(job / "occupancy.csv") + rows(job / "occupancy_resume.csv")
    cost.update(
        host_recovery=True,
        wall_basis=proof["elapsed_method"],
        gap_between_samples_s=proof["gap_between_samples_s"],
        gpu_samples=len(a),
        gpu_used_peak_MiB=a[:, 0].max(),
        gpu_busy_mean_pct=a[:, 1].mean(),
        gpu_external_max_MiB=max(float(z["external_mib"]) for z in audit),
        gpu_unresolved=max(int(z["unresolved"]) for z in audit),
    )
