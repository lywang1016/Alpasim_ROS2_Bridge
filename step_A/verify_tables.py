"""Check exported values independently, using aligned arrays and per-frame evidence."""

import math
from collections import Counter

import numpy as np
from a_pilot.common import require
from a_pilot.qc_restore import read_csv


def equal(value, target, field):
    ok = (
        value == ""
        if target is None
        else math.isclose(float(value), float(target), rel_tol=0, abs_tol=1e-9)
    )
    require(ok, f"{field}: {value} vs {target}")


def crosscheck(job, run, windows, phases):
    expected = job.timing["expected"]
    for col in (
        "expected_decisions",
        "decisions",
        "selected_confirmed",
        "sdk_count",
        "rng",
    ):
        equal(run[col], expected, col)
    equal(run["previous_checked"], expected - 1, "previous")
    equal(run["cold_start_without_plan"], 1, "cold_start")
    equal(run["official_U"], run["independent_U"], "U")
    require(
        run["native_status"] == job.native["status"]
        and run["passed"] == str(job.native["passed"])
        and run["failure_reason"] == (job.native["failure_reason"] or ""),
        "Exported driving outcome differs from native evaluation",
    )
    require(
        run["attempted_rollout"] == "True" and run["technical_failure"] == "False",
        "attempt",
    )
    with np.load(job.review / "aligned.npz", allow_pickle=False) as z:
        t, box, gt = z["t_us"], z["box"][:, :2], z["gt"][:, :2]
        require(len(t) == expected + 1 and np.all(np.diff(t) == 100000), "Clock")
        require(np.array_equal(z["origin_us"], t[:-1]), "Decision clock")
        require(z["wire_rig"].shape == (expected, 6, 64, 3), "K shape")
        ids = np.arange(expected), z["a_idx"]
        rig = z["rig"][:, :2]
        # The saved wire_rig array is local. Compare raw published protobuf hashes in a common frame.
        for row, idx in zip(read_csv(job.review / "decisions.csv"), ids[1], strict=True):
            digests = row["k_hashes"].split("|")
            require(len(digests) == 6 and digests[idx] == row["a_hash"], "Selected payload")
        for k, a in [
            ("plans", "a"),
            ("plans_q", "a_q"),
        ]:
            require(np.array_equal(z[k][ids], z[a]), "Published " + a)
        plans = z["plans"][ids][:, :, :2]
    ds = np.linalg.norm(np.diff(rig, axis=0), axis=1).sum()
    equal(run["traveled_m"], ds, "distance")
    equal(phases["full"]["exposure_km"], ds / 1000, "km")
    valid = {
        h: [i for i in range(len(t) - h) if np.isfinite(gt[i : i + h + 1]).all()]
        for h in (10, 20, 30, 64)
    }
    roots = valid[64]
    require(len(windows) == 4, "Four horizons")
    for w in windows:
        h = round(float(w["horizon_s"]) * 10)
        only = [i for i in valid[h] if i not in roots]
        for name, group in (("all", valid[h]), ("matched", roots), ("excluded", only)):
            equal(w[name + "_n"], len(group), name)
            if not group:
                equal(w[name + "_ADE_m"], None, "empty")
                continue
            err = np.array([plans[i, 1 : h + 1] - gt[i + 1 : i + 1 + h] for i in group])
            delta = box[group] - gt[group]
            length = np.linalg.norm(delta, axis=1)
            equal(w[name + "_t0_mean_m"], length.mean(), name + " start")
            for k, x in (("", err), ("displacement_", err - delta[:, None, :])):
                if name == "excluded" and k:
                    continue
                norms = np.linalg.norm(x, axis=2)
                equal(w[name + "_" + k + "ADE_m"], norms.mean(), "ADE")
                equal(w[name + "_" + k + "FDE_m"], norms[:, -1].mean(), "FDE")
            if name != "excluded":
                equal(w[name + "_t0_p95_m"], np.percentile(length, 95), "p95")
    with np.load(job.qc / "visibility.npz", allow_pickle=False) as data:
        valid = data["actor_mask"]
        poses = data["actor_states"]
        require(np.array_equal(valid, np.isfinite(poses).all(axis=2)), "Actor mask")
        slots = data["slots"]
        require(slots.shape == (len(roots), 85), "History window dimensions")
        require(
            np.array_equal(data["grid_us"][slots], t[roots, None] + np.arange(-20, 65) * 100000),
            "History clocks",
        )
        rr = read_csv(job.qc / "roots.csv")
        for r, i, m in zip(rr, roots, valid[slots], strict=True):
            equal(r["decision"], i, "Root index")
            equal(r["observations"], m.sum(), "Actor cells")
            equal(r["continuous"], m.all(axis=0).sum(), "Continuous")
    prox = read_csv(job.review / "proximity.csv")
    require(len(prox) == len(t), "TTC rows")
    contact = np.array([int(r["contacts"]) > 0 for r in prox])
    first = np.argmax(contact) if contact.any() else len(t)
    valid = np.array([r["ttc_valid"] == "True" for r in prox])
    censored = np.array([r["ttc_censored"] == "True" for r in prox])
    tau = np.array([float(r["ttc_xy_s"] or "nan") for r in prox])
    require(np.array_equal(np.isfinite(tau), valid & ~censored), "TTC inputs")
    low = tau < 1.5
    for phase, mask in {
        "full": np.ones_like(valid),
        "during_contact": contact,
        "outside_contact": ~contact,
        "before_first_contact": np.arange(len(t)) < first,
    }.items():
        r = phases[phase]
        equal(r["samples"], mask.sum(), "samples")
        equal(r["below_samples"], (mask & low).sum(), "low samples")
        mask = mask.copy()
        mask[-1] = False
        for f, v in {
            "valid_s": valid,
            "unknown_s": ~valid,
            "measured_s": np.isfinite(tau),
            "censored_s": censored,
            "below_s": low,
        }.items():
            val = None if f == "below_s" and not np.any(mask & valid) else (mask & v).sum() / 10
            equal(r[f], val, f)
    for key, prefix in (("pet", "pet"), ("executed_screen", "executed_pet")):
        hist = Counter(r["status"] for r in job.rec[key])
        equal(phases["full"][prefix + "_opportunities"], sum(hist.values()), prefix)
        for status, n in hist.items():
            equal(phases["full"][prefix + "_" + status], n, status)
        for event in job.rec[key]:
            if event["pet_s"] is not None:
                a, b = ("ego", "other") if event["status"] == "ego_first" else ("other", "ego")
                equal(event["pet_s"], event[b + "_enter_s"] - event[a + "_exit_s"], "PET")
                for k in (a, b):
                    equal(
                        event[k + "_exit_s"] - event[k + "_enter_s"],
                        event[k + "_samples"] / 10,
                        "occupancy",
                    )
    return {"run": job.label, "roots": len(roots), "snapshots": len(t), "passed": True}


def verify(jobs, output):
    run_rows = read_csv(output / "runs.csv")
    runs = {r["run_id"]: r for r in run_rows}
    require(len(runs) == len(run_rows), "Duplicate ID")
    samples = read_csv(output / "matched_windows.csv")
    exposure = read_csv(output / "exposure.csv")
    checks = read_csv(output / "checks.csv")
    results = []
    require(len(jobs) == len(runs), "Run count mismatch")
    for j in jobs:
        key = j.label
        status = [r for r in checks if r["run_id"] == key]
        require(
            len(status) >= j.gate["n"] and not any(r["impact"] == "阻断" for r in status),
            "QC",
        )
        phases = {r["phase"]: r for r in exposure if r["run_id"] == key}
        results.append(crosscheck(j, runs[key], [r for r in samples if r["run_id"] == key], phases))
    for r in exposure:
        if r["scope"] == "run":
            continue
        group = [
            a
            for a in exposure
            if a["scope"] == "run" and a["phase"] == r["phase"] and r["scene"] in (a["scene"], "ALL")
        ]
        equal(r["eligible_runs"], len(group), "Number of runs")
        for k in (
            "valid_s",
            "unknown_s",
            "censored_s",
            "elapsed_s",
            "measured_s",
            "below_samples",
        ):
            equal(r[k], sum(float(a[k]) for a in group), k)
        if r["phase"] == "full":
            km = sum(float(a["exposure_km"]) for a in group)
            equal(r["exposure_km"], km, "exposure km")
            for k in (
                "any_time",
                "onset_time",
                "ever_time",
                "pair",
                "pair_onset",
                "pair_ever",
            ):
                total = sum(int(a[k + "_count"]) for a in group)
                equal(r[k + "_count"], total, k)
                equal(r[k + "_per_1000km"], total * 1000 / km if km else None, k + " rate")
                equal(
                    r[k + "_km_per_event"],
                    km / total if total else None,
                    k + " inverse",
                )
    return results
