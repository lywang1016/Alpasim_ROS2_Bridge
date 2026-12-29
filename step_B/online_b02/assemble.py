"""Merge only sealed tables. A and C are historic drives in the same predefined clocks."""

import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

from step_C.online_c02.datasets import ROLES, X, stream
from step_C.online_c02.local import (
    O,
    P,
    RUNS,
    a_job,
    load,
    read,
    require,
    rows,
    sha,
    write,
)
from step_C.online_c02.validate import job_for

from .batch import LABELS
from .telemetry import telemetry

OLD = Path(os.environ["OLD"])
BASIC = ("choices", "controls", "scores", "diagnostics", "events", "motion")
CHECKS = ("geometry", "replay_check")
SINGLES = dict(clocks="clock", outcomes="result", coverage="coverage", costs="cost")


def job_path(group, run):
    if group == "A":
        return a_job(run)
    if group == "C":
        (path,) = (OLD / "runs" / ("C-" + run)).glob("*/finished.json")
        return path.parent
    return job_for(group + "-" + run)


def array_hash(x):
    digest = hashlib.sha256()
    digest.update(str((x.dtype.str, x.shape)).encode())
    digest.update(x.tobytes(order="C"))
    return digest.hexdigest()


def inputs(clock, choice):
    group, run = clock["group"], clock["run"]
    job = job_path(group, run)
    t = int(clock["first"])
    source = stream(job, "inputs")[t]["hashes"]
    pack = job / "trace" / f"sdk_{t}.npz"
    x = load(pack)
    require(sha(pack) == choice["sdk_sha256"], "first sample integrity")
    requested = (
        clock["requested_seed"] if group == "A" else read(job / "request.json")["seed"]
    )
    require(int(choice["seed"]) == int(clock["actual_seed"]), "actual session seed")
    result = dict(
        label=clock["label"],
        group=group,
        run=run,
        session=clock["session"],
        t0_us=t,
        request=requested,
        seed=choice["seed"],
        sdk_sha256=choice["sdk_sha256"],
        edge=choice["edge"],
        winner=choice["winner"],
        sent=choice["sent"],
        inputs_sha=hashlib.sha256(
            json.dumps(source, sort_keys=True).encode()
        ).hexdigest(),
        **source,
        **{k + "_sha": array_hash(v) for k, v in x.items()},
    )
    for k in range(6):
        result["plan_" + str(k)] = array_hash(
            np.c_[x["xyz"][k], x["rot"][k].reshape(64, 9)]
        )
    return result


def pair(data):
    results = []
    for run in RUNS:
        subset = {
            key: {r["group"]: r for r in data[key] if r["run"] == run}
            for key in SINGLES
        }
        c = subset["clocks"]
        vals = subset["outcomes"]
        for col in (
            "scene",
            "asset_sha",
            "world_sha",
            "first",
            "last",
            "actual_seed",
            "source_last",
            "planned_last",
        ):
            require(len({str(z[col]) for z in c.values()}) == 1, (run, col))
        require(
            np.ptp([float(z["gt_line_m"]) for z in vals.values()]) < 1e-6,
            "reference length",
        )
        p = dict(
            run=run,
            role=ROLES[run],
            scene=c["B"]["scene"],
            first_us=c["B"]["first"],
            evaluation_end_us=c["B"]["last"],
            intervals=c["B"]["intervals"],
        )
        for group in "ABC":
            for category in ("outcomes", "costs"):
                for k, v in subset[category][group].items():
                    if k not in ("label", "group", "run"):
                        p[group + "_" + k] = v
        for g in "AC":
            for k in (
                "U_common",
                "net_along_gt_m",
                "progress_scored",
                "jerk_rms_mps3",
                "a_rms_mps2",
            ):
                p["B_minus_" + g + "_" + k] = float(vals["B"][k]) - float(vals[g][k])
        results.append(p)
    return results


def risk(label, src, review):
    choices = rows(src / "choices.csv")
    scores = rows(src / "scores.csv")
    ref = rows(review / "recorded.csv")
    obs = rows(src / "visibility.csv")
    group, run = label.split("-")
    details = []
    for i, c in enumerate(choices):
        pred = scores[6 * i : 6 * i + 6]
        gt = ref[6 * i : 6 * i + 6]
        key = {
            k: c[k]
            for k in (
                "group",
                "run",
                "session",
                "step",
                "t0_us",
                "terminal",
                "edge",
                "winner",
                "sent",
            )
        }
        edge, b = int(c["edge"]), int(c["winner"])
        oracle = int(gt[0]["oracle_idx"])
        row = key | dict(
            oracle=oracle,
            proposal=int(b != edge),
            issued=int(b != edge and group == "B" and c["sent"] != "NA"),
            b_ne_oracle=int(b != oracle),
            cv_all_obs=int(all(int(z["obs_halo"]) for z in pred)),
            ref_all_obs=int(all(int(z["recorded_first"]) for z in gt)),
            cv_all_risk=int(c["all_risky"]),
            ref_all_risk=int(int(obs[i]["recorded_clear"]) == 0),
            native_all_risk=int(int(obs[i]["native_clear"]) == 0),
            all_same_S=int(len({float(x["S"]) for x in pred}) == 1),
            top_S_tied=int(sum(float(x["S"]) == float(pred[b]["S"]) for x in pred) > 1),
            all_road_tick1=int(all(int(x["first_r"]) == 1 for x in pred)),
            all_road=int(all(int(x["first_r"]) for x in pred)),
            all_native_offroad=int(all(int(x["native_offroad"]) for x in pred)),
            offroad_with_alternative=int(
                int(pred[b]["native_offroad"]) > 0
                and any(int(x["native_offroad"]) == 0 for x in pred)
            ),
        )
        for name, k in (("edge", edge), ("b", b), ("oracle", oracle)):
            a, d = pred[k], gt[k]
            for field, xx in (
                ("cv", a["first_c"]),
                ("cv_raw", a["obs_raw"]),
                ("halo", d["recorded_first"]),
                ("raw", d["recorded_raw"]),
                ("native", a["native_collision"]),
                ("road", a["first_r"]),
                ("road_raw", a["road_raw"]),
                ("offroad", a["native_offroad"]),
            ):
                row[name + "_" + field] = int(int(xx) > 0)
        for method in ("halo", "raw", "native", "road", "offroad"):
            row[method + "_new"] = int(row["b_" + method] and not row["edge_" + method])
            row[method + "_removed"] = int(
                row["edge_" + method] and not row["b_" + method]
            )
        row.update(
            misses=int(row["b_halo"] and not row["b_cv"]),
            extra=int(row["b_cv"] and not row["b_halo"]),
            missed_raw=int(row["b_raw"] and not row["b_cv_raw"]),
            unnecessary_raw=int(row["b_cv_raw"] and not row["b_raw"]),
            gap=int(row["b_halo"] and not row["oracle_halo"]),
        )
        row["avoidable_miss"] = row["gap"] * row["misses"]
        row["gap_all_pred"] = row["gap"] * row["cv_all_obs"]
        row.update(
            cv_tick=gt[b]["b_first"],
            recorded_tick=gt[b]["recorded_first"],
            recorded_actor=gt[b]["recorded_target"],
            raw_tick=gt[b]["recorded_raw"],
            raw_actor=gt[b]["raw_target"],
            native_tick=pred[b]["native_collision"],
            native_offroad_tick=pred[b]["native_offroad"],
            cv_min=pred[b]["obs_min"],
            recorded_min=gt[b]["recorded_min"],
            road_min=pred[b]["road_min"],
        )
        details.append(row)
    summary = dict(
        label=label,
        group=group,
        run=run,
        session=c["session"],
        nodes=len(choices),
        intervals=len(choices) - 1,
    )
    for k in list(row)[list(row).index("proposal") : list(row).index("cv_tick")]:
        summary[k] = sum(d[k] for d in details[:-1])
    for k in [
        "new",
        "returned",
        "lost",
        "single",
        "full",
        "center_out",
        "box_out",
        "enter",
    ]:
        summary[k] = sum(int(d[k]) for d in obs[:-1])
    for k in ["predicted_clear", "recorded_clear", "native_clear"]:
        summary[k + "_six"] = sum(int(d[k]) == 6 for d in obs[:-1])
    return details, summary


def history(data):
    d = OLD / "return"
    ids = {
        x["session"]
        for x in rows(d / "clocks.csv")
        if x["group"] in ("A", "C") and x["run"] in RUNS
    }
    require(len(ids) == 10, "A/C pair count")
    for name in (*SINGLES, *BASIC, *CHECKS, "contacts"):
        data[name].extend(x for x in rows(d / (name + ".csv")) if x["session"] in ids)


def online(data, label):
    dest = X / "tables" / label
    review = P / "reviews" / label
    summary = read(dest / "summary.json")
    telemetry(job_for(label), summary["cost"])
    for name, key in SINGLES.items():
        data[name].append(summary[key])
    for name in (*BASIC, "targets", "visibility", "edge_cache"):
        data[name].extend(rows(dest / (name + ".csv")))
    data["contacts"].extend(read(dest / "episodes.json"))
    for name in (*CHECKS, "observations", "prefix_checks", "recorded"):
        data[name].extend(rows(review / (name + ".csv")))
    ds, r = risk(label, dest, review)
    data["risk_steps"].extend(ds)
    data["risk_summary"].append(r)


def augment(data):
    clocks = {r["session"]: r for r in data["clocks"]}
    for tbl in data.values():
        for z in tbl:
            c = clocks[z["session"]]
            for k in ("label", "group", "run"):
                z[k] = c[k]
            if "ts" in z:
                z["t0_us"] = int(z["ts"])
                z["step"] = (int(z["ts"]) - int(c["first"])) // 100000
    first = {z["session"]: z for z in data["choices"] if int(z["step"]) == 0}
    records = [inputs(c, first[s]) for s, c in clocks.items()]
    for r in records:
        c = clocks[r["session"]]
        c["requested_seed"] = r["request"]
        a = next(z for z in records if z["run"] == r["run"] and z["group"] == "A")
        for k in ("inputs_sha", "xyz_sha", "rot_sha", "cpu_rng_sha", "cuda_rng_sha"):
            r[k + "_matches_A"] = int(r[k] == a[k])
        r["same_candidates_A"] = sum(
            r["plan_" + str(k)] == a["plan_" + str(k)] for k in range(6)
        )
    data["first_inputs"] = records
    data["local_pairs"] = pair(data)


def main():
    data = defaultdict(list)
    history(data)
    for label in LABELS:
        online(data, label)
    augment(data)
    for name, table in data.items():
        print(name, len(table))
        write(
            O / (name + ".csv"),
            [{k: None if v == "" else v for k, v in row.items()} for row in table],
        )


if __name__ == "__main__":
    main()
