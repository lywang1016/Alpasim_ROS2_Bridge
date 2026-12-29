"""Join verified tables after completion. Nothing here influences the driver."""

from collections import defaultdict, Counter
from pathlib import Path
from datetime import datetime
import os
import shutil
import subprocess
import sys
import numpy as np

from step_C.online_c02.local import G, O, P, read, rows, sha, write, require
from .batch import ORDER

X = Path(os.environ["X"])
KIT = Path(os.environ["KIT"])
HIST = Path(os.environ["BP"]) / "return"
RESULT = O / "tables"
FILES = "pilot choices controls scores plans optimizer geometry costs recorded cache replay_check resources prefix_checks observations".split()
POST = "events motion plan_risk road outcome delivery".split()


def stats(values):
    a = np.asarray(values, float)
    if not len(a):
        return dict(n=0)
    require(np.isfinite(a).all(), "cost")
    return dict(
        n=len(a),
        mean_ms=a.mean(),
        p50_ms=np.median(a),
        p95_ms=np.percentile(a, 95),
        max_ms=a.max(),
        over_100=int((a > 100).sum()),
        over_100_pct=(a > 100).mean() * 100,
        total_s=a.sum() / 1e3,
    )


def phases(label, data, flags, bypassed_stops=0):
    rows_out = []
    driven = [x for x in data if x["terminal"] == "0"]
    for k in (
        "edge",
        "driver",
        "obs",
        "snapshot",
        "score",
        "parent",
        "stomp",
        "st",
        "accept",
        "optimizer",
        "prepare",
        "evidence",
        "dispatch",
        "mpc",
        "rpc",
        "request_to_cmd",
        "cycle",
        "chain",
        "hook",
        "input",
        "diagnostic",
    ):
        vals = [
            float(x[k + "_ms"])
            for x in data
            if x[k + "_ms"] != "NA" and (k == "diagnostic" or x["terminal"] == "0")
        ]
        rows_out.append(dict(label=label, stage=k, **stats(vals)))
    calls = [
        float(x["stomp_ms"])
        for x, z in zip(driven, flags, strict=True)
        if z["stomp_calls"] == "1"
    ]
    rows_out.append(dict(label=label, stage="stomp_called", **stats(calls)))
    rows_out.append(
        dict(
            label=label,
            stage="stomp_all_nodes",
            **stats(
                [float(x["stomp_ms"]) if x["terminal"] == "0" else 0 for x in data]
                + [0] * bypassed_stops
            ),
        )
    )
    return rows_out


def attempt_data():
    records = []
    for path in sorted((P / "attempts").glob("*.json")):
        obj = read(path)
        cmd = obj["command"]
        records.append(
            dict(
                stage=cmd[-2].split(".")[-1],
                label=obj.get("label", cmd[-1]),
                end_source=obj.get("end_source", "batch clock"),
                command=" ".join(cmd),
                log=obj["log"],
                start=datetime.fromtimestamp(obj["start"] / 1e9)
                .astimezone()
                .isoformat(),
                end=datetime.fromtimestamp(obj["end"] / 1e9).astimezone().isoformat(),
                seconds=(obj["end"] - obj["start"]) * 1e-9,
                rc=obj["rc"],
            )
        )
    for f in sorted((P / "log").glob("?-*-*.log")):
        if "validate-" in f.name or "launch-" in f.name or "failure-" in f.name:
            continue
        label, stamp = f.stem.rsplit("-", 1)
        stage = "stop" if label.endswith("-stop") else "launch"
        if stage == "stop":
            label = label.removesuffix("-stop")
        records.append(
            dict(
                stage=stage,
                label=label,
                command=sys.executable
                + " -u -B -m step_E.online_de03."
                + stage
                + " "
                + label,
                log=str(f),
                start=datetime.fromtimestamp(int(stamp)).astimezone().isoformat(),
                end=datetime.fromtimestamp(f.stat().st_mtime).astimezone().isoformat(),
                seconds=f.stat().st_mtime - int(stamp),
                rc=int(
                    ("FINISHED " + label if stage == "launch" else "prefix verified")
                    not in f.read_text()
                ),
            )
        )
    for path in (P / "runs").glob("*/run-*/recovery/runtime_exit.json"):
        job = path.parents[1]
        start = read(path.with_name("resume.json"))["resumed"]
        stop = read(path)
        records.append(
            dict(
                stage="reattach",
                label=job.parent.name,
                log=str(path),
                command=f"{sys.executable} -u -B -m step_E.online_de03.reattach {job}",
                start=datetime.fromtimestamp(start).astimezone().isoformat(),
                end=datetime.fromtimestamp(stop["time"]).astimezone().isoformat(),
                seconds=stop["time"] - start,
                end_source="docker wait",
                rc=stop["exit"],
            )
        )
    return sorted(records, key=lambda x: x["start"])


def fit_segments(folder, stop):
    data = np.load(folder / f"fault_{stop['step']:03d}.npz", allow_pickle=False)
    i = int(data["sent"])
    xy = np.vstack([np.zeros(2), data["xyz"][i, :, :2]])
    r = data["rot"][i]
    yaw = np.unwrap(np.r_[0.0, np.arctan2(r[:, 1, 0], r[:, 0, 0])])
    h = 0.5 * (yaw[1:] + yaw[:-1])
    segment = (np.diff(xy, axis=0) * np.c_[np.cos(h), np.sin(h)]).sum(axis=1)
    require(np.any(segment < -0.002 - 1e-9), "no rejected segment")
    return [
        dict(
            session=stop["session"],
            step=stop["step"],
            parent_idx=i,
            tick=k + 1,
            time_s=(k + 1) / 10,
            x=xy[k + 1, 0],
            y=xy[k + 1, 1],
            yaw=yaw[k + 1],
            forward_m=u,
            rejected=int(u < -0.002 - 1e-9),
        )
        for k, u in enumerate(segment)
    ]


def assemble(labels):
    RESULT.mkdir(exist_ok=True, parents=True)
    store = defaultdict(list)
    refs = rows(KIT / "reference/ABC_outcomes.csv")
    official = {r["label"]: r for r in rows(HIST / "outcomes.csv")}
    require(all(r == official[r["label"]] for r in refs), "ABC outcome mismatch")
    timings = {r["label"]: r for r in rows(HIST / "costs.csv")}
    ok = []
    for label in labels:
        group, run = label.split("-")
        hist = ("C" if group == "E" else "B") + "-" + run
        src = P / "reviews" / label
        data = X / "tables" / label
        if not (src / "gate.json").is_file():
            store["sessions"].append(dict(label=label, status="MISSING"))
            continue
        gate = read(src / "gate.json")
        row = dict(
            label=label,
            group=group,
            run=run,
            **{
                k: gate[k]
                for k in ["session", "nodes", "intervals", "status", "seal", "job"]
            },
        )
        store["sessions"].append(row)
        partial = gate["status"] == "NO_VALID_OUTPUT"
        require(partial or gate["status"] == "PASS", "unreviewed attempt")
        if not partial:
            ok.append(label)
        job = Path(gate["job"])
        seal_file = (
            src / job.name / "stop_seal.json" if partial else job / "sealed.json"
        )
        require(
            read(data / "checked.json")["seal"] == row["seal"] == sha(seal_file),
            "different seals",
        )
        pack = O / "evidence" / label
        pack.mkdir(parents=True, exist_ok=True)
        evidence_files = [
            src / "native.npz",
            src / "gate.json",
            data / "proposals.npz",
            data / "detail.npz",
            data / "checked.json",
            job / "request.json",
            job / "setup/verified.json",
            job / "live/start.json",
            seal_file,
        ]
        if partial:
            evidence_files.extend(
                [src / "rejection.json", *sorted((job / "live").glob("fault_*"))]
            )
        else:
            if (job / "recovery/support.json").exists():
                for path in (job / "recovery").glob("*.json"):
                    evidence_files.append(path)
            evidence_files.extend(
                [
                    X / "eval" / label / "checks.json",
                    job / "finished.json",
                    job / "setup/containers.json",
                    job / "trace/evidence.json",
                    job / "live/complete.json",
                ]
            )
        for file in evidence_files:
            shutil.copyfile(file, pack / file.name)
        block = {}
        for folder, names in [(src, FILES), (data, POST)]:
            for k in names:
                if k == "outcome" and partial:
                    continue
                if k in ("observations", "prefix_checks") and group == "E":
                    continue
                block[k] = rows(folder / (k + ".csv"))
                for v in block[k]:
                    if k == "events" and not partial:
                        v["coverage"] = "COMMON"
                    if k != "pilot":
                        v.setdefault("label", label)
                store["outcomes" if k == "outcome" else k].extend(block[k])
        store["contacts"].extend(read(data / "episodes.json"))
        store["segments"].extend(read(data / "segments.json"))
        res = block["resources"][0]
        if partial:
            failure = read(src / "rejection.json")
            segments = fit_segments(pack, failure)
            store["fit_segments"].extend(dict(label=label, **v) for v in segments)
            failure.update(
                first_rejected_tick=next(v["tick"] for v in segments if v["rejected"]),
                rejected_segments=sum(v["rejected"] for v in segments),
                min_forward_m=min(v["forward_m"] for v in segments),
            )
            store["stops"].append(
                dict(
                    label=label,
                    **{k: v for k, v in failure.items() if k != "P"},
                    **{"P_" + k: v for k, v in failure["P"].items()},
                )
            )
        else:
            out = block["outcome"][0]
            require(out["session"] == gate["session"], "identity")
        ctl = block["controls"][: gate["intervals"]]
        seq = block["pilot"]
        issued = seq[:-1]
        flags = block["optimizer"]
        poses = block["delivery"]
        require(
            len(issued) == len(ctl) == len(flags) == len(poses) == gate["intervals"],
            "coverage",
        )

        def total(rows_, name):
            return sum(int(z[name]) for z in rows_)

        calls = total(issued, "stomp_calls")
        methods = Counter(z["out_method"] for z in issued)
        advances = [v for v in poses if v["planned_change"] == "1"]
        alt = [z for z in ctl if z["method"] != "P"]
        row.update(
            stomp=calls,
            st=total(issued, "st_calls"),
            st_attempts=total(seq, "st_calls"),
            terminal=int(seq[-1]["terminal"]),
            expected_nodes=gate["clock"]["nodes"],
            expected_intervals=gate["clock"]["intervals"],
            last_observed_us=seq[-1]["t0_us"],
            planned_end_us=gate["clock"]["last"],
            causal_observations=gate["obs_frames"],
            mount_inspect=int((job / "setup/containers.json").exists()),
            nonzero=total(flags, "offset_nonzero"),
            enhanced=total(flags, "strong"),
            no_option=total(flags, "no_option"),
            no_output=int(partial),
            **{name: methods[name] for name in ("P", "G", "Z0", "SEARCH")},
            changed=len(advances),
            issued_nonparent=len(alt),
            changed_edge_parent=sum(
                z["edge_idx"] == z["parent_idx"] and z["out_hash"] != z["p_hash"]
                for z in issued
            ),
            parent_is_edge=sum(z["edge_idx"] == z["parent_idx"] for z in issued),
            changed_request=sum(z["matches_parent"] == "0" for z in advances),
            mpc_changed=sum(z["parent_mpc"] == "0" for z in advances),
            byte_equal=sum(z["request_exact"] == "1" for z in poses),
            mpc_equal=sum(z["exact_mpc"] == "1" for z in poses),
            out_mpc_equal=sum(z["out_mpc"] == "1" for z in poses),
            max_pos_m=gate["max_ref_m"],
            max_rot_rad=gate["max_ref_rad"],
            max_physics_to_next_m=max(float(z["physics_to_next_m"]) for z in ctl),
            parent_sub_mm=sum(
                max(float(z["mpc_vs_parent_m"]), float(z["mpc_vs_parent_rad"])) < 0.001
                for z in alt
            ),
            shape_gt_1mm=sum(float(z["same_arc_m"]) > 0.001 for z in flags),
            timing_gt_1mm=sum(float(z["arc_delta_m"]) > 0.001 for z in flags),
            shape_max_m=max(float(z["same_arc_m"]) for z in flags),
            time_shift_max_m=max(float(z["arc_delta_m"]) for z in flags),
            mpc_failed=gate["failures"] if partial else out["mpc_failed"],
            different_cache_pick=total(block["cache"], "alternative_diff"),
            disk_MB=res["job_MB"],
            launcher_s=None if partial else res["launcher_s"],
            abort_wall_s=failure["wall_s_including_abort"] if partial else None,
            peak_MiB=res["gpu_used_peak_MiB"],
            current_road=sum(float(z["t0_gap_m"]) <= 0 for z in issued),
            future_road=sum(int(z["first_r"]) > 0 for z in issued),
            dense_road=sum(z["road_ok"] == "0" for z in issued),
            preheat=20 if group == "D" else 0,
        )
        store["clocks"].append(
            dict(
                label=label,
                group=group,
                session=gate["session"],
                **{
                    k: v
                    for k, v in read(G / "history" / (run + ".json")).items()
                    if k
                    not in (
                        "session",
                        "pos_m",
                        "rot_rad",
                        "frames",
                        "visible_boxes",
                        "births",
                        "exits",
                    )
                },
                actual_seed=seq[0]["actual_seed"],
                historical_session=official[hist]["session"],
                control_steps=len(issued),
                last_observation=seq[-1]["input_end_us"],
                terminal_forecast_end=None if partial else seq[-1]["future_end_us"],
                evaluation_end=None if partial else out["evaluation_end_us"],
                last_observed_us=seq[-1]["t0_us"],
                status=gate["status"],
            )
        )
        store["phase_costs"].extend(phases(label, block["costs"], issued, int(partial)))
        for k in (
            "launcher_s",
            "compose_s",
            "drive_cycle_p50_ms",
            "model_p50_ms",
            "request_to_cmd_p50_ms",
            "request_to_cmd_p95_ms",
            "query_score_p50_ms",
            "controller_p50_ms",
            "gpu_used_peak_MiB",
            "job_MB",
        ):
            old = timings[hist][k]
            value = res[k] if not partial else "NA"
            store["timing_pairs"].append(
                dict(
                    label=label,
                    reference=hist,
                    metric=k,
                    base_value=old,
                    new_value=value,
                    delta=float(value) - float(old)
                    if "NA" not in (old, value)
                    else None,
                )
            )
        for name in ("P", "OUT"):
            risks = [v for v in block["plan_risk"] if v["plan"] == name]
            store["risk_summary"].append(
                dict(
                    label=label,
                    plan=name,
                    n=len(risks),
                    **{
                        k: sum(int(v[k]) > 0 for v in risks)
                        for k in risks[0]
                        if k.endswith("_tick")
                    },
                    min_speed=min(float(v["min_v_mps"]) for v in risks),
                    near_stop_windows=sum(
                        int(v["near_stop_samples"]) > 0 for v in risks
                    ),
                )
            )
    for group in ("E", "D", "ALL"):
        block = [v for v in store["costs"] if group in ("ALL", v["group"])]
        if block:
            store["phase_costs"].extend(
                phases(
                    group,
                    block,
                    [
                        v
                        for v in store["pilot"]
                        if group in ("ALL", v["group"]) and v["issued"] == "1"
                    ],
                    sum(
                        int(v["no_output"])
                        for v in store["sessions"]
                        if v["status"] != "MISSING" and group in ("ALL", v["group"])
                    ),
                )
            )
    store["attempts"] = attempt_data()
    store["baseline_costs"] = [v for k, v in timings.items() if k[:1] in "BC"]
    for table, rs in store.items():
        if rs:
            write(RESULT / (table + ".csv"), rs)
        elif table == "contacts":
            write(
                RESULT / "contacts.csv",
                [],
                [
                    "label",
                    "session",
                    "actor",
                    "start_us",
                    "first_step",
                    "first_kind",
                    "samples",
                ],
            )
    if all(row["status"] != "MISSING" for row in store["sessions"]):
        sys.path.insert(0, str(KIT / "audit"))
        from compare import METRICS
        from check_pilot import check, as_num

        for label in ok:
            check(
                [v for v in store["pilot"] if v["group"] + "-" + v["run"] == label],
                label,
            )
        # Report the original ten-session checker result, including any genuine early exit.
        checks = O / "audit_results"
        checks.mkdir(exist_ok=True)
        pilot = RESULT / "pilot.csv"
        for tool, args in (
            ("check_pilot", [pilot]),
            ("compare", [pilot, RESULT / "outcomes.csv"]),
        ):
            p = subprocess.run(
                [sys.executable, str(KIT / "audit" / (tool + ".py")), *args],
                text=True,
                capture_output=True,
            )
            (checks / (tool + ".txt")).write_text(
                "exit=" + str(p.returncode) + "\n" + p.stdout + p.stderr
            )
            require(
                p.returncode == 0 if tuple(ok) == ORDER else p.returncode != 0,
                ("unexpected full-batch status", tool),
            )
        scenes = {r["run"]: r for r in rows(KIT / "protocol/scenes.csv")}
        pairs = []
        for new in store["outcomes"]:
            g, r = new["group"], new["run"]
            b = {"D": "B", "E": "C"}[g]
            old = official[b + "-" + r]
            require(
                all(
                    x["first_decision_us"] == scenes[r]["first"]
                    and x["evaluation_end_us"] == scenes[r]["last"]
                    for x in [old, new]
                ),
                "different endpoints",
            )
            for metric in METRICS:
                l, v = old[metric], new[metric]
                pairs.append(
                    dict(
                        optimized=g,
                        base=b,
                        run=r,
                        metric=metric,
                        base_value=l,
                        new_value=v,
                        delta=None
                        if l in ("", "NA") or v in ("", "NA")
                        else as_num(v) - as_num(l),
                    )
                )
        require(len(pairs) == len(ok) * len(METRICS), "pair count")
        write(RESULT / "paired.csv", pairs)
    print("ASSEMBLED", ok, len(store["pilot"]), len(store["scores"]), flush=True)


if __name__ == "__main__":
    assemble(sys.argv[1:] or ORDER)
