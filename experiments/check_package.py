"""Read-only verification of AE01 archives. Uses Python standard library only."""

import sys
import zipfile
import statistics
from pathlib import Path
from release import (
    SPEC,
    FORMAL,
    SMOKE,
    PROTOCOL_ID,
    COLUMNS,
    plan,
    require,
    pin,
    generation,
    runtime_files,
)
import verify_release as v
from exporter import aggregate, packed_cost


def attempts_from(data):
    attempts = v.as_csv(data)
    for a in attempts:
        for k in ("start_ns", "end_ns", "cache_bytes", "allocated_bytes"):
            a[k] = int(a[k])
        for k in ("adopted", "technical", "started"):
            require(a[k] in ("True", "False"), "boolean attempt")
            a[k] = a[k] == "True"
        a["gpu_seconds"] = float(a["gpu_seconds"])
        for k in ("reason", "retry_of"):
            a[k] = a[k] or None
    return attempts


def verify_scene(s, r):
    for k in ("group", "mode", "uuid", "scene_id", "revision", "key", "replicate"):
        require(s[k] == r[k], "scene identity " + k)
    require(
        s["valid"] is True
        and s["access_verified"] is True
        and type(s["early_end"]) is bool,
        "incomplete scene",
    )
    t0 = s["t0_us"]
    last = t0 + (min(s["t_plan_us"], s["T_src_us"] - 6400000) - t0) // 100000 * 100000
    if s["early_end"]:
        stop = s["stop"]
        require(
            r["mode"] != "SYNTHETIC"
            and r["group"] in "DE"
            and s["end_reason"] == "NO_VALID_OUTPUT"
            and stop["step"] == s["control"]["delivered"]
            and stop["eligible"] == 0
            and s["steps"][-1]["method"] == "NO_VALID_OUTPUT"
            and not stop["selected_reference"]
            and "reference_hash" not in s["steps"][-1]
            and s["score_verified"] is False,
            "unverified early termination",
        )
        require(
            s["official_u"]
            is s["recomputed_u"]
            is s["cells"]["X"]
            is s["score_end_us"]
            is None
            and all(s[k] is None for k in ("collision", "fault", "offroad"))
            and all(s["cells"][k] is None for k in ("AL", "AM", "AN", "AO")),
            "invented outcome",
        )
        require(
            last == s["t_star_us"]
            and t0
            <= s["actual_end_us"]
            == stop["t0_us"]
            == t0 + 100000 * stop["step"]
            < last,
            "failure clock",
        )
        ticks = list(range(t0, s["actual_end_us"] + 1, 100000))
        require(
            [r["t0_us"] for r in s["steps"]] == ticks
            and s["last_control_us"] == (ticks[-2] if len(ticks) > 1 else None),
            "failure prefix",
        )
    else:
        require(s["score_verified"] is True, "unverified score")
        for k in ("early_end", "collision", "fault", "offroad"):
            require(type(s[k]) is bool, "safety flag " + k)
        require(not s["fault"] or s["collision"], "fault without contact")
        require(
            s["official_u"] == s["cells"]["X"] and 0 <= s["official_u"] <= 1,
            "official score",
        )
        v.close(s["recomputed_u"], s["official_u"], "U")
        ticks = list(range(t0, last + 1, 100000))
        require(
            last
            == s["t_star_us"]
            == s["actual_end_us"]
            == s["last_control_us"] + 100000
            and [p["t0_us"] for p in s["steps"]] == ticks
            and s["score_end_us"] in ticks,
            "native endpoint",
        )
    samples = [p["driver_ms"] for p in s["steps"]]
    require(
        samples == s["driver_rpc_ms"] and all(v.real(x) and x >= 0 for x in samples),
        "RPC times",
    )
    require(
        s["control"]["delivered"] == len(ticks) - 1 == s["cells"]["EA"],
        "reference count",
    )
    for p in s["steps"]:
        stamp = p["t0_us"]
        require(p["terminal"] == (stamp == last), "terminal")
        if r["group"] in "BD":
            require(p["frames"] == 21 and p["input_end_us"] == stamp, "B/D input")
        elif r["group"] in "CE":
            require(
                p["input_end_us"] == stamp + 6400000 <= s["T_src_us"], "recorded window"
            )
        else:
            require(p["input_end_us"] <= stamp, "A access")
    if r["mode"] == "SYNTHETIC":
        require(s["synthetic"] is True, "synthetic fixture")
        return
    require(
        "synthetic" not in s
        and s["model"]["revision"] == SPEC["model_revision"]
        and s["model"]["sdk_sha256"] == SPEC["home_sdk_sha256"]
        and s["model"]["model_dtype"] == "torch.bfloat16",
        "online SDK",
    )
    g = r["group"]
    if g != "A":
        loaded = s["modules"]["loaded"]
        frozen = runtime_files(g, version=generation(r))
        require(
            all(
                p.get("progress_version") == r.get("progress_version")
                for p in s["steps"]
            ),
            "step progress version",
        )
        require(
            all(loaded[k] == d for k, d in frozen.items())
            and (("step_C/online_c02/source.py" in loaded) == (g in "CE")),
            "loaded modules",
        )
    elif s["modules"]:
        raise ValueError("A has planner modules")
    if not s["early_end"]:
        m = s["official"]["score_metrics"]
        expected = (
            0.0
            if any(
                m[k]
                for k in ("collision_at_fault", "offroad", "left_corridor_laterally")
            )
            else (
                1.0
                if m["gt_dist_traveled_m"] < 5
                else min(1.0, max(m["progress_clipped_rel"], 0.0) / 0.8)
            )
        )
        v.close(s["official_u"], expected, "native reduction")
        require(s["denominator"]["max_delta"] < 1e-7, "GT denominator")
        for k in ("collision", "fault", "offroad"):
            require(s[k] == s["full_events"]["rollout"][k], "full safety")
    gpu = s["gpu"]
    require(
        s["cost_verified"] == (gpu["unresolved"] == gpu["peak_external_MiB"] == 0),
        "GPU cost check",
    )
    for p in s["steps"][:-1]:
        if "final_version" in r:
            require(
                p["final_version"] == r["final_version"] == "DE06"
                and p["pool_size"] >= 1
                and p["progress_ref_same"]
                and p["all_F0"] == (p["out_F"] == 0)
                and (not p["all_F0"] or p["brake_attempted"])
                and p["parent_F"] == int(p["feasible"] > 0)
                and (p["out_F"], p["out_S2"], p["out_Q"])
                >= (p["parent_F"], p["parent_S2"], p["parent_Q"])
                and (
                    p["method"] != "P" or p["parent_local_hash"] == p["out_local_hash"]
                ),
                "DE06 parent guarantee",
            )
        require(
            p["exact_mpc"] and max(p["gap_m"], p["gap_rad"]) < 0.001, "MPC delivery"
        )
        if p["failed"]:
            require(p["held"] and p["command"] == p["prior_command"], "MPC failed hold")
    require(
        s["control"]["held"] == sum(p["held"] for p in s["steps"][:-1]), "held count"
    )


def check(path, expected_mode=None):
    with zipfile.ZipFile(path) as z:
        v.verify_zip(z)
        run, row, audit, qc, cost = [
            v.parse(z.read(k + ".json"))
            for k in ("run", "master_row", "field_audit", "checks", "cost")
        ]
        scenes = [v.parse(x) for x in z.read("scenes.jsonl").splitlines()]
        attempts = attempts_from(z.read("attempts.csv"))
        require(
            v.parse(z.read("preflight.json"))
            == [a for a in attempts if not a["started"]],
            "preflight ledger",
        )
        require(
            v.sha(z.read(v.MAN)) == v.DIGEST == run["source_manifest_sha256"],
            "manifest bytes",
        )
        mode, g = run["mode"], run["group"]
        if mode == "SMOKE":
            require(v.as_csv(z.read("smoke_dev.csv")) == SMOKE, "smoke rows")
    require(
        expected_mode in (None, mode) and run["protocol_id"] == PROTOCOL_ID,
        "mode or protocol",
    )
    rows = plan(g, mode, version=generation(run))
    require(
        run.get("final_version") == rows[0].get("final_version")
        and run.get("progress_version") == rows[0].get("progress_version"),
        "method version mismatch",
    )
    indexed = {r["scene_id"]: r for r in rows}
    require(len({s["scene_id"] for s in scenes}) == len(scenes), "duplicate")
    require(
        run["method_id"] == rows[0]["method_id"] and run["method"] == SPEC["groups"][g],
        "method",
    )
    require(
        len({a["attempt_id"] for a in attempts}) == len(attempts), "duplicate attempt"
    )
    for a in attempts:
        original = indexed[a["scene_id"]]
        require(
            all(
                a[k] == original[k]
                for k in ("group", "scene_id", "uuid", "revision", "key")
            ),
            "attempt identity",
        )
        require(
            a["end_ns"] >= a["start_ns"]
            and a["gpu_seconds"] >= 0
            and a["allocated_bytes"] >= 0,
            "invalid attempt cost",
        )
        if mode == "FORMAL":
            require(
                a["capture_commit"] == run["bridge_commit"]
                and a["attempt_id"].startswith("try-"),
                "foreign attempt in formal archive",
            )
    used = {a["attempt_id"]: a for a in attempts if a["adopted"]}
    require(
        len(used) == len(scenes) and set(used) == {s["attempt_id"] for s in scenes},
        "adoption",
    )
    for s in scenes:
        verify_scene(s, indexed[s["scene_id"]])
        a = used[s["attempt_id"]]
        require(
            a["key"] == s["key"]
            and a["seal_sha256"] == s["seal_sha256"]
            and a["state"] == ("NO_VALID_OUTPUT" if s["early_end"] else "CAPTURED"),
            "attempt link",
        )
    assets = [
        {
            k: s[k]
            for k in (
                "scene_id",
                "uuid",
                "revision",
                "asset_sha256",
                "t0_us",
                "render_us",
                "t_star_us",
                "replicate",
            )
        }
        for s in sorted(scenes, key=lambda x: x["scene_id"])
    ]
    require(
        pin(assets) == run["manifest_id"] and run["actual"] == len(scenes),
        "actual assets",
    )
    rebuilt = packed_cost(scenes, attempts, cost["hardware"])
    require(cost == rebuilt, "cost recomputation")
    new, fields = aggregate(run, scenes, attempts, rebuilt, qc["issues"])
    require(
        new == row and fields == audit and set(row) == COLUMNS,
        "183-field recomputation",
    )
    require(row["V"] is row["EY"] is None, "human review")
    if run["status"] == "COMPLETE":
        require(
            not qc["issues"]
            and all(s["cost_verified"] for s in scenes)
            and len(scenes) == len(indexed) == row["P"]
            and not row["T"]
            and all(
                qc[k] is True
                for k in (
                    "clock_ok",
                    "cost_ok",
                    "coverage_ok",
                    "official_score_ok",
                    "access_ok",
                )
            ),
            "required checks",
        )
        samples = [x for s in scenes for x in s["driver_rpc_ms"]]
        v.close(row["X"], statistics.fmean(s["official_u"] for s in scenes), "X")
        for key, fn in (
            ("AL", lambda s: s["collision"]),
            ("AM", lambda s: s["fault"]),
            ("AN", lambda s: s["offroad"]),
            ("AO", lambda s: s["fault"] or s["offroad"]),
        ):
            require(row[key] == sum(map(fn, scenes)), key)
        require(
            len(samples) == row["FH"] and row["FI"] == sum(x > 100 for x in samples),
            "timings",
        )
        if mode != "SMOKE":
            v.verify_package(path, SPEC, FORMAL, COLUMNS, synthetic=mode == "SYNTHETIC")
    else:
        require(run["status"] == "PARTIAL" and qc["issues"], "diagnostic not labeled")
    print(
        mode,
        g,
        run["status"],
        len(scenes),
        "scenes,",
        len(row),
        "fields recomputed",
        flush=True,
    )
    return run["status"]


if __name__ == "__main__":
    sys.exit(0 if check(Path(sys.argv[1])) == "COMPLETE" else 2)
