"""Stand-alone package verification. Python standard library only."""

import csv
import hashlib
import json
import math
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path


def need(ok, context):
    if not ok:
        raise ValueError(context)


def near(a, b, tol=1e-8):
    return math.isclose(float(a), float(b), rel_tol=0, abs_tol=tol)


def table(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def grouped(path):
    data = defaultdict(list)
    for x in table(path):
        data[x["session"]].append(x)
    return data


def digest(root):
    paths = set()
    for line in (root / "SHA256SUMS").read_text().splitlines():
        value, name = line.split("  ", 1)
        p = root / name
        need(
            p.resolve().is_relative_to(root.resolve())
            and name not in paths
            and not p.is_symlink(),
            name,
        )
        need(hashlib.sha256(p.read_bytes()).hexdigest() == value, name)
        paths.add(name)
    need(
        paths
        == {str(x.relative_to(root)) for x in root.rglob("*") if x.is_file()}
        - {"SHA256SUMS"},
        "manifest inventory",
    )
    print("SHA256SUMS", len(paths), "files OK")


def independent_scores(candidates, edge):
    order = []
    for k, x in enumerate(candidates):
        c, r = int(x["first_c"]), int(x["first_r"])
        need(
            int(x["k"]) == k
            and int(x["edge"]) == (k == edge)
            and 0 <= c <= 64
            and 0 <= r <= 64,
            "index/first contact",
        )
        need(
            (c > 0) == (float(x["obs_min"]) <= 0.5)
            and (r > 0) == (float(x["road_min"]) <= 0.5),
            "margin",
        )

        def safety(d, limit):
            u = min(1.0, max(0.0, (float(d) - 0.5) / (limit - 0.5)))
            return u * (2 - u)

        v = min(safety(x["obs_min"], 10.0), safety(x["road_min"], 2.0))
        z = (6 * v + 7 * float(x["progress"]) + 4 * float(x["comfort"])) / 17
        Q = (1 + z) / 2 if x["F"] == "True" else 0.5 / (1 + float(x["V"]))
        S = (
            (5 * c / 64 + (0 if r else 5))
            if c
            else 20 + 40 * r / 64
            if r
            else 80 + 20 * Q
        )
        need(near(v, x["safety"]) and near(Q, x["Q"]) and near(S, x["S"]), ("score", x))
        order.append((S, Q, k == edge, -k))
    return -max(order)[3]


def verify(root, with_sha=True):
    if with_sha:
        digest(root)
    for f in (
        "REPORT.md",
        "source_trace.md",
        "provenance.json",
        "DEVELOPMENT_UPDATE.md",
        "REPRODUCE.md",
        "tests",
        "code",
    ):
        need((root / f).exists(), f)
    clocks = table(root / "clocks.csv")
    data = {
        name: grouped(root / (name + ".csv"))
        for name in (
            "choices",
            "scores",
            "diagnostics",
            "controls",
            "geometry",
            "events",
            "replay_check",
            "coverage",
            "costs",
            "outcomes",
        )
    }
    members = {z["session"] for z in clocks}
    need(
        len(members) == len(clocks) == 16
        and all(set(tbl) == members for tbl in data.values()),
        "session keys",
    )
    counts = Counter()
    byrun = {}
    for z in clocks:
        group = z["group"]
        session = z["session"]
        a = group == "A"
        first, plan, end, last, n = map(
            int,
            (z["first"], z["planned_last"], z["source_last"], z["last"], z["nodes"]),
        )
        need(
            last == first + (min(plan, end - 6400000) - first) // 100000 * 100000
            and (n - 1) * 100000 == last - first > 0,
            "clock",
        )
        need(
            int(z["actual_last_us"]) == (end if a else last)
            and int(z["intervals"]) == n - 1,
            "actual stop",
        )
        v = {k: list_[session] for k, list_ in data.items()}
        need(
            len(v["scores"]) == len(v["diagnostics"]) == 6 * n
            and all(
                len(v[k]) == n for k in ("choices", "controls", "geometry", "events")
            ),
            "length",
        )
        need(len(v["replay_check"]) == n + (int(z["tail"]) if a else 0), "tail length")
        need(
            all(row["status"] == "tail" for row in v["replay_check"][n:]),
            "tail grading",
        )
        need(
            len(v["outcomes"]) == len(v["coverage"]) == len(v["costs"]) == 1, "outcome"
        )
        counts[group + "_nodes"] += n
        counts[group + "_intervals"] += n - 1
        if a:
            counts["A_tail"] += int(z["tail"])
        prev = 0
        for i, (q, ctrl, geom, event, replay) in enumerate(
            zip(
                v["choices"],
                v["controls"],
                v["geometry"],
                v["events"],
                v["replay_check"][:n],
                strict=True,
            )
        ):
            terminal = i == n - 1
            t = first + i * 100000
            need(
                all(
                    int(x["step"]) == i and int(x["t0_us"]) == t
                    for x in [q, ctrl, geom, replay]
                )
                and int(event["ts"]) == t,
                "time alignment",
            )
            need(
                int(q["first"]) == t + 100000
                and int(q["last"]) == t + 6400000 <= end
                and int(geom["missing"]) == 0,
                "horizon",
            )
            need(
                max(float(geom[k]) for k in ("max_pos_m", "max_rot_rad")) < 0.001,
                "geometry",
            )
            need(
                int(geom["asl_frames"]) == (64 if a else min(64, n - i - 1))
                and int(geom["query_frames"]) == 64,
                "support",
            )
            need(
                replay["status"] == "verified"
                and replay["winner"] == replay["reference"] == q["winner"],
                "readback",
            )
            need(
                max(
                    float(replay[k])
                    for k in (
                        "obs_max",
                        "road_max",
                        "mask_diff",
                        "raw_flips",
                        "halo_flips",
                        "S_max",
                        "Q_max",
                        "first_diff",
                        "F_diff",
                        "V_max",
                    )
                )
                < 1e-8,
                "geometry drift",
            )
            cand = v["scores"][6 * i : 6 * i + 6]
            edge = int(q["edge"])
            pick = independent_scores(cand, edge)
            need(
                pick == int(q["winner"])
                and sum(int(x["win"]) for x in cand) == 1
                and int(cand[pick]["win"]) == 1,
                "decision",
            )
            need(
                all(
                    int(x["t0_us"]) == t and near(q["S" + str(k)], x["S"])
                    for k, x in enumerate(cand)
                ),
                "candidate key",
            )
            need(
                (q["terminal"] == "True") == terminal == (ctrl["terminal"] == "True")
                and sum(int(x["issued"]) for x in cand) == int(not terminal),
                "terminal",
            )
            if not a:
                need(
                    prev
                    < int(q["model_end_ns"])
                    <= int(q["input_ns"])
                    <= int(q["query_ns"])
                    < int(q["ready_ns"])
                    <= int(q["frozen_ns"]),
                    "causality",
                )
            if terminal:
                need(
                    q["sent"] == ctrl["sent"] == "NA" and ctrl["steer"] == "NA",
                    "terminal controls",
                )
                continue
            target = pick if group in ("B", "C") else edge
            need(
                int(q["sent"]) == int(ctrl["sent"]) == target
                and int(cand[target]["issued"]) == 1,
                "wrong reference",
            )
            counts[group + "_changed"] += int(edge != target)
            if not a:
                need(
                    int(q["frozen_ns"])
                    < int(ctrl["send_ns"])
                    <= int(ctrl["enter_ns"])
                    < int(ctrl["exit_ns"])
                    <= int(ctrl["done_ns"]),
                    "mpc time",
                )
                prev = int(ctrl["done_ns"])
                need(
                    max(
                        float(ctrl[k])
                        for k in (
                            "mpc_vs_sdk_m",
                            "mpc_vs_sdk_rad",
                            "mpc_vs_request_m",
                            "mpc_vs_request_rad",
                        )
                    )
                    < 0.001,
                    "physical reference",
                )
        outcome = v["outcomes"][0]
        events = v["events"]
        stop = next(
            (
                i
                for i, b in enumerate(events)
                if float(b["collision_any"])
                or float(b["offroad"])
                or float(b["dist_to_gt_trajectory"]) >= 4
            ),
            n - 1,
        )
        need(
            int(outcome["internal_nodes"]) == stop + 1
            and int(outcome["score_end_us"]) == int(events[stop]["ts"]),
            "internal cap",
        )
        for i, x in enumerate(events):
            need((x["in_score"] == "True") == (i <= stop), "score mask")
            if float(x["reachable_gt_m"]) > 0:
                need(
                    near(
                        float(x["along_gt_m"]) / float(x["reachable_gt_m"]),
                        x["progress_rel_to_total"],
                    ),
                    "denominator",
                )
        failed = any(
            float(x[k])
            for x in events[: stop + 1]
            for k in (
                "collision_front",
                "collision_lateral",
                "offroad",
                "left_corridor_laterally",
            )
        )
        score = (
            0
            if failed
            else 1.0
            if float(outcome["gt_line_m"]) < 5
            else min(1, max(0, float(events[stop]["progress_rel_to_total"])) / 0.8)
        )
        need(
            near(score, outcome["U_common"])
            and (a or near(score, outcome["native_at_cut"])),
            "U",
        )
        byrun[z["label"]] = (score, last)
    pairs = table(root / "local_pairs.csv")
    need(
        len(pairs) == 5
        and {z["run"] for z in pairs} == {"S1c", "S2", "S3", "S4", "S5"},
        "pairs",
    )
    for p in pairs:
        for k in ("A", "B", "C"):
            u, t = byrun[k + "-" + p["run"]]
            need(
                near(u, p[k + "_U_common"]) and t == int(p["evaluation_end_us"]),
                "pair mismatch",
            )
    need(
        counts["A_tail"] == 315
        and counts["A_nodes"] == 565
        and counts["B_nodes"] == 565
        and counts["B_intervals"] == 560
        and counts["shadow_intervals"] == 112
        and counts["shadow_changed"] == 0
        and counts["C_nodes"] == 565
        and counts["shadow_nodes"] == 113,
        "batch",
    )
    verify_online(root, clocks, data)
    supplementary(root, clocks)
    print("verified", json.dumps(dict(counts), sort_keys=True))
    print(
        "PASS clocks, replay, thresholds, S, Q, ordering, causality, control, endpoints, U and pairs"
    )


def check_risk(rows, total, visibility, choices, scores, recorded):
    """Recount the paired risks directly from candidate distances and native events."""
    need(len(rows) == len(choices) == int(total["intervals"]) + 1, "risk endpoints")
    for i, (row, q) in enumerate(zip(rows, choices, strict=True)):
        need(
            all(
                row[k] == q[k]
                for k in ("t0_us", "step", "winner", "sent", "edge", "terminal")
            ),
            "risk join",
        )
        base = 6 * i
        plan = scores[base : base + 6]
        ref = recorded[base : base + 6]
        which = {
            "edge": int(q["edge"]),
            "b": int(q["winner"]),
            "oracle": int(ref[0]["oracle_idx"]),
        }
        need(int(row["oracle"]) == which["oracle"], "oracle id")
        for key, k in which.items():
            a, b = plan[k], ref[k]
            conditions = {
                "cv": float(a["obs_min"]) <= 0.5,
                "cv_raw": float(a["obs_min"]) == 0,
                "halo": float(b["recorded_min"]) <= 0.5,
                "raw": float(b["recorded_min"]) == 0,
                "native": int(a["native_collision"]) > 0,
                "road": float(a["road_min"]) <= 0.5,
                "road_raw": float(a["road_min"]) == 0,
                "offroad": int(a["native_offroad"]) > 0,
            }
            for field, hit in conditions.items():
                need(
                    int(row[f"{key}_{field}"]) == hit,
                    ("plan risk", q["label"], i, key, field),
                )
        for field in ("halo", "raw", "native", "road", "offroad"):
            delta = int(row["b_" + field]) - int(row["edge_" + field])
            need(
                int(row[field + "_new"]) == (delta == 1)
                and int(row[field + "_removed"]) == (delta == -1),
                "risk delta",
            )
        need(
            int(row["gap"]) == (row["b_halo"] == "1" and row["oracle_halo"] == "0")
            and int(row["b_ne_oracle"]) == (which["b"] != which["oracle"])
            and int(row["cv_all_obs"]) == all(float(a["obs_min"]) <= 0.5 for a in plan)
            and int(row["ref_all_obs"])
            == all(float(a["recorded_min"]) <= 0.5 for a in ref)
            and int(row["all_road_tick1"]) == all(a["first_r"] == "1" for a in plan),
            "counterfactual or all-six risk",
        )
    for field in total:
        if field in ("label", "group", "session", "run", "nodes", "intervals"):
            continue
        if field.endswith("_clear_six"):
            expected = sum(
                int(v[field.removesuffix("_six")]) == 6 for v in visibility[:-1]
            )
        else:
            source = rows if field in rows[0] else visibility
            expected = sum(int(z[field]) for z in source[:-1])
        need(int(total[field]) == expected, ("risk total", total["label"], field))


def verify_online(root, clocks, data):
    online = {r["session"]: r for r in clocks if r["group"] in ("B", "shadow")}
    sizes = {"S1c": 112, "S2": 113, "S3": 113, "S4": 114, "S5": 113}
    need(
        {r["label"] for r in clocks}
        == {g + "-" + r for g in ("A", "B", "C") for r in sizes} | {"shadow-S2"},
        "cohort",
    )
    for run, n in sizes.items():
        rs = [r for r in clocks if r["run"] == run]
        for col in (
            "scene",
            "asset_sha",
            "first",
            "last",
            "planned_last",
            "source_last",
            "world_sha",
            "actual_seed",
        ):
            need(len({x[col] for x in rs}) == 1, ("pair", run, col))
        need(all(int(x["nodes"]) == n for x in rs), "size")
    first_inputs = grouped(root / "first_inputs.csv")
    need(set(first_inputs) == {r["session"] for r in clocks}, "first/session")
    movement = grouped(root / "motion.csv")
    contacts = grouped(root / "contacts.csv")
    for r in clocks:
        sid = r["session"]
        (h,) = first_inputs[sid]
        need(
            h["seed"] == r["actual_seed"]
            and h["sdk_sha256"] == data["choices"][sid][0]["sdk_sha256"],
            "input seal",
        )
        active = set()
        spans = []
        current = {}
        for i, (m, event) in enumerate(
            zip(movement[sid], data["events"][sid], strict=True)
        ):
            now = set(m["contact_ids"].split("|")) - {"-"}
            need(
                int(m["t0_us"]) == int(event["ts"])
                and bool(now) == bool(float(event["collision_any"])),
                "actual collision",
            )
            for x in now:
                if x not in active:
                    current[x] = [x, i, 0]
                    spans.append(current[x])
                current[x][2] += 1
            active = now
        need(
            sorted(spans)
            == sorted(
                [x["actor"], int(x["first_step"]), int(x["samples"])]
                for x in contacts[sid]
            ),
            "episodes",
        )
    new = {
        k: grouped(root / (k + ".csv"))
        for k in (
            "observations",
            "prefix_checks",
            "recorded",
            "visibility",
            "risk_summary",
            "edge_cache",
            "risk_steps",
        )
    }
    need(all(set(k) == set(online) for k in new.values()), "online keys")
    manifests = {z["path"]: z["sha256"] for z in table(root / "local_files.csv")}
    container = json.loads((root / "tests/container.json").read_text())
    paths = container["paths"]
    for name, value in container["bundle"].items():
        if name != "span.so":
            path = root / "code/runtime_only" / name
            need(
                hashlib.sha256(path.read_bytes()).hexdigest() == value,
                "runtime file " + name,
            )
    need(
        "RecordedWorld"
        not in (root / "code/runtime_only/step_C/online_c02/world.py").read_text()
        and not any(
            "source.py" in s or "a01r" in s or s.endswith(".csv")
            for s in container["bundle"]
        ),
        "runtime isolation",
    )
    for sid, r in online.items():
        label = r["label"]
        g = json.loads((root / "tests" / label / "gate.json").read_text())
        n = sizes[r["run"]]
        first = int(r["first"])
        need(
            g["status"] == "PASS"
            and g["session"] == sid
            and g["nodes"] == n
            and g["world_sha"] == r["world_sha"],
            "gate",
        )
        need(
            hashlib.sha256(
                (root / "tests" / label / "sealed.json").read_bytes()
            ).hexdigest()
            == g["seal"],
            "job manifest",
        )
        base = root / "tests" / label
        setup = json.loads((base / "runtime.json").read_text())
        ledger = json.loads((base / "sealed.json").read_text())
        start = json.loads((base / "live/start.json").read_text())
        end = json.loads((base / "live/complete.json").read_text())
        need(
            start["origins"] == end["origins"] == paths
            and end["steps"] == n
            and setup["binding"]["extension"] == container["bundle"]
            and setup["exit_code"] == 0
            and setup["runtime_mounts"]["/opt/b02"] == [g["job"] + "/extension", False],
            "imports",
        )
        for file, value in ledger.items():
            key = "runs/" + label + "/" + Path(g["job"]).name + "/" + file
            need(manifests[key] == value, "inventory " + key)
        for file, value in setup["binding"]["configs"].items():
            need(
                hashlib.sha256((base / "config" / file).read_bytes()).hexdigest()
                == value,
                "native config",
            )
        recs = new["recorded"][sid]
        pre = new["prefix_checks"][sid]
        v = new["visibility"][sid]
        obs = new["observations"][sid]
        q = data["choices"][sid]
        need(len(recs) == 6 * n and len(obs) == n + 20 and len(v) == n, "breadth")
        need([int(x["step"]) for x in pre] == [0, n // 2, n - 1], "prefix stops")
        for p in pre:
            i = int(p["step"])
            need(
                int(p["frames"]) == 21 + i
                and p["t0_us"] == p["latest_us"] == q[i]["t0_us"]
                and p["winner"] == q[i]["winner"]
                and p["agree"] == "1",
                "prefix",
            )
            need(
                max(
                    float(p[k])
                    for k in ("S_max", "Q_max", "velocity_max", "forecast_max")
                )
                < 1e-8,
                "truncation",
            )
        prev = 0
        misses = 0
        for j, x in enumerate(obs):
            i = j - 20
            t = first + i * 100000
            need(
                int(x["step"]) == i
                and int(x["t_us"]) == t == int(x["observed_through_us"])
                and int(x["frames"]) == min(j + 1, 21)
                and int(x["warmup"]) == int(i < 0)
                and int(x["empty"]) == int(int(x["objects"]) == 0)
                and prev < int(x["begin"]) <= int(x["ready"]) <= int(x["written"])
                and float(x["max_pose_error"]) == int(x["identity_mismatch"]) == 0,
                "committed history",
            )
            prev = int(x["written"])
            if i < 0:
                continue
            c = q[i]
            cache = new["edge_cache"][sid][i]
            need(
                cache["t0_us"] == c["t0_us"]
                and cache["replay_original"] == c["edge"]
                and ledger[f"live/choice_{i:03d}.npz"] == c["sha256"]
                and ledger[f"trace/sdk_{t}.npz"] == c["sdk_sha256"],
                "individual payload",
            )
            if i:
                need(
                    cache["previous_id"] == q[i - 1]["t0_us"]
                    and cache["previous_edge"] == q[i - 1]["edge"]
                    and cache["previous_sent"] == q[i - 1]["sent"]
                    and max(
                        float(cache[k])
                        for k in ("cache_vs_edge_m", "cache_vs_edge_rad")
                    )
                    < 0.001,
                    "Edge history",
                )
            else:
                need(
                    cache["previous_id"] == "NA" and c["edge"] == "0",
                    "new Edge session",
                )
            need(
                c["observed_through_us"] == x["t_us"] == c["t0_us"] == v[i]["t0_us"]
                and c["frames"] == "21"
                and c["first"] == x["first_prediction"]
                and c["last"] == x["last_prediction"]
                and int(x["order_asl_actor"]) < int(x["order_asl_request"])
                and prev < int(c["input_ns"])
                and (
                    not i
                    or int(data["controls"][sid][i - 1]["done_ns"]) < int(x["begin"])
                )
                and c["intended"] == c["sent"]
                and int(c["seed"]) == int(r["actual_seed"]) + i,
                "same step",
            )
            repl = data["replay_check"][sid][i]
            need(
                max(
                    float(repl[k])
                    for k in (
                        "attribution_diff",
                        "box_o_max",
                        "box_r_max",
                        "velocity_max",
                        "forecast_max",
                    )
                )
                < 1e-8,
                "replay",
            )
            cand = data["scores"][sid][i * 6 : i * 6 + 6]
            refs = []
            for k, (a, b) in enumerate(zip(cand, recs[i * 6 : i * 6 + 6], strict=True)):
                need(
                    b["t0_us"] == c["t0_us"]
                    and b["k"] == str(k)
                    and b["b_idx"] == c["winner"]
                    and b["edge_idx"] == c["edge"]
                    and b["b_first"] == a["first_c"]
                    and near(a["obs_min"], b["forecast_min"]),
                    "same state",
                )
                d = float(b["recorded_min"])
                u = min(1, max(0, (d - 0.5) / 9.5))
                w = min(1, max(0, (float(a["road_min"]) - 0.5) / 1.5))
                refs.append(
                    a
                    | dict(
                        S=b["recorded_S"],
                        Q=b["recorded_Q"],
                        obs_min=d,
                        first_c=b["recorded_first"],
                        safety=min(u * (2 - u), w * (2 - w)),
                    )
                )
                need((d == 0) == bool(int(b["recorded_raw"])), "recorded overlap")
            idx = independent_scores(refs, int(c["edge"]))
            need(
                all(int(y["oracle_idx"]) == idx for y in recs[i * 6 : i * 6 + 6]),
                "diagnostic rerank",
            )
            if i < n - 1:
                u = data["controls"][sid][i]
                for axis in "xyz":
                    # choices uses NumPy's short float32 representation. The
                    # JSON-derived next position preserves all of its digits.
                    wire = struct.pack("!f", float(q[i + 1][axis]))
                    need(
                        struct.unpack("!f", wire)[0] == float(u["next_" + axis]),
                        ("next rig", sid, i, axis),
                    )
                win = int(c["winner"])
                misses += int(
                    not int(cand[win]["first_c"]) and int(refs[win]["first_c"]) > 0
                )
        (risk,) = new["risk_summary"][sid]
        check_risk(new["risk_steps"][sid], risk, v, q, data["scores"][sid], recs)
        need(
            int(risk["misses"]) == misses
            and int(risk["issued"])
            == g["issued"]
            == sum(z["sent"] != z["edge"] for z in q[:-1]),
            "risk summary",
        )
    old = table(root / "tests/history/session.csv")
    need(
        len(old) == 678 and all(z["agree"] == "1" and z["frames"] == "21" for z in old),
        "history",
    )
    print(
        "PASS 798 committed observations, 18 prefixes, 4068 same-state diagnostics, 678 history nodes, contacts"
    )


def supplementary(root, clocks):
    byid = {z["session"]: z for z in clocks}
    attempts = table(root / "attempts.csv")
    order = ["shadow-S2", "B-S2", "B-S4", "B-S5", "B-S1c", "B-S3"]
    success = [r for r in attempts if r["status"] == "verified"]
    need(
        [r["label"] for r in success] == order
        and sum(int(r["counted"]) for r in attempts) == 5,
        "launch order",
    )
    need(len({r["session"] for r in attempts}) == len(attempts), "session reuse")
    seen = defaultdict(list)
    for r in attempts:
        sid = r["session"]
        lab = r["label"]
        seen[lab].append(r)
        need(
            r["sent"] == r["returned"]
            and r["seed"] == r["first_seed"]
            and int(r["attempt"]) == len(seen[lab]),
            "attempt status",
        )
        if r["status"] == "verified":
            need(
                byid[sid]["label"] == lab
                and r["decisions"] == byid[sid]["nodes"]
                and r["sent"] == byid[sid]["intervals"],
                "accepted",
            )
        else:
            need(
                sid not in byid
                and r["counted"] == "0"
                and r["status"] == "technical_exit",
                "partial cohort",
            )
            d = root / "tests" / "technical" / Path(r["job"]).name
            proof = json.loads((d / "failure.json").read_text())
            need(
                proof["session"] == sid
                and proof["published"] == int(r["sent"])
                and proof["t0_us"] == int(r["stop_us"]),
                "technology",
            )
            points = table(d / "unscored.csv")
            need(
                len(points) == 384
                and sum(z["rm"] != "0" for z in points) == int(r["unknown_road"])
                and all(z["om"] == "0" and z["t0_us"] == r["stop_us"] for z in points)
                and int(r["last_sent_us"]) + 100000 == int(r["stop_us"]),
                "unknown mask",
            )
            need(
                hashlib.sha256((d / "files.json").read_bytes()).hexdigest()
                == r["sha256"],
                "technical manifest",
            )
    for lab, items in seen.items():
        need(
            len({x["seed"] for x in items}) == 1 and items[-1]["status"] == "verified",
            "seed or retry order",
        )
    names = (
        "ttc",
        "proximity",
        "exposure",
        "plan_errors",
        "matched_windows",
        "contacts",
        "controls",
    )
    tabs = {k: grouped(root / (k + ".csv")) for k in names}
    for sid, clk in byid.items():
        n = int(clk["nodes"])
        target = tabs["proximity"][sid]
        need(
            len(target) == n and len(tabs["plan_errors"][sid]) == n - 1,
            "additional data",
        )
        for ev, control in zip(
            tabs["plan_errors"][sid], tabs["controls"][sid][:-1], strict=True
        ):
            need(
                ev["sent"] == control["sent"] and ev["t0_us"] == control["t0_us"],
                "issued metric",
            )
        all_stages = {r["stage"]: r for r in tabs["ttc"][sid]}
        first = next((i for i, z in enumerate(target) if int(z["contacts"])), n)
        for name, ix in (
            ("full", range(n)),
            ("before_first_contact", range(first)),
            (
                "outside_contact",
                [i for i, z in enumerate(target) if not int(z["contacts"])],
            ),
            ("during_contact", [i for i, z in enumerate(target) if int(z["contacts"])]),
        ):
            h = all_stages[name]
            eligible = [
                target[i] for i in ix if i < n - 1 and target[i]["ttc_valid"] == "True"
            ]
            below = sum(
                k["ttc_xy_s"] != "NA" and float(k["ttc_xy_s"]) < 1.5 for k in eligible
            )
            need(
                near(h["valid_s"], len(eligible) / 10)
                and int(h["samples"]) == len(ix)
                and (
                    near(h["below_s"], below / 10) if eligible else h["below_s"] == "NA"
                ),
                "TTC",
            )
        (details,) = tabs["exposure"][sid]
        need(
            int(details["contact_episodes"]) == len(tabs["contacts"][sid])
            and int(details["fault_at_onset"])
            == sum(z["first_kind"] != "rear" for z in tabs["contacts"][sid])
            and int(details["fault_ever"])
            == sum(z["first_fault_us"] != "NA" for z in tabs["contacts"][sid]),
            "fault timing",
        )
        for m in tabs["matched_windows"][sid]:
            h = round(10 * float(m["horizon_s"]))
            need(
                int(m["all_n"]) == n - h and int(m["matched_n"]) == n - 64,
                "time matched",
            )
            for stat in ("ADE", "FDE"):
                values = [
                    float(v[stat + "_m_" + str(h)])
                    for v in tabs["plan_errors"][sid][: n - h]
                ]
                # Compare a double sum to A's float32 reduction. The native
                # reproduction in exposure.combine checks exact float32 means.
                for sample, count in (("all", n - h), ("matched", n - 64)):
                    expected = math.fsum(values[:count]) / count
                    need(
                        math.isclose(
                            expected, float(m[f"{sample}_{stat}_m"]), rel_tol=4 * 2**-23
                        ),
                        ("plan accuracy", sid, stat, h, sample),
                    )
    print(
        "PASS",
        len(attempts),
        "attempts including",
        len(attempts) - 6,
        "technical exits; TTC, matched windows, episode directions",
    )


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
