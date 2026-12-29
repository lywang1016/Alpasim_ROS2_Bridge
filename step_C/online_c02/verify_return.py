"""Stand-alone package verification. Python standard library only."""

import csv
import hashlib
import json
import math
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
            p.resolve().is_relative_to(root.resolve()) and name not in paths and not p.is_symlink(),
            name,
        )
        need(hashlib.sha256(p.read_bytes()).hexdigest() == value, name)
        paths.add(name)
    need(
        paths == {str(x.relative_to(root)) for x in root.rglob("*") if x.is_file()} - {"SHA256SUMS"},
        "manifest inventory",
    )
    print("SHA256SUMS", len(paths), "files OK")


def independent_scores(candidates, edge):
    order = []
    for k, x in enumerate(candidates):
        c, r = int(x["first_c"]), int(x["first_r"])
        need(
            int(x["k"]) == k and int(x["edge"]) == (k == edge) and 0 <= c <= 64 and 0 <= r <= 64,
            "index/first contact",
        )
        need(
            (c > 0) == (float(x["obs_min"]) <= 0.5) and (r > 0) == (float(x["road_min"]) <= 0.5),
            "margin",
        )

        def safety(d, limit):
            u = min(1.0, max(0.0, (float(d) - 0.5) / (limit - 0.5)))
            return u * (2 - u)

        v = min(safety(x["obs_min"], 10.0), safety(x["road_min"], 2.0))
        z = (6 * v + 7 * float(x["progress"]) + 4 * float(x["comfort"])) / 17
        Q = (1 + z) / 2 if x["F"] == "True" else 0.5 / (1 + float(x["V"]))
        S = (5 * c / 64 + (0 if r else 5)) if c else 20 + 40 * r / 64 if r else 80 + 20 * Q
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
        len(members) == len(clocks) == 12 and all(set(tbl) == members for tbl in data.values()),
        "session keys",
    )
    counts = Counter()
    byrun = {}
    for z in clocks:
        group = z["group"]
        session = z["session"]
        a = group == "A"
        first, plan, end, last, n = map(
            int, (z["first"], z["planned_last"], z["source_last"], z["last"], z["nodes"])
        )
        need(
            last == first + (min(plan, end - 6400000) - first) // 100000 * 100000
            and (n - 1) * 100000 == last - first > 0,
            "clock",
        )
        need(
            int(z["actual_last_us"]) == (end if a else last) and int(z["intervals"]) == n - 1,
            "actual stop",
        )
        v = {k: list_[session] for k, list_ in data.items()}
        need(
            len(v["scores"]) == len(v["diagnostics"]) == 6 * n
            and all(len(v[k]) == n for k in ("choices", "controls", "geometry", "events")),
            "length",
        )
        need(len(v["replay_check"]) == n + (int(z["tail"]) if a else 0), "tail length")
        need(all(row["status"] == "tail" for row in v["replay_check"][n:]), "tail grading")
        need(len(v["outcomes"]) == len(v["coverage"]) == len(v["costs"]) == 1, "outcome")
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
                all(int(x["step"]) == i and int(x["t0_us"]) == t for x in [q, ctrl, geom, replay])
                and int(event["ts"]) == t,
                "time alignment",
            )
            need(
                int(q["first"]) == t + 100000
                and int(q["last"]) == t + 6400000 <= end
                and int(geom["missing"]) == 0,
                "horizon",
            )
            need(max(float(geom[k]) for k in ("max_pos_m", "max_rot_rad")) < 0.001, "geometry")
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
                all(int(x["t0_us"]) == t and near(q["S" + str(k)], x["S"]) for k, x in enumerate(cand)),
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
                need(q["sent"] == ctrl["sent"] == "NA" and ctrl["steer"] == "NA", "terminal controls")
                continue
            target = pick if group == "C" else edge
            need(
                int(q["sent"]) == int(ctrl["sent"]) == target and int(cand[target]["issued"]) == 1,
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
                        float(x["along_gt_m"]) / float(x["reachable_gt_m"]), x["progress_rel_to_total"]
                    ),
                    "denominator",
                )
        failed = any(
            float(x[k])
            for x in events[: stop + 1]
            for k in ("collision_front", "collision_lateral", "offroad", "left_corridor_laterally")
        )
        score = (
            0
            if failed
            else 1.0
            if float(outcome["gt_line_m"]) < 5
            else min(1, max(0, float(events[stop]["progress_rel_to_total"])) / 0.8)
        )
        need(near(score, outcome["U_common"]) and (a or near(score, outcome["native_at_cut"])), "U")
        byrun[z["label"]] = (score, last)
    pairs = table(root / "local_pairs.csv")
    need(len(pairs) == 5 and {z["run"] for z in pairs} == {"S1c", "S2", "S3", "S4", "S5"}, "pairs")
    for p in pairs:
        for k in ("A", "C"):
            u, t = byrun[k + "-" + p["run"]]
            need(near(u, p[k + "_U_common"]) and t == int(p["evaluation_end_us"]), "pair mismatch")
    need(
        counts["A_tail"] == 378
        and counts["A_nodes"] == 678
        and counts["C_nodes"] == 565
        and counts["shadow_nodes"] == 113,
        "batch",
    )
    print("verified", json.dumps(dict(counts), sort_keys=True))
    print("PASS clocks, replay, thresholds, S, Q, ordering, causality, control, endpoints, U and pairs")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
