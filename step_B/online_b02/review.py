"""Readable cost and audit summaries from the sealed CSVs. All decisions use original indices."""

import csv
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path


def read(root, name):
    with (root / (name + ".csv")).open(newline="") as f:
        return list(csv.DictReader(f))


def dump(root, name, rows):
    with (root / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def percentile(a, q):
    s = sorted(a)
    b = q * (len(s) - 1)
    lo = math.floor(b)
    return s[lo] + (s[math.ceil(b)] - s[lo]) * (b - lo)


def by_label(root, name):
    out = defaultdict(list)
    for z in read(root, name):
        out[z["label"]].append(z)
    return out


def run(root):
    tables = {
        f: by_label(root, f)
        for f in (
            "choices",
            "controls",
            "observations",
            "coverage",
            "costs",
            "edge_cache",
            "motion",
            "replay_check",
            "geometry",
            "events",
            "outcomes",
            "scores",
        )
    }
    phase = []
    summary = []
    missing = []
    for c in read(root, "clocks"):
        label = c["label"]
        group = c["group"]
        ident = {k: c[k] for k in ("label", "group", "run", "session")}
        d = {k: t[label] for k, t in tables.items()}
        q = d["choices"]
        ctrl = d["controls"][:-1]
        n = len(ctrl)
        replay = d["replay_check"][: n + 1]
        joined = []
        for x, y in zip(q[:-1], ctrl, strict=True):
            for key in ("session", "step", "t0_us", "sent"):
                if x[key] != y[key]:
                    raise ValueError((label, key))
            joined.append(
                x
                | y
                | dict(
                    request_to_cmd_ms=(int(y["rpc_end_ns"]) - int(x["driver_start_ns"]))
                    / 1e6
                )
            )
        (cost,) = d["costs"]
        for key in (
            "model",
            "driver",
            "observation",
            "observation_write",
            "query_score",
            "evidence",
            "hook",
            "solve",
            "controller",
            "ctrl_rpc",
            "request_to_cmd",
        ):
            field = key + "_ms"
            values = [float(r[field]) for r in joined if r.get(field, "NA") != "NA"]
            if not values:
                continue
            if len(values) != n:
                raise ValueError((label, field))
            value = dict(
                p50_ms=percentile(values, 0.50),
                p95_ms=percentile(values, 0.95),
                sum_s=sum(values) * 0.001,
            )
            for k, v in value.items():
                if not math.isclose(v, float(cost[key + "_" + k]), abs_tol=1e-8):
                    raise ValueError((label, key, k, v))
            phase.append(
                ident
                | dict(
                    phase=key,
                    n=n,
                    **value,
                    mean_ms=statistics.fmean(values),
                    max_ms=max(values),
                    over_100_ms=sum(v > 100 for v in values),
                )
            )
        issues = Counter()
        for x in q[:-1]:
            if x["progress_ok"] != "True":
                reasons = sorted(set(x["issues"].split("|")) - {"", "NA"})
                issues["+".join(reasons) or "no_common_reference"] += 1
        for key, v in issues.items():
            missing.append(ident | dict(issue=key, intervals=v))
        if group not in ("B", "shadow"):
            continue
        obs = d["observations"]
        cache = d["edge_cache"]
        changed = [
            y for x, y in zip(q[:-1], ctrl, strict=True) if x["edge"] != x["sent"]
        ]

        def high(rr, k):
            return max(float(z[k]) for z in rr)

        summary.append(
            ident
            | dict(
                nodes=n + 1,
                intervals=n,
                observations=len(obs),
                empty=sum(int(z["empty"]) for z in obs),
                on_time_min_ms=min(
                    float(z["commit_before_choose_ms"]) for z in obs[20:]
                ),
                order_min=min(
                    int(z["order_asl_request"]) - int(z["order_asl_actor"])
                    for z in obs[20:]
                ),
                proposals=sum(r["edge"] != r["winner"] for r in q[:-1]),
                issued=len(changed),
                distinct_from_edge_m_gt_1mm=sum(
                    float(y["mpc_vs_edge_m"]) > 0.001 for y in changed
                ),
                changed_min_m=min(
                    (float(y["mpc_vs_edge_m"]) for y in changed), default="NA"
                ),
                cache_vs_edge_m=high(cache[1:], "cache_vs_edge_m"),
                cache_vs_edge_rad=high(cache[1:], "cache_vs_edge_rad"),
                hypothetical_cache_changes=sum(int(z["would_differ"]) for z in cache),
                solved=sum(z["status"] == "solved" for z in ctrl),
                solver_failures=sum(int(z["failed"]) for z in ctrl),
                missing_progress=sum(issues.values()),
                **{
                    k: high(ctrl, k)
                    for k in (
                        "mpc_vs_request_m",
                        "mpc_vs_request_rad",
                        "mpc_vs_sdk_m",
                        "mpc_vs_sdk_rad",
                    )
                },
                **{
                    k: high(replay, k)
                    for k in (
                        "obs_max",
                        "road_max",
                        "mask_diff",
                        "S_max",
                        "Q_max",
                        "F_diff",
                        "V_max",
                        "forecast_max",
                        "velocity_max",
                        "attribution_diff",
                    )
                },
                **{
                    k: high(d["geometry"], k)
                    for k in (
                        "max_pos_m",
                        "max_rot_rad",
                        "EGO_center_m",
                        "EGO_angle_rad",
                        "wire_m",
                        "wire_rad",
                        "project_m",
                    )
                },
            )
        )
    dump(root, "phase_costs", phase)
    dump(root, "review_summary", summary)
    dump(root, "progress_issues", missing)
    print("Verified phase percentiles", len(phase), "new session audits", len(summary))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
