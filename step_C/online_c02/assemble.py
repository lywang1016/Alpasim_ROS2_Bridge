"""Produce package tables from verified, immutable readbacks."""

from .datasets import ALL, ROLES, X, stream
from .local import RUNS, G, O, P, a_job, load, np, read, require, rows, write
from .validate import job_for


def first_delta(index, x, y, keys, eps):
    for i, (u, v) in enumerate(zip(x, y, strict=True)):
        if np.linalg.norm([float(u[k]) - float(v[k]) for k in keys]) > eps:
            return index[i]
    return None


def pairing(left, right, summary):
    r = left.split("-")[1]
    a = summary[left]
    b = summary[right]
    for k in (
        "scene",
        "first",
        "last",
        "planned_last",
        "source_last",
        "nodes",
        "asset_sha",
        "world_sha",
        "actual_seed",
    ):
        require(a["clock"][k] == b["clock"][k], ("unmatched", k))
    for k in ("gt_line_m", "reachable_gt_m", "evaluation_end_us", "first_eval_us"):
        require(a["result"][k] == b["result"][k], k)
    pa = X / "tables" / left
    pb = X / "tables" / right
    aq = rows(pa / "choices.csv")
    bq = rows(pb / "choices.csv")
    ac = rows(pa / "controls.csv")[:-1]
    bc = rows(pb / "controls.csv")[:-1]
    t = int(aq[0]["t0_us"])
    idx = list(range(len(aq)))
    alpha = a_job(r)
    beta = a_job("R1") if right == "A-R1" else job_for(right)
    base = load(alpha / "trace" / f"sdk_{t}.npz")
    nxt = load(beta / "trace" / f"sdk_{t}.npz")
    x = stream(alpha, "inputs")[t]["hashes"]
    y = stream(beta, "inputs")[t]["hashes"]
    require(x.keys() == y.keys(), "sensor hash keys")
    joined = dict(
        run=r,
        pair=left + "__" + right,
        role=ROLES[r],
        A_session=a["clock"]["session"],
        other_session=b["clock"]["session"],
        first_us=t,
        evaluation_end_us=a["clock"]["last"],
        intervals=len(ac),
        seed=a["clock"]["actual_seed"],
        rig_0_m=np.linalg.norm([float(aq[0][k]) - float(bq[0][k]) for k in ("x", "y", "z")]),
        first_input_same=x == y,
        input0_diff_keys="|".join(k for k in x if x[k] != y[k]) or "-",
        rng_cpu_0_equal=np.array_equal(base["cpu_rng"], nxt["cpu_rng"]),
        rng_cuda_0_equal=np.array_equal(base["cuda_rng"], nxt["cuda_rng"]),
        candidates0_equal=all(np.array_equal(base[k], nxt[k]) for k in ("xyz", "rot")),
        xyz0_max_m=np.linalg.norm(base["xyz"] - nxt["xyz"], axis=-1).max(),
        first_actual_ctrl_diff=first_delta(idx, ac, bc, ["steer", "act"], 1e-6),
        first_rig_diff_1mm=first_delta(idx, aq, bq, ["x", "y", "z"], 0.001),
        max_rig_diff_m=max(
            np.linalg.norm([float(u[k]) - float(v[k]) for k in ("x", "y", "z")])
            for u, v in zip(aq, bq, strict=True)
        ),
    )
    return joined


def combine():
    tables = X / "tables"
    summary = {label: read(tables / label / "summary.json") for label in ALL}
    write(O / "clocks.csv", [b["clock"] for b in summary.values()])
    write(O / "coverage.csv", [b["coverage"] for b in summary.values()])
    write(O / "costs.csv", [b["cost"] for b in summary.values()])
    write(O / "outcomes.csv", [b["result"] for b in summary.values()])
    c = [k for k in ALL if not k.startswith("A-")]
    for table in ("geometry", "replay_check"):
        data = rows(G / "history" / (table + ".csv"))
        for label in c:
            data += rows(P / "reviews" / label / (table + ".csv"))
        write(O / (table + ".csv"), data)
    for table in ("choices", "controls", "scores", "diagnostics", "events", "motion"):
        write(
            O / (table + ".csv"),
            [
                {k: v or None for k, v in row.items()}
                for label in ALL
                for row in rows(tables / label / (table + ".csv"))
            ],
        )
    write(O / "contacts.csv", [e for label in ALL for e in read(tables / label / "episodes.json")])
    probes = [
        read(X / "fork" / k / "difference.json")
        for k in c
        if read(P / "reviews" / k / "gate.json")["first_switch"] is not None
    ]
    write(O / "mpc_forks.csv", probes)
    checks = []
    pairs = []
    for r in RUNS:
        left = "A-" + r
        right = "C-" + r
        match = pairing(left, right, summary)
        checks.append(match)
        p = {
            h: match[h]
            for h in (
                "run",
                "role",
                "first_us",
                "evaluation_end_us",
                "intervals",
                "first_actual_ctrl_diff",
                "first_rig_diff_1mm",
                "max_rig_diff_m",
            )
        }
        a = summary[left]["result"]
        b = summary[right]["result"]
        p.update(
            A_session=a["session"],
            C_session=b["session"],
            A_U_common=a["U_common"],
            C_U_common=b["U_common"],
            delta_U=b["U_common"] - a["U_common"],
            A_U_native_full=a["U_native_full"],
            C_U_native_full=None,
            C_first_switch=b["first_switch"],
            C_issued_switch=b["issued_switch"],
            C_all_risky=b["all_risky"],
            delta_net_m=b["net_along_gt_m"] - a["net_along_gt_m"],
        )
        for u, v in [("A", a), ("C", b)]:
            for field in [
                "score_end_us",
                "score_end_reason",
                "internal_nodes",
                "internal_fault",
                "internal_offroad",
                "progress_scored",
                "collision_any_us",
                "collision_rear_us",
                "collision_front_us",
                "collision_lateral_us",
                "fault_us",
                "offroad_us",
                "left_corridor_laterally_us",
                "net_along_gt_m",
                "driven_xy_m",
                "v_mean_mps",
                "a_rms_mps2",
                "jerk_rms_mps3",
                "steer_rate_rms_rad_s",
                "tracking_rmse_m",
                "tracking_p95_m",
                "reference_max_m",
                "progress_na_controls",
                "mpc_failed",
            ]:
                p[u + "_" + field] = v[field]
        pairs.append(p)
    checks.extend(pairing("A-S2", right, summary) for right in ("A-R1", "shadow-S2"))
    write(O / "matching.csv", checks)
    write(O / "local_pairs.csv", pairs)
    print(
        "5 unique pairs",
        sum(row["A_U_common"] for row in pairs) / 5,
        sum(row["C_U_common"] for row in pairs) / 5,
    )
    print("Excluding R1 and shadow from both means")


if __name__ == "__main__":
    combine()
