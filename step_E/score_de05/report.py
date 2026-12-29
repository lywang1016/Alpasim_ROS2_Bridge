"""Join only sealed DE05 pairs. Fixed inputs and re-optimised historical frames stay separate."""

from collections import Counter
from pathlib import Path
import csv
import os
import numpy as np
from verify import rows, read, check
from step_B.online_de05.audit import check_inputs
from step_D.online_de05.protocol import ORDER

P, O, T, G, ORIG = [Path(os.environ[n]) for n in ("P", "O", "T", "G", "ORIG")]
ROOT = O / "closed_loop"
TABLE = O / "tables"
SCENES = ("S5", "S4", "S2")
GROUPS = "BCDE"
SCALARS = "U_common collision_any fault offroad collision_any_frames offroad_frames progress_at_end progress_scored driven_xy_m v_last_mps a_rms_mps2 jerk_rms_mps3 steer_rate_rms_rad_s planning_ms planning_p95_ms chain_ms optimizer_ms body_touch_frames halo_frames p_raw out_raw".split()


def write(name, data, columns=()):
    data = list(data)
    with (TABLE / (name + ".csv")).open("w", newline="") as f:
        names = list(dict.fromkeys(list(columns) + [k for r in data for k in r]))
        writer = csv.DictWriter(f, fieldnames=names, restval="NA")
        writer.writeheader()
        writer.writerows(
            {k: v if v is not None else "NA" for k, v in r.items()} for r in data
        )


def mean(values):
    return float(np.mean(values)) if len(values) else None


def values(rs, name):
    return [float(r[name]) for r in rs if r.get(name) not in ("NA", "", None)]


def ave(rs, name):
    return mean(values(rs, name))


def total(rs, name):
    return int(sum(values(rs, name)))


def fmt(x, d=4):
    return "NA" if x is None or x == "NA" else f"{float(x):.{d}f}"


def path_stats(label, gate):
    live = Path(gate["job"]) / "live"
    rows = []
    if label[0] in "BC":
        return rows
    for p in sorted(live.glob("search_*.json")):
        a = read(p)
        i = int(p.stem.split("_")[-1])
        solver = a["r27"]
        r = a["results"]
        mode = "G" if a["calls"] else "Z0"
        ref = r.get(mode)
        s = solver["selected"] if solver else -1
        picked = solver["all_trials"][s] if s >= 0 else None
        m = a["metrics"].get(mode, {})
        status = a["metrics"]["S_v2"]
        rows.append(
            dict(
                label=label,
                step=i,
                called=a["calls"],
                repair_only=int(status["all_infeasible"]),
                reasons="|".join(a["reasons"]),
                selected=s,
                fit_fix=a["fit_fix"],
                rejection=status["fit_rejection"],
                produced=int(s >= 0),
                valid=int(bool(solver and solver["valid"])),
                max_k=m.get("max_k"),
                max_offset=m.get("max_offset"),
                length=m.get("length"),
                reference=mode,
                checked=picked["checked"] if picked else None,
                geometric_feasible=int(bool(picked and picked["feasible"])),
                has_axis=int("length" in m),
                reference_available=int(bool(ref)),
                reference_F=ref["F"] if ref else None,
                reference_road=ref["road_ok"] if ref else None,
                st=a["st_calls"],
                option_ok=int(bool(r.get(a["branch"]))),
                F_recovered=int(bool(r["OUT"] and r["OUT"]["F"])),
                method=a["method"],
                actual_issue=int(i < gate["intervals"]),
            )
        )
    return rows


def attempt_rows():
    attempts = []
    for req in sorted((P / "runs").glob("*/*/request.json")):
        job = req.parent
        label = job.parent.name
        n = (
            sum(1 for _ in (job / "live/choices.jsonl").open())
            if (job / "live/choices.jsonl").is_file()
            else 0
        )
        g = (
            read(P / "reviews" / label / "gate.json")
            if (P / "reviews" / label / "gate.json").is_file()
            else {}
        )
        attempts.append(
            dict(
                label=label,
                path=str(job),
                directory=job.name,
                seed=read(req)["seed"],
                status=g.get("status", "pending")
                if str(job) == g.get("job")
                else "technical_or_other",
                finished=int((job / "finished.json").exists()),
                choices=n,
                stop=int((job / "live/no_output.json").exists()),
            )
        )
    return attempts


def collect(labels):
    sessions = []
    allsteps = []
    allnodes = []
    allstages = []
    first = Counter()
    rejected = Counter()
    recovery = []
    contacts = []
    trade = []
    for label in labels:
        folder = ROOT / label
        g = read(P / "reviews" / label / "gate.json")
        group, run = label.split("-")
        base = dict(
            label=label,
            group=group,
            run=run,
            status=g["status"],
            session=g["session"],
            nodes=g["nodes"],
            intervals=g["intervals"],
            U_common="NA",
            seal=g["seal"],
        )
        if g["status"] != "PASS":
            sessions.append(base)
            continue
        check(read(folder / "export.json")["seal"] == g["seal"], "receipt")

        def load(file):
            return rows(folder / (file + ".csv"))

        (o,) = load("outcome")
        stages = path_stats(label, g)
        allstages.extend(stages)
        decisions = load("decisions")
        allsteps.extend(decisions)
        pilot = load("pilot")
        allnodes.extend([z | dict(label=label) for z in pilot])
        actions = decisions[:-1]
        checks = load("delivery")
        costs = load("costs")[:-1]
        risk = load("plan_risk")
        shape = load("optimizer")
        moves = load("road")
        episodes = read(folder / "segments.json")
        for event in read(folder / "episodes.json"):
            first_fault = event["first_fault_us"]
            contacts.append(
                event
                | dict(
                    last_step=(event["last_us"] - int(o["first_decision_us"]))
                    // 100000,
                    first_fault_step=None
                    if first_fault is None
                    else (first_fault - int(o["first_decision_us"])) // 100000,
                    score_end_step=(
                        int(o["score_end_us"]) - int(o["first_decision_us"])
                    )
                    // 100000,
                    first_in_score=int(event["start_us"] <= int(o["score_end_us"])),
                    fault_in_score=int(
                        first_fault is not None
                        and first_fault <= int(o["score_end_us"])
                    ),
                    U=o["U_common"],
                )
            )
        recovery.extend(episodes)
        for phase in [
            "body_touch",
            "body_halo",
            "grid_touch",
            "grid_halo",
            "offroad",
            "collision_any",
        ]:
            spans = [e for e in episodes if e["kind"] == phase]
            base.update(
                {
                    phase + "_episodes": len(spans),
                    phase + "_recovered": sum(not e["right_censored"] for e in spans),
                    phase + "_first_clear_s": spans[0]["time_to_first_clear_s"]
                    if spans
                    else None,
                }
            )
        cycle = np.array(
            [
                sum(
                    float(row[k])
                    for k in ("snapshot_ms", "score_ms", "optimizer_ms", "prepare_ms")
                )
                for row in costs
            ]
        )
        base.update(o)
        base.update(
            planning_ms=cycle.mean(),
            planning_median_ms=np.median(cycle),
            planning_p95_ms=np.percentile(cycle, 95),
            optimizer_ms=ave(costs, "optimizer_ms"),
            chain_ms=ave(costs, "chain_ms"),
            hook_ms=ave(costs, "hook_ms"),
            control_over_100ms=int((cycle > 100).sum()),
            control_n=len(checks),
            exact_mpc=total(checks, "exact_mpc"),
            max_reference_m=g["max_ref_m"],
            max_reference_rad=g["max_ref_rad"],
            body_min_gap_m=min(values(moves, "gap_m")),
            body_touch_frames=total(moves, "body_touch"),
            halo_frames=total(moves, "body_halo"),
            body_exposure_m_s=sum(max(0, 0.5 - v) for v in values(moves, "gap_m"))
            * 0.1,
            raw_contacts=len(read(folder / "episodes.json")),
            traces=read(folder / "export.json")["rows"],
        )
        for tag, prefix in [("P", "p"), ("OUT", "out")]:
            rs = [r for r in risk if r["plan"] == tag]
            check(len(rs) == g["intervals"], "risk")
            for field, key in [
                ("grid_obs_tick", "raw"),
                ("grid_road_tick", "raw_road"),
                ("native_collision_tick", "native_future_collision"),
                ("native_offroad_tick", "native_future_offroad"),
                ("halo_road_tick", "road_hit"),
                ("halo_obs_tick", "obs_hit"),
            ]:
                base[prefix + "_" + key] = sum(float(r[field]) > 0 for r in rs)
        for k in (
            "all_infeasible",
            "repair_only",
            "all_obs_hit",
            "all_road_hit",
            "stomp_calls",
            "st_calls",
            "optimizer_adopted",
            "optimizer_eligible",
            "pool_legal",
            "pool_size",
            "pool_unknown_or_unsupported",
        ):
            base[k] = total(actions, k)
        for name in ("pure", "retain", "speed", "reshape", "zero_refit"):
            base[name] = sum(r["kind"] == name for r in actions)
        base["changed_wire"] = len(checks) - total(checks, "matches_parent")
        base["issued_nonzero_1cm"] = sum(
            d["kind"] == "reshape" and float(a["axis_max_offset"]) > 0.01
            for a, d in zip(shape, actions)
        )
        base["all_infeasible_nodes"] = total(decisions, "all_infeasible")
        base["timing_near_stop"] = sum(
            float(r["next_vx"]) < 0.5 for r in load("controls")[:-1]
        )
        for z in load("scores"):
            pop = "terminal" if int(z["step"]) == g["intervals"] else "action"
            for role in ["SDK", "winner"] if z["win"] == "1" else ["SDK"]:
                for kind in "cr":
                    first[group, run, pop, role, kind, int(z["first_" + kind])] += 1
        if group in "DE":
            for d in actions:
                rejected[group, run, "decision", d["decision_reason"]] += 1
                for n in ("p", "ref", "option", "out"):
                    if d.get(n + "_F") in (None, "NA"):
                        continue
                    for kind in "cr":
                        first[
                            group, run, "action", n, kind, int(d[n + "_first_" + kind])
                        ] += 1
                if d["kind"] != "retain":
                    row = dict(
                        label=label,
                        step=d["step"],
                        kind=d["kind"],
                        reason=d["decision_reason"],
                        p_eligible=d["p_eligible"],
                        first_r=d["p_first_r"],
                        out_first_r=d["out_first_r"],
                        first_c=d["p_first_c"],
                        out_first_c=d["out_first_c"],
                    )
                    for k in (
                        "integral_r_m_sec",
                        "integral_c_m_sec",
                        "peak_r_m",
                        "peak_c_m",
                        "risk_c",
                        "risk_r",
                        "comfort",
                        "progress",
                        "end_s",
                        "S",
                    ):
                        p, q = float(d["p_" + k]), float(d["out_" + k])
                        row.update({"P_" + k: p, "OUT_" + k: q, "delta_" + k: q - p})
                    row["small_gain_large_loss"] = int(
                        -0.02 <= row["delta_integral_r_m_sec"] <= 0
                        and row["P_integral_r_m_sec"] > 0
                        and row["delta_comfort"] <= -0.10
                    )
                    row["road_area_worse"] = int(row["delta_integral_r_m_sec"] > 1.0e-9)
                    row["road_peak_worse"] = int(row["delta_peak_r_m"] > 1.0e-9)
                    row["short_half"] = int(row["OUT_end_s"] < 0.5 * row["P_end_s"])
                    trade.append(row)
            for z in load("trace_index"):
                if z["key"] == "SDK":
                    continue
                tag = z["key"] if z["key"] in ("P", "G", "Z0") else "SEARCH"
                rejected[
                    group, run, tag, "eligible" if z["eligible"] == "1" else z["reject"]
                ] += 1
        sessions.append(base)
    write("sessions", sessions)
    write(
        "contacts",
        contacts,
        ["label", "actor", "first_step", "last_step", "first_kind"],
    )
    write("attempts", attempt_rows())
    write("steps", allsteps)
    write("pilot", allnodes)
    write("path_stages", allstages)
    write("tradeoffs", trade)
    write(
        "small_gain_large_loss",
        [v for v in trade if v["small_gain_large_loss"]],
        list(trade[0]) if trade else ("label", "step"),
    )
    write("recovery", recovery, ["label", "kind"])
    write(
        "first_touch",
        [
            dict(group=g, run=r, population=a, role=b, layer=k, first_tick=f, count=n)
            for (g, r, a, b, k, f), n in sorted(first.items())
        ],
    )
    write(
        "reasons",
        [
            dict(group=g, run=r, role=t, reason=w, count=n)
            for (g, r, t, w), n in sorted(rejected.items())
        ],
    )
    return sessions, allsteps, allstages, trade


AR, K, PRE, PA = [Path(os.environ[n]) for n in ("AR", "K", "PRE", "PA")]
MEASURES = """U_common progress_at_end progress_scored driven_xy_m v_last_mps a_rms_mps2 jerk_rms_mps3
body_min_gap_m body_halo_first_clear_s body_exposure_m_s halo_frames body_touch_frames collision_any
collision_any_frames collision_front collision_lateral collision_rear fault fault_frames offroad
offroad_frames mpc_failed exact_mpc all_infeasible stomp_calls st_calls""".split()


def paired(sessions):
    base = {r["label"]: r for r in rows(AR / "tables/sessions.csv")}
    now = {r["label"]: r for r in sessions}
    source = rows(K / "fixtures/DE04_baseline.csv")
    for item in source:
        for k, v in item.items():
            check(v == base[item["label"]][k], ("baseline", k, item["label"]))

    def diff(a, b, new, old):
        out = dict(
            label=a["label"],
            run=a["run"],
            first=a["label"],
            second=b["label"],
            first_status=a["status"],
            second_status=b["status"],
            cut_first=a.get("score_end_reason"),
            cut_second=b.get("score_end_reason"),
        )
        for k in MEASURES:
            x, y = a.get(k), b.get(k)
            out.update(
                {
                    new + "_" + k: x,
                    old + "_" + k: y,
                    "delta_" + k: None
                    if x in ("NA", "", None) or y in ("NA", "", None)
                    else float(x) - float(y),
                }
            )
        return out

    write("versions", [diff(now[k], base[k], "DE05", "DE04") for k in ORDER])
    write(
        "paired",
        [
            diff(now[f"{g}-{r}"], now[f"{h}-{r}"], "refined", "pure")
            | dict(pair=f"{g}-{h}")
            for r in SCENES
            for g, h in ("DB", "EC")
        ],
    )


def masks(label):
    """Separate the disjoint trace rows from the OUT subset and from actual road observations."""
    d = ROOT / label
    rec = rows(d / "trace_index.csv")
    ds = rows(d / "decisions.csv")
    with np.load(d / "traces.npz") as z:
        m = z["rm"] == 0
        grid = m & (z["road"] <= 0.5)
        geom = m & (z["box_r"] <= 0.5)
        official = z["hit_r"]
        bad = (grid != z["hit_r_grid"]) | (geom != z["hit_r_geom"])
        error = m & (geom != official)
        check(
            not bad.any() and not error.any() and not official[~m].any(),
            label + " road",
        )
    ranked = np.array([r["ranked"] == "1" for r in rec])
    step = np.array([int(r["step"]) for r in rec])
    role = np.array(
        [r["key"] if r["key"] in ("P", "SDK", "G", "Z0") else "SEARCH" for r in rec]
    )

    def describe(name, ids):
        def count(a):
            return int(np.count_nonzero(a[ids]))

        return dict(
            label=label,
            population=name,
            nodes=len(set(step[ids])),
            issued_nodes=len(set(step[ids]) - {len(ds) - 1}),
            traces=int(ids.sum()),
            ranked=int(ranked[ids].sum()),
            valid_frames=count(m),
            masked_frames=count(~m),
            grid_hits=count(grid),
            geom_hits=count(geom),
            both=count(grid & geom),
            grid_only=count(grid & ~geom),
            geom_only=count(geom & ~grid),
            neither=count(m & ~geom & ~grid),
            official=count(official & m),
            mismatch=count(error),
            diag_error=count(bad),
            grid_traces=count(grid.any(1)),
            geom_traces=count(geom.any(1)),
            disagreement_traces=count((grid != geom).any(1)),
            disagreement_nodes=len(set(step[ids & (grid != geom).any(1)])),
        )

    out = [
        describe("all", np.ones(len(step), bool)),
        describe("ranked", ranked),
        describe("unranked", ~ranked),
        describe("terminal", step == len(ds) - 1),
    ]
    for name in ("SDK", "P", "G", "Z0", "SEARCH"):
        out.append(describe(name, role == name))
    ids = np.zeros(len(rec), bool)
    ids[[int(r["out_row"]) for r in ds[:-1]]] = True
    out.append(describe("OUT_subset", ids))
    return out


def stats(sessions, decisions, stages, trade):
    counts = []
    summary = []
    repair = []
    cases = []
    actual = []
    seeds = []
    s2 = []
    for entry in sessions:
        label = entry["label"]
        if entry["status"] != "PASS":
            continue
        path = ROOT / label
        counts.extend(masks(label))
        d = [r for r in decisions if r["label"] == label and r["issued"] == "1"]
        a = [r for r in stages if r["label"] == label]
        delivery = rows(path / "delivery.csv")
        control_log = rows(path / "controls.csv")
        clock = read(path / "evidence/request.json")
        old = read(AR / "closed_loop" / label / "evidence/request.json")
        check(clock == old, ("request drift", label))
        seeds.append(
            dict(
                label=label,
                session=entry["session"],
                seed=clock["seed"],
                same_request=True,
                **{
                    "source_session" if k == "session" else k: v
                    for k, v in clock["clock"].items()
                },
            )
        )
        road = rows(path / "road.csv")
        for i, r in enumerate(road):
            check(
                int(r["body_halo"]) == (float(r["gap_m"]) <= 0.5)
                and int(r["grid_halo"]) == (float(r["grid_m"]) <= 0.5),
                "road state",
            )
            actual.append(
                r
                | dict(
                    terminal=int(i == len(d)),
                    depth_buffer_m=max(0, 0.5 - float(r["gap_m"])),
                )
            )
        for r in read(path / "segments.json"):
            if r["kind"] in ("offroad", "collision_any", "fault", "body_touch"):
                cases.append(r)
        for i, r in enumerate(d):
            if int(r["all_infeasible"]):
                repair.append(r | dict(exact_mpc=delivery[i]["exact_mpc"]))
            if label.endswith("S2") and (
                i == 107 or r.get("fit_rejected") not in (None, "NA", "")
            ):
                s2.append(
                    r
                    | dict(
                        exact_mpc=delivery[i]["exact_mpc"],
                        wire=delivery[i]["out_wire"],
                        request=delivery[i]["request_wire"],
                        mpc_gap=delivery[i]["out_mpc_m"],
                        local_OUT_to_mpc_m=control_log[i]["mpc_vs_out_m"],
                    )
                )
        info = dict(
            label=label,
            controls=len(d),
            all_F0=total(d, "all_infeasible"),
            forced=total(d, "repair_only"),
            repaired=sum(int(r["repair_only"]) and int(r["out_F"]) for r in d),
            st=total(d, "st_calls"),
            stomp=total(d, "stomp_calls"),
            fits_rejected=sum(r["rejection"] is not None for r in a),
            ref_F0_st=sum(r["reference_F"] == 0 and r["st"] for r in a),
            eligible_options=total(d, "optimizer_eligible"),
            adopted=total(d, "optimizer_adopted"),
            nonzero_shape=total(d, "offset_nonzero"),
            pool_scored=total(d, "pool_size"),
            pool_legal=total(d, "pool_legal"),
            f_failures=sum(r["out_F"] == "0" for r in d),
            mpc=total(delivery, "exact_mpc"),
        )
        for name in ("future_road", "current_contact", "dense_road", "all_infeasible"):
            info[name] = sum(name in r["reasons"].split("|") for r in a)
        for name in ("P", "G", "Z0", "SEARCH"):
            info["out_" + name] = sum(r["out_method"] == name for r in d)
        summary.append(info)
    write("sessions", sessions)
    write("road_consistency", counts)
    write("road_actual", actual)
    write("branches", summary)
    write(
        "all_infeasible",
        repair,
        ["label", "step", "parent_idx", "repair_only", "out_F", "exact_mpc"],
    )
    write("safety_events", cases, ["label", "kind", "first", "last", "samples"])
    write("clocks", seeds)
    write(
        "providers",
        [check_inputs(ROOT / r["label"]) for r in sessions if r["status"] == "PASS"],
    )
    write("S2_focus", s2)
    paired(sessions)


def s4():
    out = []
    for version, base in (("DE04", AR), ("DE05", O)):
        actor = rows(base / "tables/S4_actor11.csv")
        for group in "BCDE":
            label = group + "-S4"
            values = [r for r in actor if r["label"] == label]
            if not values:
                continue
            folder = base / "closed_loop" / label
            (o,) = rows(folder / "outcome.csv")
            episodes = [
                a for a in read(folder / "episodes.json") if str(a["actor"]) == "11"
            ]
            events = rows(folder / "events.csv")
            contact = [i for i, r in enumerate(values) if int(r["contact"])]
            check(len(contact) == sum(r["samples"] for r in episodes), "actor match")
            closest = min(values, key=lambda r: float(r["gap_m"]))
            k = contact[0] if contact else None
            prefix = [e for e in events if e["in_score"] == "1"]
            out.append(
                dict(
                    version=version,
                    label=label,
                    min_m=closest["gap_m"],
                    closest_step=closest["step"],
                    first=k,
                    first_kind=episodes[0]["first_kind"] if episodes else None,
                    last=contact[-1] if contact else None,
                    episodes=len(episodes),
                    contact_frames=len(contact),
                    contact_duration_s=len(contact) * 0.1,
                    max_consecutive=max((r["samples"] for r in episodes), default=0),
                    first_fault_step=next(
                        (i for i, r in enumerate(events) if float(r["fault"])), None
                    ),
                    cut_step=len(prefix) - 1,
                    fault_in_score=total(prefix, "fault"),
                    cut=o["score_end_reason"],
                    full_fault=o["fault"],
                    full_offroad=o["offroad"],
                    U=o["U_common"],
                )
            )
    write("S4_summary", out)


if __name__ == "__main__":
    stats(*collect(ORDER))
    s4()
