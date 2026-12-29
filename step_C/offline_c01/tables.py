"""Paired evaluation against native vectors. All reporting is post-selection."""

from collections import Counter
from guard import verify_lock
from common import *


def count(mask):
    return int(np.sum(mask))


def mean(x):
    return float(np.mean(x)) if len(x) else None


def number(x):
    return float(x) if x not in ("NA", "") else np.nan


def decode(v, kind):
    return "-" if v < 0 else ("O%03d" % (v + 1) if kind == "obs" else "edge_%04d" % v)


def source(label, idx):
    t = int(first(label))
    return idx[t - 1] if t else -1


def paired_times(a, b, prefix):
    both = (a > 0) & (b > 0)
    dt = (b[both] - a[both]) * 0.1

    def stats(ts):
        x = ts[ts > 0]
        return mean(0.1 * x)

    z = dict(
        edge_n=count(a > 0),
        win_n=count(b > 0),
        edge_mean_s=stats(a),
        win_mean_s=stats(b),
        both=count(both),
        later=count(dt > 0),
        same=count(dt == 0),
        earlier=count(dt < 0),
        paired_delta_s=mean(dt),
        paired_median_s=float(np.median(dt)) if len(dt) else None,
        removed=count((a > 0) & (b == 0)),
        introduced=count((a == 0) & (b > 0)),
        neither=count((a == 0) & (b == 0)),
    )
    return {prefix + "_" + k: v for k, v in z.items()}


def earliest(a, b):
    return np.where(a == 0, b, np.where(b == 0, a, np.minimum(a, b)))


def layers_table(v, g, subsets):
    result = []
    for s, idx in subsets.items():
        if not len(idx):
            continue
        for name, x, y, grid in [("obs", "vobj", "box_o", "obs"), ("road", "vroad", "box_r", "road")]:
            aa = v[x][idx]
            bb = g[y][idx]
            cc = g[grid][idx]
            known = np.isfinite(cc)
            seq = [
                ("native", aa),
                ("full_box_proxy", bb == 0),
                ("raw_grid", cc == 0),
                ("buffer", cc <= 0.5),
            ]
            for j, l in [(0, 1), (1, 2), (2, 3), (0, 2), (0, 3)]:
                prev, A = seq[j]
                next_, B = seq[l]
                for unit in ("pose", "window"):
                    if unit == "window":
                        a = A.any(-1)
                        b = B.any(-1)
                        ok = known.all(-1)
                    else:
                        a = A
                        b = B
                        ok = known
                    tp = count(ok & a & b)
                    fp = count(ok & ~a & b)
                    fn = count(ok & a & ~b)
                    tn = count(ok & ~a & ~b)
                    result.append(
                        dict(
                            scope=s,
                            layer=name,
                            starting=prev,
                            ending=next_,
                            unit=unit,
                            common=count(ok),
                            unknown=ok.size - count(ok),
                            original=tp + fn,
                            positive=tp + fp,
                            TP=tp,
                            FP=fp,
                            FN=fn,
                            TN=tn,
                            FNR=rate(fn, tp + fn),
                            FPR=rate(fp, tn + fp),
                        )
                    )
    write(OUT / "decomposition.csv", result)


def stream(v, g, d):
    header = IDX + [
        "tick",
        "future_us",
        "obs_mask",
        "road_mask",
        "obs_cap",
        "road_cap",
        "obs_m",
        "road_m",
        "nearest_o",
        "nearest_r",
        "obs_raw",
        "road_raw",
        "obs_buffer",
        "road_buffer",
        "full_box_obs_m",
        "box_edge_m",
        "box_target",
        "box_rail",
        "native_contact",
        "native_road",
        "native_target",
        "native_edge",
        "native_nearest_xy",
        "end_warning",
        "center_cross",
        "possible_outside",
        "anchor_m",
    ]
    with gzip.open(OUT / "signals.csv.gz", "wt", compresslevel=5, newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(header)
        for i, z in enumerate(d):
            for k in range(6):
                tag = [z["run"], z["step"], z["t0_us"], k]
                t0 = int(z["t0_us"])
                for tick in range(64):
                    s = i, k, tick
                    o, r = g["obs"][s], g["road"][s]
                    ok = np.isfinite(o)
                    rk = np.isfinite(r)
                    out.writerow(
                        tag
                        + [
                            tick + 1,
                            t0 + (tick + 1) * 100000,
                            g["om"][s],
                            g["rm"][s],
                            int(g["obs_cap"][s]),
                            int(g["road_cap"][s]),
                            o if ok else "",
                            r if rk else "",
                            decode(g["obs_id"][s], "obs"),
                            decode(g["road_id"][s], "road"),
                            int(o == 0) if ok else "",
                            int(r == 0) if rk else "",
                            int(o <= 0.5) if ok else "",
                            int(r <= 0.5) if rk else "",
                            g["box_o"][s] if ok else "",
                            g["box_r"][s] if rk else "",
                            decode(g["box_who"][s], "obs"),
                            decode(g["box_edge"][s], "road"),
                            int(v["vobj"][s]) if ok else "",
                            int(v["vroad"][s]),
                            decode(v["vid"][s], "obs"),
                            decode(v["veid"][s], "road"),
                            v["vgap"][s] if np.isfinite(v["vgap"][s]) else "",
                            int(g["tip"][s]),
                            int(g["center_cross"][s]),
                            int(g["suspect_outside"][s]),
                            g["anchor"][s],
                        ]
                    )


def main():
    verify_lock()
    v = load(CACHE / "vectors.npz")
    g = load(CACHE / "layers.npz")
    d = list(rows(OUT / "replay/decisions.csv"))
    c = list(rows(OUT / "replay/candidates.csv"))
    hist = list(rows(OUT / "vector_check.csv"))
    diag = list(rows(OUT / "diagnostics.csv"))
    angular = {r: list(rows(CACHE / (r + "_clock.csv"))) for r in RUNS}
    env = list(rows(CACHE / "environment.csv"))
    resample = {(z["run"], int(z["step"])): z for z in rows(OUT / "tests/masked.csv")}
    n = len(d)
    ii = np.arange(n)
    run = np.array([q["run"] for q in d])
    tag = np.array([q["hist_group"] for q in hist])
    flag = lambda k: np.array([q[k] == "1" for q in hist])
    primary = flag("primary")
    full = flag("complete")
    once = ~flag("repeat")
    scored = np.array([z["scored"] == "1" for z in d])
    ok_prog = np.array([z["prog_ok"] == "1" for z in d])
    a = np.array([int(z["edge_idx"]) for z in d])
    b = np.array([int(z["winner"] or -1) for z in d])
    check(np.array_equal(scored, full), "unevaluable full horizons require separate analysis")

    def vals(field):
        return np.array([number(z[field]) for z in c]).reshape(n, 6)

    F = vals("F")
    comfort = vals("comfort")
    V = vals("V")
    step0 = first(v["vobj"])
    step1 = first(v["vroad"])
    joint = earliest(step0, step1)
    raw0 = first(g["obs"] == 0)
    raw1 = first(g["road"] == 0)
    safe0 = first(g["obs"] <= 0.5)
    safe1 = first(g["road"] <= 0.5)
    box0 = first(g["box_o"] == 0)
    box1 = first(g["box_r"] == 0)
    win = np.flatnonzero(scored)
    valid = b >= 0
    check(
        np.array_equal(safe0[valid], vals("first_c")[valid])
        and np.array_equal(safe1[valid], vals("first_r")[valid]),
        "first grid clock",
    )
    fields = dict(
        obs=step0,
        road=step1,
        union=joint,
        raw_o=raw0,
        raw_r=raw1,
        buffer_o=safe0,
        buffer_r=safe1,
        box_o=box0,
        box_r=box1,
    )
    measures = dict(
        F=F,
        V=V,
        comfort=comfort,
        progress=vals("progress"),
        advance=vals("advance"),
        min_obs=vals("min_obs"),
        min_road=vals("min_road"),
        safety=vals("safety"),
        S=vals("S"),
        native_xy=np.nanmin(v["vgap"], axis=-1),
    )
    coverage = []
    clocks = []
    cand = []
    pair = []
    clusters = {}
    actor_cache = {}
    for i, row in enumerate(d):
        r = run[i]
        step = int(row["step"])
        base = keys(r, step, row["t0_us"])
        tr = angular[r][step]
        check(all(row[k] == tr[k] == hist[i][k] == env[i][k] for k in KEY), "source keys")
        clocks.append(tr)
        x, y = a[i], b[i]
        coverage.append(
            base
            | {
                k: hist[i][k]
                for k in [
                    "observed_ticks",
                    "complete",
                    "pre_contact",
                    "pre_event",
                    "primary",
                    "repeat",
                    "hist_group",
                    "old_progress_ok",
                ]
            }
            | {
                k: row[k]
                for k in [
                    "edge_idx",
                    "winner",
                    "scored",
                    "missing",
                    "prog_ok",
                    "p_ref",
                    "n_F",
                    "steer_known",
                    "accel_known",
                ]
            }
            | {
                k: tr[k]
                for k in ["finite_waypoints", "projection_issues", "individual_issues", "handover"]
            }
            | env[i]
            | dict(
                mode="signed_vx+controller_end_state",
                road_source="road_edge_proxy",
                surface="EMPTY_LAYER",
                outside_sign="unknown",
                obs_valid_bits="".join(str(int(m == 0)) for m in g["om"][i, 0]),
                map_valid_poses=count(g["rm"][i] == 0),
                observed_poses=count(g["om"][i] == 0),
                ob_cap=count(g["obs_cap"][i]),
                road_cap=count(g["road_cap"][i]),
                endpoint_near=count(g["tip"][i]),
                height_support_max_m=g["anchor"][i].max(),
                possible_outside=count(g["suspect_outside"][i]),
                center_cross=count(g["center_cross"][i]),
            )
        )
        for k in range(6):
            cand.append(
                base
                | dict(
                    idx=k,
                    native_o=hist[i]["hist_v"][k],
                    native_r=hist[i]["hist_road"][k],
                    obs_valid=count(g["om"][i, k] == 0),
                    road_valid=count(g["rm"][i, k] == 0),
                    orig=int(x == k),
                    chosen=int(y == k) if y >= 0 else None,
                    first_object=decode(source(v["vobj"][i, k], v["vid"][i, k]), "obs"),
                    first_edge=decode(source(v["vroad"][i, k], v["veid"][i, k]), "road"),
                    obs_min_seen=np.nanmin(g["obs"][i, k]),
                    road_min=np.nanmin(g["road"][i, k]),
                    native_xy_min_seen=measures["native_xy"][i, k],
                    projection=tr["individual_issues"].split("|")[k],
                    observed_contact_ticks=count(v["vobj"][i, k]),
                    observed_road_ticks=count(v["vroad"][i, k]),
                )
                | {nm + "_tick_seen": int(ar[i, k]) or None for nm, ar in fields.items()}
            )
        if y < 0:
            continue
        clean = joint[i] == 0
        s = measures["S"][i]
        q = np.array([float(z["Q"]) for z in c[6 * i : 6 * i + 6]])
        ss = s == s.max()
        qq = ss & (q == q[ss].max())
        why = "S" if count(ss) == 1 else "Q" if count(qq) == 1 else "Edge" if qq[x] else "index"
        risks = np.where(safe0[i] > 0, np.where(safe1[i] > 0, 3, 2), np.where(safe1[i] > 0, 1, 0))
        mode = ["clean", "road", "collision", "both"][risks[y]]
        effect = (
            "risk_tier"
            if risks[y] != risks[x]
            else "feasibility"
            if (not risks[y] and F[i, y] != F[i, x])
            else "first_tick"
            if risks[y] and s[y] != s[x]
            else "quality"
            if q[y] != q[x]
            else "same_or_tie"
        )
        src = lambda k: (
            decode(source(v["vobj"][i, k], v["vid"][i, k]), "obs")
            if step0[i, k]
            else decode(source(v["vroad"][i, k], v["veid"][i, k]), "road")
        )
        target = src(x) if not clean[x] else src(y)
        if target != "-":
            last, group = clusters.get((r, target), (-2, None))
            if step != last + 1:
                group = f"{r}_{target}_{step}"
            clusters[r, target] = step, group
        else:
            group = "-"
        flags = resample[r, step]
        p = base | dict(
            primary=int(primary[i]),
            group=tag[i],
            edge=x,
            winner=y,
            changed=int(x != y),
            joint_clear=ids(clean),
            success=int(clean[y]) if tag[i] == "opportunity" else None,
            introduced=int(clean[x] and not clean[y]),
            introduced_obs=int(not step0[i, x] and step0[i, y] > 0),
            introduced_road=int(not step1[i, x] and step1[i, y] > 0),
            edge_target=src(x),
            winner_target=src(y),
            cluster=group,
            original_v=hist[i]["hist_v"],
            original_road=hist[i]["hist_road"],
            grid_safe_o=ids(safe0[i] == 0),
            grid_safe_r=ids(safe1[i] == 0),
            grid_joint_clear=ids(risks == 0),
            best_S_ties=ids(ss),
            best_Q_within_S=ids(qq),
            priority=why,
            edge_to_win=effect,
            winning_tier=mode,
            progress_ok=int(ok_prog[i]),
            old_progress=hist[i]["old_progress_ok"],
            no_progress_winner=flags["no_progress"],
            no_actuator_winner=flags["no_initial"],
            p_ref=row["p_ref"],
            Q_edge=q[x],
            Q_win=q[y],
            Q_lead_over_next=float(q[y] - np.max(q[ss & (ii[:6] != y)])) if count(ss) > 1 else None,
        )
        for key, ar in fields.items():
            l, m = int(ar[i, x]), int(ar[i, y])
            p.update(
                {
                    key + "_edge_s": l / 10 if l else None,
                    key + "_win_s": m / 10 if m else None,
                    key + "_delta_s": (m - l) / 10 if l * m else None,
                }
            )
        for key, ar in measures.items():
            p[key + "_edge"] = ar[i, x]
            p[key + "_win"] = ar[i, y]
        if tag[i] == "all_conflict":
            ids_touch = [source(v["vobj"][i, k], v["vid"][i, k]) for k in range(6)]
            if r not in actor_cache:
                actor_cache[r] = load(CACHE / (r + ".npz"))
            data = actor_cache[r]
            timing = all(u >= 0 and not data["static"][u] for u in ids_touch) and not step1[i].any()
            p.update(
                first_subjects=words(decode(v0, "obs") for v0 in ids_touch),
                static_first=count(np.array([u >= 0 and data["static"][u] for u in ids_touch])),
                time_review="dynamic_timing" if timing else "path_or_mixed",
                first_tick_spread=int(np.ptp(step0[i])),
                edge_actual_ticks=count(v["vobj"][i, x]),
                win_actual_ticks=count(v["vobj"][i, y]),
            )
        pair.append(p)
    write(OUT / "states_routes.csv", clocks)
    write(OUT / "coverage.csv", coverage)
    write(OUT / "candidate_events.csv", cand)
    write(OUT / "paired.csv", pair)
    opportunities = [z for z in pair if z["primary"] and z["group"] == "opportunity"]
    task = list(rows(HAND / "audit_only/opportunities_19.csv"))
    check(
        [(z["run"], z["step"], z["joint_clear"]) for z in opportunities]
        == [(z["run"], int(z["step"]), z["hist_joint_clear"]) for z in task],
        "opportunity keys",
    )
    write(OUT / "opportunities.csv", opportunities)
    write(OUT / "all_conflict.csv", [z for z in pair if z["primary"] and z["group"] == "all_conflict"])
    extra = [z for z in pair if z["introduced"] or z["introduced_obs"] or z["introduced_road"]]
    write(OUT / "introduced.csv", extra, list(dict.fromkeys(k for p in pair for k in p)))
    subsets = dict(
        primary=primary,
        first5_precontact=once & full & flag("pre_contact"),
        first5_complete=once & full,
        repeat_complete=~once & full,
        all_complete=full,
        all=ii >= 0,
        tail=~full,
        first5_tail=once & ~full,
        repeat_tail=~once & ~full,
        S5_from_off=(run == "S5") & full & ~primary,
        low=np.array([float(z["v0"]) < 1 for z in d]),
        other=np.array([float(z["v0"]) >= 1 for z in d]),
        handover=np.array([int(z["step"]) == 0 for z in d]),
    )
    for r in RUNS:
        subset = run == r
        subsets.update({r + "_all": subset, r + "_complete": subset & full, r + "_tail": subset & ~full})
        if r != "R1":
            subsets[r + "_primary"] = subset & primary
    for name, cut in [("primary", primary), ("first5", once & full), ("R1", full & ~once)]:
        for t in ("keep", "opportunity", "all_conflict"):
            subsets[name + "_" + t] = cut & (tag == t)
    dyn_rows = []
    progress_rows = []
    summary = []
    subset_ids = {}
    for name, mask in subsets.items():
        iv = ii[mask]
        j = ii[mask & scored]
        subset_ids[name] = j
        L = len(iv)
        nt = len(j)
        old = a[j]
        new = b[j]
        tick_a = joint[j, old]
        tick_b = joint[j, new]
        z = dict(
            scope=name,
            eligible=L,
            complete=count(full[iv]),
            scored=nt,
            missing=L - nt,
            progress_available=count(ok_prog[iv]),
            progress_pairs=count(ok_prog[j]),
            observed_edge_obstacle=count(step0[iv, a[iv]] > 0),
            observed_edge_road=count(step1[iv, a[iv]] > 0),
            observed_plans_with_contact=count(step0[iv] > 0),
            observed_plans_with_road=count(step1[iv] > 0),
            edge_F_available=count(F[iv, a[iv]]),
            switched=count(old != new),
            switch_rate=rate(count(old != new), nt),
            keep_unchanged=count((old == new) & (tick_a == 0)),
            keep_changed_clear=count((old != new) & (tick_a == 0) & (tick_b == 0)),
            recovered=count((tick_a > 0) & (tick_b == 0)),
            introduced=count((tick_a == 0) & (tick_b > 0)),
            T_CC=count((tick_a == 0) & (tick_b == 0)),
            T_CH=count((tick_a == 0) & (tick_b > 0)),
            T_HC=count((tick_a > 0) & (tick_b == 0)),
            T_HH=count((tick_a > 0) & (tick_b > 0)),
        )
        for key, arr in fields.items():
            z.update(paired_times(arr[j, old], arr[j, new], key))
        for key, arr in measures.items():
            one = arr[j, old]
            two = arr[j, new]
            use = np.isfinite(one) & np.isfinite(two)
            if key in ("advance", "progress"):
                use &= ok_prog[j]
            z.update(
                {
                    key + "_pairs": count(use),
                    key + "_edge": mean(one[use]),
                    key + "_win": mean(two[use]),
                    key + "_delta": mean(two[use] - one[use]),
                }
            )
        summary.append(z)
        all_d = [diag[6 * k + m] for k in iv for m in range(6)]
        hits = Counter(t for q in all_d for t in q["violations"].split("|") if t != "-")
        freq = Counter(q["dominant"] for q in all_d)
        out = dict(
            scope=name,
            n_decisions=L,
            n_plans=L * 6,
            edge_pass=count(F[iv, a[iv]]),
            edge_rate=mean(F[iv, a[iv]]),
            paired_n=nt,
            edge_pass_paired=count(F[j, old]),
            win_pass=count(F[j, new]),
            win_rate=mean(F[j, new]),
            **{"n_F_" + str(k): count(F[iv].sum(1) == k) for k in range(7)},
        )
        for col in [
            "F",
            "no_initial_F",
            "proxy_F",
            "without_ellipse",
            "without_actuator",
            "first_fail",
            "later_fail",
            "only_first",
        ]:
            num = sum(int(q[col]) for q in all_d)
            out[col + "_n"] = num
            out[col + "_rate"] = rate(num, len(all_d))
        for key in [k[:-5] for k in diag[0] if k.endswith("_peak")]:
            out.update(
                {
                    key + "_over": hits[key],
                    key + "_over_rate": rate(hits[key], len(all_d)),
                    key + "_dominant": freq[key],
                    key + "_max": max(float(q[key + "_peak"]) for q in all_d),
                }
            )
        for col in ["v_error", "ax1", "ax_rest_max", "lateral_residual_m", "delta_ax_max"]:
            val = np.abs([float(q[col]) for q in all_d])
            for q in [50, 95, 100]:
                out[col + "_abs_p" + str(q)] = float(np.percentile(val, q))
        dyn_rows.append(out)
        ref = np.array([float(d[k]["p_ref"]) for k in iv if ok_prog[k]])
        prog = measures["progress"][iv]
        known = count(ok_prog[iv])
        progress_rows.append(
            dict(
                scope=name,
                n=L,
                available=known,
                available_rate=rate(known, L),
                missing=L - known,
                missing_causes=json.dumps(
                    Counter(clocks[k]["projection_issues"] for k in iv if not ok_prog[k])
                ),
                old_known=sum(hist[k]["old_progress_ok"] == "1" for k in iv),
                pref_min=min(ref, default=None),
                pref_median=np.median(ref) if len(ref) else None,
                pref_max=max(ref, default=None),
                saturated=count(prog == 1),
                den=6 * known,
                saturated_fraction=rate(count(prog == 1), 6 * known),
                no_progress_switch=sum(
                    int(resample[run[k], int(d[k]["step"])]["no_progress"]) != b[k] for k in j
                ),
                no_initial_switch=sum(
                    int(resample[run[k], int(d[k]["step"])]["no_initial"]) != b[k] for k in j
                ),
            )
        )
    write(OUT / "summary.csv", summary)
    write(OUT / "dynamics_summary.csv", dyn_rows)
    write(OUT / "progress_summary.csv", progress_rows)
    layers_table(
        v,
        g,
        {
            k: subset_ids[k]
            for k in [
                "primary",
                "first5_complete",
                "repeat_complete",
                "all_complete",
                "primary_opportunity",
                "primary_all_conflict",
            ]
            + [r + "_complete" for r in RUNS]
        },
    )
    stream(v, g, d)
    print("coverage", n, len(pair), "opportunities", len(opportunities), "introduced", len(extra))


if __name__ == "__main__":
    main()
