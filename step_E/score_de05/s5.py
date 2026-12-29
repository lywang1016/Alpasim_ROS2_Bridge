"""Actual body series and contemporaneous plan lengths. No replay or cross-branch substitution."""

from itertools import groupby
import numpy as np
from report import AR, O, write, rows, read, check
from independent import close

PLOTS = O / "figures"


def rms(x):
    return np.sqrt(np.mean(np.square(x)))


def streak(flag):
    runs = [
        list(g)
        for value, g in groupby(range(len(flag)), key=lambda i: bool(flag[i]))
        if value
    ]
    return max(runs, key=len, default=[])


def value(array, i):
    return array[i] if 0 <= i < len(array) else None


def data(base, version, label):
    path = base / "closed_loop" / label
    choices = rows(path / "choices.csv")
    controls = rows(path / "controls.csv")[:-1]
    roads = rows(path / "road.csv")
    pilot = rows(path / "pilot.csv")
    dec = rows(path / "decisions.csv")[:-1]
    trace = rows(path / "trace_index.csv")
    (o,) = rows(path / "outcome.csv")
    n = len(controls)
    check(n == len(dec) == len(roads) - 1 == len(choices) - 1 == 112, label)
    with np.load(path / "native.npz") as z:
        endpoint = z["s"][:, -1]
        first_v = z["v"][:, 0]
        first_a = z["a"][:, 0]
    with np.load(path / "proposals.npz") as z:
        ds = np.linalg.norm(
            np.diff(
                z["x"][:, :, :, :2], axis=2, prepend=np.zeros((len(choices), 6, 1, 2))
            ),
            axis=3,
        )
        parent = ds.sum(2)[np.arange(n), [int(r["parent_idx"]) for r in dec]]
    with np.load(path / "traces.npz") as z:
        mg = (z["road"] <= 0.5) & (z["rm"] == 0)
        mb = (z["box_r"] <= 0.5) & (z["rm"] == 0)
        old = version == "DE04"
        check(
            np.array_equal(z["hit_r"][z["rm"] == 0], (mg if old else mb)[z["rm"] == 0]),
            "interpretation",
        )
    xy = np.array([[q["x"], q["y"]] for q in choices], float)
    gap = np.array([r["gap_m"] for r in roads], float)
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    v = np.array([choices[0]["v0"]] + [c["next_vx"] for c in controls], float)
    a = np.array([c["acceleration"] for c in controls], float)
    j = np.diff(a) * 10
    close(
        [distance[-1], rms(a), rms(j), v[-1]],
        [
            float(o[k])
            for k in ("driven_xy_m", "a_rms_mps2", "jerk_rms_mps3", "v_last_mps")
        ],
        "actual",
    )
    points = []
    for i, q in enumerate(choices):
        row = dict(
            version=version,
            label=label,
            group=label[0],
            step=i,
            t_s=i * 0.1,
            t0_us=q["t0_us"],
            terminal=int(i == n),
            distance_m=distance[i],
            speed_mps=v[i],
            accel_mps2=value(a, i - 1),
            jerk_mps3=value(j, i - 2),
            gap_m=gap[i],
            grid_m=roads[i]["grid_m"],
            depth_m=max(0, 0.5 - gap[i]),
            low_1mps=int(v[i] < 1.0),
            edge=q["edge"],
            winner=q["winner"],
            proposal_hash=q["parent_hash"],
        )
        if i < n:
            d = dec[i]
            row.update(
                branch=d["branch"],
                method=d["out_method"],
                out_end_s_m=endpoint[i],
                p_end_s_m=parent[i],
                reason=d.get("decision_reason"),
                trigger=d.get("gate"),
                out_first_v=first_v[i],
                out_first_a=first_a[i],
                all_F0=d["all_infeasible"],
                stomp=d["stomp_calls"],
                st=d["st_calls"],
            )
            sdk = int(d["raw_row"])
            pool = [
                int(t["row"])
                for t in trace[
                    sdk : (int(dec[i + 1]["raw_row"]) if i + 1 < n else len(trace) - 6)
                ]
                if t["key"] not in ("SDK", "P", "G", "Z0") and t["eligible"] == "1"
            ]
            chosen = max(
                pool,
                key=lambda k: (float(trace[k]["S"]), float(trace[k]["Q"])),
                default=None,
            )
            for tag, key in [
                ("p", d.get("p_row", sdk)),
                ("ref", d.get("ref_row")),
                ("speed", chosen),
                ("option", d.get("option_row")),
                ("out", d["out_row"]),
            ]:
                if key in ("NA", None, ""):
                    continue
                k = int(key)
                plan = trace[k]
                check(int(plan["step"]) == i and plan["ranked"] == "1", "plan index")
                row.update(
                    {
                        tag + "_" + f: plan.get(f)
                        for f in (
                            "row",
                            "key",
                            "F",
                            "S",
                            "Q",
                            "first_r",
                            "first_c",
                            "risk_r",
                            "risk_c",
                            "peak_r_m",
                            "integral_r_m_sec",
                            "comfort",
                            "progress",
                            "eligible",
                            "reject",
                        )
                    }
                )
                row.update(
                    {
                        tag + "_grid_ticks": int(mg[k].sum()),
                        tag + "_geom_ticks": int(mb[k].sum()),
                    }
                )
                if plan["key"] != "SDK":
                    if tag in ("out", "p"):
                        close(float(plan["end_s"]), row[tag + "_end_s_m"], "endpoint")
                    row[tag + "_end_s_m"] = float(plan["end_s"])
            row["out_plan_hash"] = pilot[i]["out_hash"]
        points.append(row)
    start = np.where(gap <= 0.5)[0]
    clear = next(
        (i for i in range(len(gap)) if len(start) and i > start[0] and gap[i] > 0.5),
        None,
    )
    low = streak(v[1:] < 1.0)
    trough = int(v.argmin())
    rebound = next((i for i in range(trough + 1, len(v)) if v[i] >= v[0] * 0.8), None)
    summary = dict(
        version=version,
        label=label,
        U=o["U_common"],
        first2_min_accel=a[:20].min(),
        first2_a_rms=rms(a[:20]),
        first2_jerk_rms=rms(j[:19]),
        first2_peak_abs_jerk=abs(j[:19]).max(),
        first2_v_drop=v[0] - v[20],
        first2_m=distance[20],
        last5p2_m=distance[-1] - distance[-53],
        final_v=v[-1],
        min_v=v.min(),
        min_v_t=trough * 0.1,
        rebound80_t=None if rebound is None else rebound * 0.1,
        from_min_gain=v[-1] - v.min(),
        v_lt_0p5_s=0.1 * (v[1:] < 0.5).sum(),
        v_lt_1_s=0.1 * (v[1:] < 1.0).sum(),
        v_lt_2_s=0.1 * (v[1:] < 2.0).sum(),
        longest_lt_1_s=len(low) * 0.1,
        low_start_step=low[0] + 1 if low else None,
        low_end_step=low[-1] + 1 if low else None,
        low_mid_step=low[len(low) // 2] + 1 if low else None,
        body_exit_s=None if clear is None else 0.1 * clear,
        exit_v=value(v, clear) if clear is not None else None,
        post_clear_m=distance[-1] - distance[clear] if clear is not None else None,
        post_clear_vmax=v[clear:].max() if clear is not None else None,
        min_gap=gap.min(),
        exposure=0.1 * np.maximum(0, 0.5 - gap).sum(),
        mean_s64=endpoint.mean(),
        total_m=distance[-1],
        v0=v[0],
        jerk_rms=rms(j),
        collision=o["collision_any"],
        offroad=o["offroad"],
    )
    return points, summary


def plot(series):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    PLOTS.mkdir(exist_ok=True)
    metrics = [
        ("distance_m", "Travel (m)"),
        ("speed_mps", "Speed (m/s)"),
        ("accel_mps2", "Accel. (m/s²)"),
        ("jerk_mps3", "Jerk (m/s³)"),
        ("gap_m", "Body gap (m)"),
        ("out_end_s_m", "Plan s64 (m)"),
    ]
    colors = {"DE04": "#ac5425", "DE05": "#006e79"}
    for groups, suffix in (("BCDE", "all"), ("DE", "refined")):
        fig, axs = plt.subplots(
            len(metrics),
            len(groups),
            figsize=(3.6 * len(groups) + 1, 12.8),
            sharex=True,
            sharey="row",
        )
        for col, g in enumerate(groups):
            for axis, (name, unit) in zip(axs[:, col], metrics):
                if name == "gap_m":
                    axis.axhspan(0, 0.5, color="#fff2da")
                    axis.axhline(0.5, c="#8d6a2f", lw=0.85, ls=":")
                elif name in ("accel_mps2", "jerk_mps3"):
                    axis.axhline(0, color="#98a2a4", lw=0.7)
                for ver, color in colors.items():
                    rows_g = [
                        r
                        for r in series
                        if r["group"] == g
                        and r["version"] == ver
                        and r.get(name) != None
                    ]
                    axis.plot(
                        [r["t_s"] for r in rows_g],
                        [r[name] for r in rows_g],
                        color=color,
                        label=ver,
                        ls="--" if ver == "DE04" else "-",
                        lw=1.45,
                        alpha=0.94,
                    )
                axis.spines[["right", "top"]].set_visible(False)
                axis.grid(axis="y", alpha=0.18)
                axis.yaxis.set_major_locator(MaxNLocator(5))
                axis.set_xticks([0, 2, 4, 6, 8, 10, 11.2])
                axis.tick_params(labelsize=8)
                axis.set_xlim(0, 11.2)
                if not col:
                    axis.set_ylabel(unit)
            axs[0, col].set_title(g, loc="left", fontweight="bold")
            axs[-1, col].set_xlabel("Time (s)")
        fig.legend(
            *axs[0, 0].get_legend_handles_labels(),
            loc="upper right",
            frameon=False,
            ncol=2,
        )
        fig.suptitle(
            "S5    /    Independent runs",
            x=0.035,
            y=0.989,
            ha="left",
            fontsize=14,
            fontweight="bold",
        )
        fig.tight_layout(rect=[0, 0, 1, 0.973])
        fig.savefig(PLOTS / f"S5_{suffix}.png", dpi=170)
        plt.close(fig)


def main():
    series = []
    summary = []
    focus = []
    branches = []
    for group in "BCDE":
        label = group + "-S5"
        both = []
        for version, folder in (("DE04", AR), ("DE05", O)):
            if read(folder / "closed_loop" / label / "gate.json")["status"] != "PASS":
                break
            pt, ss = data(folder, version, label)
            series.extend(pt)
            summary.append(ss)
            both.append(pt)
            earliest = next(
                (r["step"] for r in pt[:-1] if r["out_end_s_m"] < 0.5 * r["p_end_s_m"]),
                None,
            )
            shortest = min(pt[:-1], key=lambda r: r["out_end_s_m"])["step"]
            indices = dict(
                start=0,
                late=100,
                low_mid=ss["low_mid_step"],
                shortest=shortest,
                first_half=earliest,
                min_speed=round(ss["min_v_t"] * 10),
            )
            for i in sorted(set(indices.values()) - {None}):
                focus.append(
                    pt[i]
                    | dict(
                        selection="|".join(tag for tag, k in indices.items() if k == i)
                    )
                )
        if len(both) == 2:
            for field in (
                "winner",
                "proposal_hash",
                "method",
                "branch",
                "out_plan_hash",
                "out_end_s_m",
                "stomp",
                "gap_m",
                "speed_mps",
                "accel_mps2",
                "distance_m",
            ):
                old, new = both
                i = next(
                    (
                        i
                        for i, (a, b) in enumerate(zip(old, new, strict=True))
                        if a.get(field) != b.get(field)
                    ),
                    None,
                )
                branches.append(
                    dict(
                        label=label,
                        field=field,
                        first_step=i,
                        old=None if i is None else old[i][field],
                        new=None if i is None else new[i][field],
                    )
                )
    write("S5_series", series)
    write("S5_summary", summary)
    write("S5_focus", focus)
    write("S5_divergence", branches)
    plot(series)


if __name__ == "__main__":
    main()
