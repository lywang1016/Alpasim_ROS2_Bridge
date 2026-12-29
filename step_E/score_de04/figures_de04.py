"""Compact visual checks rendered from the portable session tables."""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from verify import rows

COLORS = dict(B="#3485b7", D="#123d62", C="#e9a343", E="#b24931")
DASH = dict(B="--", D="-", C="--", E="-")
INK = "#152c43"
STYLE = dict(fontsize=11, loc="left", weight="bold", color=INK, pad=7)


def col(rs, k):
    return np.array([float(r[k]) for r in rs])


def figures(root, results, stats):
    out = root / "figures"
    out.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.edgecolor": "#b5c6cf",
            "axes.labelcolor": INK,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": "#e2e9ef",
            "grid.linewidth": 0.7,
            "font.size": 9,
            "text.color": INK,
            "xtick.color": "#4d6374",
            "ytick.color": "#4d6374",
            "legend.frameon": False,
        }
    )
    runs = {s["label"]: s for s in results[0] if s["status"] == "PASS"}

    def save(fig, title, note, name):
        fig.subplots_adjust(
            left=0.081, right=0.974, top=0.813, bottom=0.123, hspace=0.53, wspace=0.26
        )
        fig.text(0.08, 0.945, title, fontsize=16, weight="bold", va="top")
        fig.text(0.08, 0.89, note, fontsize=9.3, color="#516b80", va="top")
        fig.savefig(out / (name + ".png"), dpi=170)
        plt.close(fig)

    def legend(fig):
        fig.legend(
            [Line2D([], [], color=COLORS[g], lw=2.4, ls=DASH[g]) for g in "BDCE"],
            ["B   CV", "D   CV + opt.", "C   Recorded", "E   Recorded + opt."],
            ncol=4,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.008),
        )

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.2))
    names = ["S1c", "S2", "S3", "S4", "S5"]
    metrics = [
        ("U_common", "Official U"),
        ("progress_at_end", "Progress at common endpoint (ratio)"),
        ("jerk_rms_mps3", "Executed jerk RMS (m/s³)"),
        ("planning_p95_ms", "Planning latency, P95 (ms)"),
    ]
    for ax, (k, title) in zip(axes.flat, metrics):
        for j, g in enumerate("BDCE"):
            v = [
                float(runs[g + "-" + n][k]) if g + "-" + n in runs else np.nan
                for n in names
            ]
            xx = np.arange(5) + (j - 1.5) * 0.17
            ax.bar(xx, v, width=0.158, color=COLORS[g], alpha=0.96)
            for x, y in zip(xx, v):
                if np.isfinite(y) and y == 0:
                    ax.plot(x, y, "o", ms=4, color=COLORS[g], clip_on=False)
                if not np.isfinite(y):
                    ax.text(x, 0, "×", ha="center", color=COLORS[g])
        ax.set_xticks(range(5), names)
        ax.set_title(title, **STYLE)
        ax.grid(False, axis="x")
    fig.legend(
        [plt.Rectangle((0, 0), 1, 1, color=COLORS[g]) for g in "BDCE"],
        ["B   CV", "D   CV + opt.", "C   Recorded", "E   Recorded + opt."],
        loc="lower center",
        ncol=4,
    )
    save(
        fig,
        "DE04    |    Common-window closed loops",
        "Five development scenes. Dots indicate zero, crosses indicate missing runs. U and endpoint progress use different scaling.",
        "overview",
    )
    for name in ["S5", "S4"]:
        fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.3))
        for ax, (file, k, label) in zip(
            axes.flat,
            [
                ("motion", "body_speed_mps", "Executed body speed (m/s)"),
                ("events", "progress_rel_to_total", "Progress (ratio)"),
                ("road", "gap_m", "Body to road edge, signed (m, capped at 2)"),
                (
                    "motion",
                    "gap_actor_m" if name == "S4" else "raw_edge_m",
                    "Body clearance to actor 11 (m)"
                    if name == "S4"
                    else "Native road-edge distance (m)",
                ),
            ],
        ):
            for g in "BDCE":
                lab = g + "-" + name
                if lab not in runs:
                    continue
                if k == "gap_actor_m":
                    rr = [
                        r
                        for r in rows(root / "tables/S4_actor11.csv")
                        if r["label"] == lab
                    ]
                    y = col(rr, "gap_m")
                else:
                    rr = rows(root / "closed_loop" / lab / (file + ".csv"))
                    y = np.array(
                        [float(v[k]) if v[k] not in ("", "NA") else np.nan for v in rr]
                    )
                ax.plot(
                    0.1 * np.arange(len(rr)),
                    y,
                    c=COLORS[g],
                    ls=DASH[g],
                    lw=1.85,
                    alpha=0.95,
                )
            if k == "gap_m":
                ax.axhline(0.5, c="#708799", ls=":", lw=1)
                ax.axhline(0, c="#708799", lw=0.7)
            ax.set_xlabel("Time from first decision (s)")
            ax.set_title(label, **STYLE)
        legend(fig)
        save(
            fig,
            name + "    |    Realised motion by controller",
            "Dashed lines show pure selection. The dotted 0.5 m line is the planning buffer. The official offroad event uses its own vehicle geometry.",
            name + "_actual",
        )
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.3))
    for j, g in enumerate("DE"):
        group = [
            r for r in results[1] if r["label"] == g + "-S5" and r["issued"] == "1"
        ]
        if not group:
            continue
        for i, (k, title) in enumerate(
            [
                ("end_s", "Plan distance at 6.4 s (m)"),
                ("integral_r_m_sec", "Road intrusion integral (m·s)"),
            ]
        ):
            ax = axes[i, j]
            for n, color in [("p", "#8a9aa7"), ("out", COLORS[g])]:
                ax.plot(
                    0.1 * col(group, "step"),
                    col(group, n + "_" + k),
                    color=color,
                    ls="-" if n == "out" else "--",
                    lw=1.5,
                    label=n.upper(),
                )
            ax.legend(loc="upper right", ncol=2)
            ax.set_xlabel("Decision time (s)")
            ax.set_title(g + "     " + title, **STYLE)
    save(
        fig,
        "S5    |    Plan length and buffer exposure",
        "P and OUT are predictions from the same decision. The next decision replans after 0.1 s. Planned distance is not executed distance.",
        "S5_plans",
    )
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.2))
    for ax, r in zip(axes.flat, rows(root / "research/focus.csv")):
        key = r["label"] + "_" + r["step"]
        a = np.load(root / "research" / (key + ".npz"))
        t = np.arange(1, 65) * 0.1
        for role, c in [("P", "#7890a6"), ("OUT", COLORS[r["label"][0]])]:
            ax.plot(
                t,
                a[role + "_v"],
                label=role,
                lw=2,
                c=c,
                ls="--" if role == "P" else "-",
            )
            hits = a[role + "_obs"] <= 0
            ax.scatter(
                t[hits],
                a[role + "_v"][hits],
                facecolors="none",
                edgecolors="#cb4322",
                s=23,
            )
        ax.legend(ncol=2, loc="best")
        ax.set_xlabel("Future time (s)")
        ax.set_ylabel("Speed (m/s)")
        ax.set_title(
            f"{r['label']}   step {r['step']}    /    index {r['winner']}, F {r['P_F']} → {r['OUT_F']}",
            **STYLE,
        )
    save(
        fig,
        "Four fixed inputs    |    Fresh S v2 search",
        "Circles mark raw grid overlap in the planning world. These historic time indices do not constrain the new closed loops.",
        "fixed_nodes",
    )
