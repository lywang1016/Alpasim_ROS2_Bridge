"""Plot paired development runs on their fixed clocks, with plan and actual time separated."""

import os
from pathlib import Path
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from step_C.online_c02.local import O, rows

BASE = Path(os.environ["BP"]) / "return"
TAB = O / "tables"
FIG = O / "figures"
BLUE = "#0a6570"
GREY = "#78748e"
RED = "#ce4e33"
YELLOW = "#c28318"


def values(records, k):
    return np.asarray([np.nan if r[k] == "NA" else float(r[k]) for r in records])


def finish(fig, path, note):
    fig.text(0.075, 0.025, note, size=9, color="#4e6066")
    fig.savefig(FIG / path, dpi=165, facecolor="white")
    plt.close(fig)


def plot():
    FIG.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.labelcolor": "#324454",
            "text.color": "#192f3f",
            "xtick.color": "#53697d",
            "ytick.color": "#53697d",
            "axes.edgecolor": "#adb9c4",
            "font.size": 10,
        }
    )
    sessions = [
        v
        for v in rows(TAB / "sessions.csv")
        if v["status"] in ("PASS", "NO_VALID_OUTPUT")
    ]
    active = {v["label"] for v in sessions}
    for entry in sessions:
        if entry["status"] != "NO_VALID_OUTPUT":
            continue
        tag = entry["label"]
        fit = [x for x in rows(TAB / "fit_segments.csv") if x["label"] == tag]
        six = [
            x
            for x in rows(TAB / "scores.csv")
            if x["label"] == tag and x["step"] == fit[0]["step"]
        ]
        fig, (a, b) = plt.subplots(
            1, 2, figsize=(11.6, 4.8), gridspec_kw={"width_ratios": [0.94, 1.35]}
        )
        fig.subplots_adjust(left=0.08, bottom=0.2, top=0.72, right=0.96, wspace=0.32)
        fig.text(
            0.08,
            0.9,
            tag + "    No valid output at decision " + fit[0]["step"],
            size=18,
            weight="bold",
        )
        fig.text(
            0.08,
            0.82,
            "Only the highest S candidate entered refinement. No reference was issued at this step.",
            color=GREY,
        )
        for x in six:
            j = int(x["k"])
            c = RED if x["win"] == "1" else (BLUE if x["F"] == "True" else GREY)
            a.scatter(j, float(x["S"]), s=68, color=c, zorder=3)
            a.text(
                j,
                float(x["S"]) + 0.034,
                "P" if x["win"] == "1" else "F = " + str(int(x["F"] == "True")),
                ha="center",
                color=c,
                size=9,
            )
        a.set(
            xlim=(-0.55, 5.55),
            ylim=(min(values(six, "S")) - 0.05, max(values(six, "S")) + 0.13),
            xlabel="SDK index",
            ylabel="S v1 score",
            xticks=range(6),
        )
        section = fit[
            max(0, int(next(r["tick"] for r in fit if r["rejected"] == "1")) - 9) :
        ]
        b.plot(
            values(section, "time_s"),
            1000 * values(section, "forward_m"),
            color=BLUE,
            linewidth=1.7,
        )
        b.scatter(
            values(section, "time_s"),
            1000 * values(section, "forward_m"),
            color=[RED if x["rejected"] == "1" else BLUE for x in section],
            s=30,
            zorder=3,
        )
        b.axhline(-2, color=RED, linestyle="--", linewidth=1)
        b.set(xlabel="Time along parent trajectory / s", ylabel="Forward step / mm")
        for ax in (a, b):
            ax.grid(axis="y", alpha=0.21)
        finish(
            fig,
            tag + "_rejection.png",
            "The dashed line marks the fit tolerance of -2 mm per 0.1 s. Red points on the right fall below it. All values describe plans.",
        )

    def indexed(records):
        result = {}
        for r in records:
            result.setdefault(r["label"], []).append(r)
        return result

    choices = indexed(rows(BASE / "choices.csv") + rows(TAB / "choices.csv"))
    motion = indexed(rows(BASE / "motion.csv") + rows(TAB / "motion.csv"))
    road = indexed(rows(TAB / "road.csv"))
    cost = indexed(rows(TAB / "costs.csv"))
    opt = indexed(rows(TAB / "optimizer.csv"))
    for run, title, metric, unit in [
        ("S2", "Following and deceleration", "ahead_gap_m", "Nearest ahead / m"),
        ("S4", "Rear approach and contact", "behind_gap_m", "Nearest behind / m"),
        ("S5", "Road boundary and recovery", "gap_m", "Signed edge gap / m"),
    ]:
        if not all(g + "-" + run in active for g in "ED"):
            continue
        fig, axs = plt.subplots(
            3,
            2,
            figsize=(12, 8.5),
            sharex=True,
            gridspec_kw=dict(height_ratios=[1, 1.18, 0.78]),
        )
        fig.subplots_adjust(
            top=0.862, bottom=0.12, left=0.09, right=0.965, hspace=0.23, wspace=0.18
        )
        fig.text(0.09, 0.938, run + "    " + title, size=19, weight="bold")
        for col, (new, base) in enumerate([("E", "C"), ("D", "B")]):
            label = new + "-" + run
            axes = axs[:, col]
            axes[0].set_title(
                f"{new} vs {base}   /   "
                + ("Recorded traffic" if col == 0 else "Constant velocity"),
                loc="left",
                pad=8,
                weight="bold",
            )
            for group, color in [(base, GREY), (new, BLUE)]:
                tag = group + "-" + run
                data = choices[tag]
                t = values(data, "step") * 0.1
                axes[0].plot(t, values(data, "v0"), color=color, label=group, lw=2.1)
                y = values(road[tag] if run == "S5" else motion[tag], metric)
                axes[1].plot(t, y, color=color, lw=2.1)
                flag = "offroad" if run == "S5" else "collision_any"
                where = values(road[tag], flag).astype(bool)
                if where.any():
                    axes[1].scatter(
                        t[where],
                        y[where],
                        facecolor=color,
                        edgecolor=RED,
                        zorder=5,
                        s=30,
                    )
                    axes[0].scatter(
                        t[where], values(data, "v0")[where], color=RED, s=9, zorder=4
                    )
            axes[0].legend(ncol=2, frameon=False, loc="best")
            if run == "S5":
                axes[1].axhline(0.5, ls="--", color=YELLOW, lw=1)
                axes[1].axhline(0, color=RED, lw=1)
            rc = opt[label]
            x = 0.1 * values(rc, "step")
            axes[2].bar(
                x, values(rc, "advance_delta_m"), width=0.075, color=BLUE, alpha=0.91
            )
            mask = np.array([v["branch"] == "T" for v in rc])
            if mask.any():
                axes[2].scatter(
                    x[mask],
                    np.full(mask.sum(), 0.95),
                    transform=axes[2].get_xaxis_transform(),
                    marker="|",
                    color=YELLOW,
                )
            axes[2].axhline(0, color="#9caeb7", lw=0.6)
            for ax in axes:
                end = 0.1 * float(choices[base + "-" + run][-1]["step"])
                if t[-1] < end:
                    ax.axvspan(t[-1], end, color=RED, alpha=0.08)
                    ax.axvline(t[-1], ls="--", color=RED, lw=1)
                ax.set_xlim(-0.08, end + 0.04)
                ax.grid(axis="y", alpha=0.22)
            if t[-1] < end:
                axes[0].text(
                    0.94,
                    0.94,
                    "No valid output",
                    color=RED,
                    ha="right",
                    va="top",
                    transform=axes[0].transAxes,
                    fontsize=9,
                )
            axes[2].set_xlabel("Time since handover / s")
        for ax, name in zip(
            axs[:, 0],
            ["Ego speed / m s$^{-1}$", unit, "OUT minus P\nplan length / m"],
            strict=True,
        ):
            ax.set_ylabel(name)
        note = (
            "Red markers show native offroad samples. Signed full-body clearance is capped at 2 m. Gold ticks mark STOMP calls."
            if run == "S5"
            else "Red markers show native collision samples. The nearest target can change. Each lower bar compares two plans at one decision."
        )
        finish(fig, run + ".png", note)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
    fig.subplots_adjust(top=0.8, bottom=0.16, left=0.09, wspace=0.32, right=0.975)
    fig.text(0.09, 0.908, "Closed-loop execution cost", size=18, weight="bold")
    for ax, k, title in zip(
        axes,
        ["optimizer_ms", "request_to_cmd_ms"],
        ["Single-path refinement", "Driver request to control reply"],
        strict=True,
    ):
        for j, v in enumerate(sessions):
            c = values(cost[v["label"]][: int(v["intervals"])], k)
            p, m, h = np.percentile(c, [5, 50, 95])
            color = BLUE if v["group"] == "E" else GREY
            ax.hlines(j, p, h, color=color, lw=3)
            ax.scatter(m, j, color=color, s=44, zorder=4)
        ax.set_yticks(
            range(len(sessions)),
            [r["label"] + (" *" if r["status"] != "PASS" else "") for r in sessions],
        )
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.22)
        ax.set_title(title, loc="left", weight="bold")
        ax.set_xlabel("Wall time / ms")
        if k == "optimizer_ms":
            ax.axvline(100, color=RED, ls="--", lw=1)
    finish(
        fig,
        "timing.png",
        "Points show medians. Lines cover the 5th to 95th percentiles. Issued intervals only. * Partial run.",
    )


if __name__ == "__main__":
    plot()
