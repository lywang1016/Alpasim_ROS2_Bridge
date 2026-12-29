"""Plots of realized trajectories and repeated risk windows. Reads only return tables."""

import csv
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator

mpl.rcParams.update(
    {
        "font.family": "Noto Sans CJK JP",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.axisbelow": True,
        "axes.unicode_minus": False,
        "xtick.color": "#43566b",
        "ytick.color": "#43566b",
        "figure.facecolor": "white",
        "text.color": "#163047",
        "axes.labelcolor": "#243c50",
        "axes.titlesize": 12,
    }
)
colors = {"A": "#587895", "B": "#007a72", "C": "#b94c16"}
blue = "#0078b5"
red = "#bf4359"
gold = "#b37305"


def table(root, name, label):
    with (root / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return [r for r in csv.DictReader(f) if r["label"] == label]


def serie(rows, key):
    return np.array(
        [float(z[key]) if z[key] not in ("NA", "") else np.nan for z in rows]
    )


def axes(title, legend):
    fig, ax = plt.subplots(
        4,
        1,
        sharex=True,
        figsize=(12.6, 8.2),
        gridspec_kw={"height_ratios": [1.35, 1, 1, 1.15]},
    )
    fig.subplots_adjust(left=0.13, right=0.96, top=0.87, bottom=0.105, hspace=0.30)
    fig.text(0.055, 0.944, title, fontsize=18, fontweight="bold")
    fig.text(0.056, 0.906, legend, fontsize=10, color="#465568")
    for a in ax:
        a.grid(True, alpha=0.15)
        a.xaxis.set_major_locator(MultipleLocator(1))
        a.tick_params(length=0, pad=6)
        a.set_xlim(-0.05, 11.4)
    ax[-1].set_xlabel("自首个决策起的仿真时间（s）")
    return fig, ax


def finish(root, name, fig, ax):
    for a in ax:
        handles, labels = a.get_legend_handles_labels()
        if handles:
            a.legend(
                handles,
                labels,
                loc="upper right",
                ncol=4,
                fontsize=9,
                facecolor="white",
                framealpha=0.88,
                edgecolor="none",
                bbox_to_anchor=(1.015, 1.16),
            )
    fig.savefig(root / "figures" / (name + ".png"), dpi=155)
    plt.close(fig)


def focus(root, run, actor, reason):
    label = "B-" + run
    fig, axs = axes(
        f"{run}     目标 {actor}    /    {reason}",
        "前三行看 B 自身的六条计划与目标。末行使用实际状态。散点缺口表示该计划在 6.4 s 内未命中该目标。",
    )
    a, b, c, d = axs
    z = [r for r in table(root, "targets", label) if r["actor"] == actor]
    t = serie(z, "step") / 10
    q = table(root, "risk_steps", label)
    assert len(z) == len(q)
    for key, color, title in [
        ("cv", colors["B"], "恒速预测"),
        ("ref", blue, "记录交通"),
    ]:
        a.plot(
            t,
            serie(z, key + "_hits"),
            lw=1.6,
            color=color,
            alpha=0.9,
            drawstyle="steps-mid",
            label=title,
        )
        ticks = serie(z, "b_" + key + "_tick")
        ok = ticks > 0
        b.scatter(
            t[ok],
            ticks[ok] / 10,
            s=19,
            color=color,
            label=title,
            marker="o" if key == "cv" else "x",
            alpha=0.85,
        )
    a.set_ylabel("触及安全层\n候选数 / 6")
    a.set_yticks([0, 2, 4, 6])
    a.set_ylim(-0.3, 7.1)
    b.set_ylim(-0.3, 7.5)
    b.set_yticks([0, 2, 4, 6])
    b.set_ylabel("获选计划首触\n时距（s）")
    for i, (rows_, key, name, col) in enumerate(
        (
            (q, "issued", "改选", gold),
            (z, "edge_native_hit", "原选几何", blue),
            (z, "b_native_hit", "获选几何", colors["B"]),
            (z, "contact", "实际接触", red),
        )
    ):
        flags = np.array([r[key] in ("True", "1") for r in rows_])
        c.bar(t[flags], 0.62, width=0.095, bottom=i - 0.31, color=col)
    c.set_yticks([0, 1, 2, 3], ["改选", "原选几何", "获选几何", "实际接触"])
    c.set_ylim(-0.55, 3.55)
    if run == "S4":
        d.plot(t, serie(z, "vx"), lw=2.0, color=colors["B"], label="自车速度（m/s）")
        d.plot(t, serie(z, "a0"), lw=1.8, color=red, label="自车已完成加速度（m/s²）")
        d.axhline(0, color="#486271", alpha=0.38)
    else:
        d.plot(t, serie(z, "x"), lw=1.8, color=colors["B"], label="相对前向 x")
        d.plot(t, serie(z, "y"), lw=1.5, color=gold, label="相对左向 y")
        d.set_ylabel("当前后轴系\n目标中心（m）")
    for a in axs:
        for e in table(root, "contacts", label):
            if e["actor"] == actor:
                a.axvline(int(e["first_step"]) / 10, color=red, linestyle="--", lw=1.2)
    fig.text(
        0.06,
        0.018,
        "几何行按原生车身与记录交通的计划接触标记。安全层阈值为 0.5 m。末节点只诊断。",
        color="#42576e",
        fontsize=9,
    )
    finish(root, label + "_target_" + actor, fig, axs)


def rails(root):
    fig, axs = axes(
        "S5     实际车身与路缘间距",
        "从各自首决策计时。前三行分别为三次独立驾驶的真实足迹，末行为 B 当前状态下的规划诊断。",
    )
    for a, g in zip(axs, "ABC"):
        z = table(root, "S5_edge", g + "-S5")
        t = serie(z, "step") / 10
        a.plot(t, serie(z, "native_edge_m"), color=colors[g], lw=2.0, label="原生车身")
        a.plot(
            t,
            serie(z, "rect_edge_m"),
            color="#7a808a",
            linestyle="--",
            lw=1.2,
            label="完整矩形",
        )
        a.axhline(0.5, color=gold, linestyle=":", lw=1.3, label="0.5 m")
        ix = serie(z, "native_offroad") > 0
        a.scatter(t[ix], np.zeros(ix.sum()), s=28, color=red, label="官方路外")
        a.set_ylabel(g + " 间距（m）")
        a.set_ylim(-0.1, max(0.8, 1.24 * np.nanmax(serie(z, "native_edge_m"))))
    s = table(root, "risk_steps", "B-S5")
    t = serie(s, "step") / 10
    for i, (k, c) in enumerate(
        (("b_road", gold), ("b_road_raw", colors["B"]), ("b_offroad", red))
    ):
        v = serie(s, k) > 0
        axs[-1].bar(t[v], 0.62, width=0.095, bottom=i - 0.31, color=c)
    axs[-1].set_yticks([0, 1, 2], ["路缘安全层", "原始重叠", "原生计划路外"])
    axs[-1].set_ylim(-0.55, 2.55)
    fig.text(
        0.06,
        0.018,
        "距离为零表示足迹与边界接触。折线不提供内外侧标签，官方路外事件由原生评价器独立判定。",
        color="#42576e",
        fontsize=9,
    )
    finish(root, "S5_road", fig, axs)


def run(root):
    (root / "figures").mkdir(exist_ok=True)
    for args in [
        ("S2", "15", "前方目标"),
        ("S4", "11", "后方来车"),
        ("S5", "110", "障碍风险"),
    ]:
        focus(root, *args)
    rails(root)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
