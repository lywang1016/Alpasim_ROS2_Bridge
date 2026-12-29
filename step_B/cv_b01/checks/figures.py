"""Plot compact CSV data only. No ASL, scene or model access."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from ..a01r_io import read

INK = "#142d46"
TEAL = "#00776f"
BLUE = "#265aad"
RUST = "#c14d22"
SLATE = "#486275"

plt.rcParams.update(
    {
        "font.family": "Noto Sans CJK JP",
        "font.size": 11,
        "axes.unicode_minus": False,
        "axes.edgecolor": "#afbfcc",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "text.color": INK,
        "axes.labelcolor": SLATE,
        "xtick.color": SLATE,
        "ytick.color": SLATE,
        "legend.frameon": False,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
    }
)


def values(rows, key):
    return np.array([float(r[key]) for r in rows])


def page(title, subtitle, foot):
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.8))
    fig.subplots_adjust(left=0.072, right=0.97, bottom=0.125, top=0.807, hspace=0.68, wspace=0.22)
    fig.text(0.068, 0.922, title, size=22, weight="bold")
    fig.text(0.069, 0.864, subtitle, color=SLATE, size=12)
    fig.text(0.068, 0.032, foot, color=SLATE, size=10)
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dbe4eb", lw=0.9)
        ax.tick_params(axis="both", length=0, pad=6)
        ax.set_xticks([0.1, 1, 2, 3, 4, 5, 6.4], ["0.1", "1", "2", "3", "4", "5", "6.4"])
        ax.set_xlim(0, 6.48)
        ax.set_xlabel("预测时距（秒）")
    return fig, axes.flat


def overview(folder):
    rows = [v for v in read(folder / "diagnostics/by_horizon.csv") if v["run"] == "FIRST5"]
    ticks = [
        v
        for v in read(folder / "diagnostics/by_tick.csv")
        if v["run"] == "FIRST5" and v["layer"] == "obstacle_0.5"
    ]
    selected = [
        v
        for v in read(folder / "diagnostics/selection.csv")
        if v["run"] not in ("R1", "FIRST5") and v["subset"] == "all"
    ]
    fig, (a, b, c, d) = page(
        "预测时距与轨迹选择  /  A01R 首五场",
        "565 个共同节点含 5 个诊断终点  ·  3,390 条固定候选  ·  原始占据按像素累计，障碍安全层按同层车身净距 ≤ 0.5 m 判定",
        "B01    时距从未来第 1 帧开始。各窗重叠，样本相关。左下图按单个时距计数，全窗内任一帧触碰的误报和漏报另见 window.csv。",
    )
    t = values(rows, "seconds")
    a.set_title("01    同 ID 中心平面误差（米）", loc="left", pad=13)
    b.set_title("02    原始占据并集", loc="left", pad=13)
    for color, stat, label in (
        (RUST, "p90_m", "P90"),
        (TEAL, "mean_m", "均值"),
        (INK, "median_m", "中位数"),
    ):
        a.plot(t, values(rows, stat), "-o", lw=2.2, ms=5, color=color, label=label)
    a.set_ylim(bottom=0)
    a.legend(loc="upper left", ncol=3, fontsize=10, columnspacing=1)
    for color, stat, label, style in (
        (TEAL, "raw_iou", "IoU", "-"),
        (INK, "raw_precision", "精确率", "--"),
        (RUST, "raw_recall", "召回率", ":"),
    ):
        b.plot(t, values(rows, stat), style, marker="o", lw=2.2, ms=4, color=color, label=label)
    b.yaxis.set_major_formatter(PercentFormatter(1))
    b.set_ylim(0.15, 1.05)
    b.legend(loc="upper right", ncol=3, fontsize=10, columnspacing=1)
    c.set_title("03    各时距的障碍安全层错判（条）", loc="left", pad=13)
    for color, stat, label in ((RUST, "fn", "漏报"), (BLUE, "fp", "误报")):
        c.plot(values(ticks, "seconds"), values(ticks, stat), color=color, lw=2.25, label=label)
    c.set_ylim(0, 400)
    c.legend(loc="upper left", ncol=2, fontsize=10)
    d.set_title("04    B 与 C 选择不同的节点占比", loc="left", pad=13)
    counts = values(selected, "b_diff_c")
    n = values(selected, "n")
    x = np.arange(len(n))
    d.set_xlim(-0.6, len(x) - 0.4)
    d.set_xticks(x, [r["run"] for r in selected])
    d.set_ylim(0, 0.75)
    d.set_xlabel("开发场景")
    d.yaxis.set_major_formatter(PercentFormatter(1))
    bars = d.bar(x, counts / n, color=TEAL, width=0.56)
    d.bar_label(
        bars, labels=[f"{int(a)} / {int(b)}" for a, b in zip(counts, n, strict=True)], padding=4
    )
    fig.savefig(folder / "examples/overview.png", dpi=150)
    plt.close(fig)


def cases(folder):
    rows = read(folder / "examples/paths.csv")
    fig, (a, b, c, d) = page(
        "后车追近与目标初现  /  S4 与 S1c",
        "上排  S4 第 4 步，后车 11 有 21 帧历史，B 选 0、C 选 4。下排  S1c 第 54 步，目标 103 仅一帧，Edge、B、C 均选 3。",
        "B01    X 为当前后轴坐标系的前向分量。净距取所有有效同层目标的最小值并在 10 m 截断。零净距表示栅格重叠，无法据此认定实际事故。",
    )
    for ax, dist, run in ((a, b, "S4"), (c, d, "S1c")):
        case = [v for v in rows if v["run"] == run]
        t = values(case, "tick")
        ax.set_title(f"{run}    目标 {case[0]['key']} 与候选车身中心 X（米）", loc="left", pad=13)
        for col, label, style, color in (
            ("predicted_x", "恒速外推", "--", TEAL),
            ("recorded_x", "记录目标", "-", RUST),
            ("b_center_x", "B 候选", ":", INK),
        ):
            ax.plot(t / 10, values(case, col), style, color=color, lw=2.5, label=label)
        ax.margins(y=0.22)
        ax.legend(
            loc="upper left" if run == "S4" else "lower left", ncol=3, fontsize=10, columnspacing=1
        )
        dist.set_title(f"{run}    B 获选计划的障碍净距（米）", loc="left", pad=13)
        dist.axhspan(-0.05, 0.5, color="#ffe8d5")
        dist.axhline(0.5, ls=":", color=RUST, lw=1.3)
        dist.plot(t / 10, values(case, "b_forecast_m"), "--", color=TEAL, lw=2.5, label="外推环境")
        dist.plot(t / 10, values(case, "b_recorded_m"), color=RUST, lw=2.1, label="记录环境")
        dist.legend(loc="upper right" if run == "S4" else "upper left", ncol=2, fontsize=10)
        dist.set_ylim(-0.2, 12 if run == "S4" else 5.5)
    b.scatter([6.2], [0.5], s=40, color=RUST, zorder=4)
    b.annotate(
        "6.2 秒首次触及安全层",
        xy=(6.2, 0.5),
        xytext=(3.3, 1.9),
        arrowprops={"arrowstyle": "->", "color": RUST},
        color=RUST,
        fontsize=10,
    )
    d.text(0.28, 0.13, "0.5 m 安全层", fontsize=9, color=RUST)
    fig.savefig(folder / "examples/cases.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    overview(args.folder)
    cases(args.folder)
