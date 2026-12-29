"""Rebuild the figures from the small returned tables alone."""

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

A = "#375E98"
C = "#BE4B23"
DEEP = "#102D42"
MID = "#426173"
GRID = "#DBE3E5"
SHADE = "#ECEAE3"
plt.rcParams.update(
    {
        "font.family": ["Noto Sans CJK JP", "DejaVu Sans"],
        "font.size": 11,
        "axes.unicode_minus": False,
        "axes.labelcolor": DEEP,
        "text.color": DEEP,
        "xtick.color": MID,
        "ytick.color": MID,
        "axes.edgecolor": GRID,
        "figure.facecolor": "white",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "lines.solid_capstyle": "round",
    }
)


def table(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def values(rs, k):
    return np.array([float(x[k]) if x[k] != "NA" else np.nan for x in rs])


def setup(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.85, color=GRID, lw=0.8)
    ax.tick_params(length=0, pad=6)
    ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_locator(MultipleLocator(2))


def header(fig, title, detail):
    fig.text(0.065, 0.951, title, fontsize=19, fontweight="bold", va="top")
    fig.text(0.065, 0.884, detail, fontsize=11, color=MID, va="top")


def run_case(root, run):
    labels = ["A-" + run, "C-" + run]
    both = table(root / "motion.csv")
    events = table(root / "events.csv")
    episode = {k: [z for z in both if z["label"] == k] for k in labels}
    official = {k: [z for z in events if z["label"] == k] for k in labels}
    t = np.arange(len(episode[labels[0]])) * 0.1
    fig, axes = plt.subplots(2, 1, figsize=(11.2, 6.9), sharex=True)
    fig.subplots_adjust(left=0.115, bottom=0.146, top=0.765, right=0.95, hspace=0.29)
    top, btm = axes
    names = {
        "S4": (
            "S4   后车追近与实际接触",
            "上图记录车身中心速度，下图的每个点代表一个接触采样时刻。灰区是 11 号车较稀的记录段。",
        ),
        "S5": (
            "S5   路缘间距与官方越界",
            "上图记录车身中心速度，下图为原生最近路缘查询。上沿短线是官方越界，空菱形是完整矩形触线。",
        ),
        "S2": (
            "S2   前车减速与实际跟车间距",
            "上图记录车身中心速度，下图为同高度、横向中心差在 2.5 m 内的最近前方对象净距。",
        ),
    }
    header(fig, *names[run])
    for ax in axes:
        setup(ax)
        if run == "S4":
            for q in table(root / "wide_spacings.csv"):
                if q["run"] == run and q["actor"] == "11":
                    ax.axvspan(
                        float(q["left_s"]), min(float(q["right_s"]), t[-1]), color=SHADE, zorder=-3
                    )
    for i, (key, col) in enumerate(zip(labels, [A, C])):
        line = "--" if not i else "-"
        x = episode[key]
        ev = official[key]
        top.plot(t, values(x, "body_speed_mps"), color=col, label=key[0] + "  自车", lw=2.0, ls=line)
        if run == "S4":
            where = values(ev, "collision_any") > 0
            btm.scatter(t[where], np.full(where.sum(), 1 - i), s=27, c=col, marker="s", zorder=3)
            if where.any():
                btm.text(
                    t[where][0] - 0.18,
                    1 - i,
                    f"{t[where][0]:.1f} s 起，{int(where.sum())} 帧",
                    ha="right",
                    va="center",
                    color=col,
                )
            btm.set_yticks([0, 1], ["C   接触", "A   接触"])
            btm.set_ylim(-0.52, 1.52)
        elif run == "S5":
            btm.plot(t, values(x, "raw_edge_m"), color=col, lw=2, ls=line)
            detail = [row for row in table(root / "S5_edge.csv") if row["label"] == key]
            touches = values(detail, "rect_touch") > 0
            btm.scatter(
                t[touches],
                values(x, "raw_edge_m")[touches],
                marker="D",
                s=24,
                facecolors="none",
                edgecolor=col,
                linewidth=1,
                zorder=5,
            )
            mask = values(ev, "offroad") > 0
            if mask.any():
                btm.scatter(
                    t[mask],
                    np.full(mask.sum(), 1.06 + i * 0.07),
                    color=col,
                    marker="|",
                    s=80,
                    transform=btm.get_xaxis_transform(),
                    clip_on=False,
                )
            btm.set_ylabel("路缘净距  (m)")
            btm.set_ylim(bottom=-0.1)
        else:
            btm.plot(t, values(x, "ahead_gap_m"), color=col, lw=2, ls=line)
            btm.set_ylabel("前方净距  (m)")
            btm.set_ylim(bottom=0)
    if run == "S2":
        x = episode["A-S2"]
        v = np.where(
            np.array([z["ahead_id"] == "15" for z in x]), values(x, "ahead_projected_mps"), np.nan
        )
        top.plot(t, v, lw=1.4, color="#328470", label="15 号车沿 A 航向")
    top.set_ylabel("纵向速度  (m/s)")
    top.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.02), frameon=False, ncol=3, borderaxespad=0)
    btm.set_xlabel("从首次决策起的仿真时间  (s)", labelpad=8)
    btm.set_xlim(0, t[-1])
    fig.text(
        0.065,
        0.034,
        f"C02   /   固定回放交通    ·    共同截止 {t[-1]:.1f} s    ·    每组单次闭环，含原生计分截止后的共同窗事件",
        color=MID,
        fontsize=9.7,
    )
    fig.savefig(root / "figures" / (run + ".png"), dpi=155)
    plt.close(fig)


def handoff(root):
    z = table(root / "examples/C-S2/plan.csv")
    fig, axes = plt.subplots(2, 1, figsize=(11.2, 6.9), gridspec_kw={"height_ratios": [1.65, 1]})
    header(
        fig,
        "S2   首次改选进入原生 MPC",
        "局部后轴坐标，x 向前、y 向左。上图纵横刻度不同，下图逐点检查选中计划与 MPC 内部参考的位置误差。",
    )
    fig.subplots_adjust(left=0.12, bottom=0.14, top=0.76, right=0.947, hspace=0.55)
    ax, b = axes
    setup(ax)
    setup(b)
    ax.xaxis.set_major_locator(MultipleLocator(10))
    selected = [p for p in z if p["sent"] == "1"]
    edge = [p for p in z if p["edge"] == "1"]
    for k in sorted(range(6), key=lambda v: max(int(z[64 * v][p]) for p in ("sent", "edge"))):
        u = z[k * 64 : k * 64 + 64]
        eid = u[0]["edge"] == "1"
        win = u[0]["sent"] == "1"
        color = C if win else A if eid else "#BCCACF"
        ax.plot(
            values(u, "x"),
            values(u, "y"),
            lw=2.5 if win or eid else 1.5,
            c=color,
            ls="--" if eid else "-",
        )
    for points, color, dy in [(edge, A, 15), (selected, C, -12)]:
        pos = float(points[-1]["x"]), float(points[-1]["y"])
        ax.scatter(*pos, c=color, marker="D", s=25, zorder=6)
        ax.annotate(
            "k = " + points[0]["k"],
            xy=pos,
            xytext=(7, dy),
            textcoords="offset points",
            fontsize=10,
            color=color,
            fontweight="bold",
        )
    x, y = values(selected, "mpc_x"), values(selected, "mpc_y")
    ax.scatter(x[::3], y[::3], s=22, marker="o", c="white", edgecolor=DEEP, lw=1, zorder=5)
    error = (
        np.linalg.norm(
            np.column_stack([values(selected, "mpc_" + k) - values(selected, k) for k in "xyz"]), axis=1
        )
        * 1000
    )
    b.plot(values(selected, "tick") / 10, error, c=C, lw=1.7)
    b.fill_between(values(selected, "tick") / 10, error, alpha=0.09, color=C)
    b.set_ylim(bottom=0)
    b.set_ylabel("三维误差  (mm)")
    ax.set_ylabel("向左  (m)")
    ax.set_xlabel("向前  (m)")
    b.set_xlabel("候选未来时间  (s)")
    ax.legend(
        handles=[
            Line2D([], [], color=A, ls="--", label="Edge 原选 " + edge[0]["k"]),
            Line2D([], [], color=C, label="C 选中 " + selected[0]["k"]),
            Line2D([], [], lw=0, marker="o", mfc="white", mec=DEEP, label="MPC 参考抽样"),
            Line2D([], [], color="#BCCACF", label="其余四条"),
        ],
        frameon=False,
        ncol=4,
        bbox_to_anchor=(-0.01, 1.01),
        loc="lower left",
        borderaxespad=0,
    )
    fig.text(
        0.065,
        0.032,
        f"C02   /   C-S2 第 0 步    ·    64 个未来点均已核对    ·    最大误差 {error.max():.4f} mm",
        color=MID,
        fontsize=9.7,
    )
    fig.savefig(root / "figures" / "handoff.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    (root / "figures").mkdir(exist_ok=True)
    for scene in ("S2", "S4", "S5"):
        run_case(root, scene)
    handoff(root)
