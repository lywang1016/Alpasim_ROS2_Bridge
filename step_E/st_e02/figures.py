"""Static scientific plots from the already sealed batch."""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from common import xy_corners
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from .export import OUT, ROOT, TAB, V, rows, write
from .geometry import World, angles, connect, map_for, original, read

INK = "#152d42"
GREY = "#617688"
GREEN = "#007b70"
BLUE = "#255dc0"
AMBER = "#bf6910"
RED = "#bb3838"
PALE = "#e2e9f0"
COL = dict(P=INK, G=AMBER, T=GREEN, OUT=BLUE)
TIME = np.arange(1, 65) / 10
plt.rcParams.update(
    {
        "font.family": "Noto Sans CJK SC",
        "font.size": 10,
        "axes.edgecolor": PALE,
        "axes.labelcolor": GREY,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "text.color": INK,
        "xtick.color": GREY,
        "ytick.color": GREY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": PALE,
        "grid.alpha": 0.7,
        "axes.axisbelow": True,
        "axes.unicode_minus": False,
    }
)
DEST = OUT / "figures"


def st_panel(ax, st, obs, road, unknown, paths, title):
    c = np.where(obs <= 0, 2, np.where(obs <= 0.5, 1, 0))
    c = np.where(road[None] <= 0.5, 3, c)
    c = np.where(road[None] <= 0, 4, c)
    c = np.where(obs <= 0.5, np.where(obs <= 0, 2, 1), c)
    c = np.where(unknown, 5, c)
    ax.grid(False)
    ax.pcolormesh(
        TIME,
        st,
        c.T,
        shading="nearest",
        cmap=ListedColormap(
            ["#f7f9fa", "#ffcfac", "#ec7770", "#ddd4f6", "#967ad2", "#475467"]
        ),
        vmin=0,
        vmax=5,
    )
    for key, s in paths.items():
        ax.plot(
            np.r_[0.0, TIME],
            np.r_[0.0, s],
            color=COL[key],
            lw=2.35 if key == "T" else 1.7,
            ls="--" if key == "G" else "-",
            label=key,
        )
    ax.set(
        xlabel="相对时间 t (s)",
        ylabel="本路径里程 s (m)",
        xlim=(0, 6.4),
        ylim=(0, st[-1]),
        title=title,
    )
    ax.legend(loc="upper left", frameon=True, ncol=2, fontsize=9)


def draw(arg):
    name, note = arg
    branch = "E" if name[0] == "C" else "D"
    art = name + "-r8-s0"
    folder = V / "feed" / branch
    path = ROOT / "final" / branch / art
    world = read(folder / (name + ".npz"))
    w = World(world, *map_for(folder / (name.split("-")[1] + ".npz")))
    r = json.loads((path / "record.json").read_text())["results"]
    audit = json.loads((ROOT / "post" / branch / art / "rows.json").read_text())
    data = read(path / "plans.npz")
    with np.load(path / "tree.npz") as tree:
        graph = {k[6:]: tree[k] for k in tree.files if k.startswith("G_map_")}
    _, s, pose = connect(*original(world), 0.05)
    c, b = w.body(*pose(s))
    road, _, rm, _ = w.road_boxes(c, b)
    obs = w.dynamic(
        np.tile(c, (64, 1)), np.tile(b, (64, 1, 1)), np.repeat(np.arange(64), len(s))
    ).reshape(64, len(s), 5)
    key = "P" if r["OUT"]["source"] == "P" else r["T"]["source"]
    fig = plt.figure(figsize=(15, 13), facecolor="white")
    gs = fig.add_gridspec(
        4,
        6,
        height_ratios=[1.05, 1.07, 0.82, 0.82],
        left=0.065,
        right=0.97,
        top=0.897,
        bottom=0.06,
        hspace=0.49,
        wspace=0.52,
    )
    fig.text(
        0.065, 0.958, f"{branch}    /    {name}     {note}", fontsize=21, weight="bold"
    )
    fig.text(
        0.065,
        0.926,
        f"OUT  ←  {key}      时域 6.4 s     •     "
        + ("记录非自车未来" if branch == "E" else "历史恒速度外推")
        + "     •     原生首碰  P  "
        + str(audit["P"]["col_first"] or "无")
        + "    OUT  "
        + str(audit["OUT"]["col_first"] or "无")
        + "   (s)",
        color=GREY,
        fontsize=11,
    )
    fig.legend(
        handles=[
            Patch(color=a, label=b)
            for a, b in zip(
                ["#ec7770", "#ffcfac", "#967ad2", "#ddd4f6", "#475467"],
                ["原始障碍", "障碍缓冲", "原始道路", "道路缓冲", "未知"],
            )
        ],
        ncol=5,
        loc="upper right",
        bbox_to_anchor=(0.979, 0.954),
        frameon=False,
        handlelength=1,
    )
    st_panel(
        fig.add_subplot(gs[0, :3]),
        s,
        obs[:, :, 0],
        road,
        (rm[None] != 0) | (obs[:, :, 4] != 0),
        {"P": data["P_s"]},
        "01   原始后轴路径 P" + ("   /   OUT = P" if key == "P" else ""),
    )
    st_panel(
        fig.add_subplot(gs[0, 3:]),
        graph["st"],
        graph["obs"],
        graph["road"],
        (graph["om"] != 0) | (graph["rm"][None] != 0),
        {m: data[m + "_s"] for m in ["G", "T"]},
        "02   冻结几何 G 与调速 T" + ("   /   OUT = T" if key != "P" else ""),
    )
    tick = max(
        1, round(10 * (audit["P"]["col_first"] or audit["P"]["native_first"] or 0.5))
    )
    ax = fig.add_subplot(gs[1, :4])
    ax.add_collection(LineCollection(w.sc.lines, colors="#4a6172", linewidths=1.25))
    bodies = w.objects[w.meta[:, 0] == tick - 1]
    ax.add_collection(
        PolyCollection(bodies, facecolor="#f1a698", edgecolor=RED, alpha=0.72, lw=1.1)
    )
    for m in ["P", "G", "T", "OUT"]:
        p = data[m + "_x"]
        ax.plot(
            *p[:, :2].T,
            color=COL[m],
            lw=2 if m != "OUT" else 1.5,
            ls=":" if m == "OUT" else "--" if m == "G" else "-",
            label=m,
        )
        q = xy_corners(data[m + "_center"], angles(data[m + "_r"]), w.dims)[tick - 1]
        ax.fill(
            *q.T,
            facecolor="none",
            edgecolor=COL[m],
            linewidth=1.7,
            ls="--" if m in ("OUT", "G") else "-",
        )
    p = data["P_x"]
    middle = (p[:, 1].max() + p[:, 1].min()) / 2
    lim = max(6.0, np.ptp(p[:, 1]) * 0.6 + 4.0)
    ax.set(
        xlim=(min(-4.0, p[:, 0].min() - 4), p[:, 0].max() + 7),
        ylim=(middle - lim, middle + lim),
        xlabel="X 向前 (m)",
        ylabel="Y 向左 (m)",
        title=f"03   局部 BEV    /    {tick / 10:.1f} s 规划环境与自车完整矩形",
    )
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(ncol=4, fontsize=9, loc="upper right", handlelength=1.8)
    ax = fig.add_subplot(gs[1, 4:])
    ax.axis("off")
    ax.set_title("04   封存后复核   /   无缓冲")
    cols = ["模式", "S", "F", "原生碰撞", "路外失败", "稠密疑点"]
    body = [
        [
            m,
            f"{r[m]['S']:.2f}",
            r[m]["F"],
            audit[m]["native_collision"],
            audit[m]["native_road_fail"],
            audit[m]["dense"]["dense_review"],
        ]
        for m in COL
    ]
    tb = ax.table(
        cellText=body,
        colLabels=cols,
        cellLoc="center",
        bbox=(0, 0.24, 1, 0.67),
        colWidths=[0.12, 0.16, 0.07, 0.2, 0.2, 0.2],
    )
    tb.auto_set_font_size(False)
    tb.set_fontsize(9)
    for (i, j), cell in tb.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#dfebf1" if not i else "#f2f6f9" if i != 4 else "#e0f3ef")
        if i > 0 and j >= 3 and body[i - 1][j]:
            cell.get_text().set_color(RED)
    ax.text(
        0,
        0.085,
        "同一路径可重叠。P 的里程独立计算。\\n纵向速度取命令响应或离散中点反解。".replace(
            "\\n", "\n"
        ),
        fontsize=10,
        color=GREY,
    )
    charts = [
        ("v", "速度 (m/s)"),
        ("ax", "纵向加速度 (m/s²)"),
        ("ay", "横向加速度 (m/s²)"),
        ("k", "曲率 (1/m)"),
        ("obs", "原始障碍栅格净距 (m)"),
        ("box_r", "完整车身道路净距 (m)"),
    ]
    for j, (col, label) in enumerate(charts):
        ax = fig.add_subplot(gs[2 + j // 3, (j % 3) * 2 : (j % 3) * 2 + 2])
        for m in COL:
            ax.plot(
                TIME,
                data[m + "_" + col],
                label=m,
                color=COL[m],
                ls={"P": "-", "G": "--", "T": "-", "OUT": ":"}[m],
                lw=2.3 if m == "OUT" else 1.5,
            )
        if col in ("obs", "box_r"):
            ax.axhline(0.5 if col == "obs" else 0, c=RED, lw=0.9, ls="--")
        ax.set(title=label, xlim=(0, 6.4), xlabel="时间 (s)")
    out = DEST / (name + ".png")
    fig.savefig(out, dpi=140)
    plt.close(fig)
    np.savez_compressed(
        DEST / (name + ".npz"),
        P_s=s,
        P_obs=obs[:, :, 0],
        P_road=road,
        P_om=obs[:, :, 4],
        P_rm=rm,
        **graph,
    )
    return dict(
        name=name,
        group=branch,
        description=note,
        out_source=key,
        tick=tick,
        file="figures/" + name + ".png",
    )


def overview():
    risk = [
        r
        for r in rows(TAB / "risk_transitions.csv")
        if r["subset"] == "all"
        and r["scene"] == "ALL"
        and r["seed"] == "0"
        and r["pair"] == "P-OUT"
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    fig.subplots_adjust(top=0.77, left=0.135, right=0.96, bottom=0.17, wspace=0.52)
    fig.text(
        0.045, 0.9, "主批   /   6.4 秒内触发风险的窗口", fontsize=18, weight="bold"
    )
    fig.text(
        0.045,
        0.83,
        "每组 560 个已发控历史节点   ·   P 原计划    OUT 最终拟输出   ·   相关窗口不能折算为事故数",
        color=GREY,
        fontsize=11,
    )
    for branch, ax in zip("ED", axes):
        a = {r["risk"]: r for r in risk if r["branch"] == branch}
        ax.set(
            title=branch + ("    记录交通" if branch == "E" else "    恒速外推"),
            xlim=(0, 165),
            xlabel="窗口数",
        )
        labels = ["障碍缓冲", "原始障碍", "原生碰撞", "原生路外失败", "矩形触线失败"]
        for i, k in enumerate(
            (
                "halo_c",
                "raw_c",
                "native_collision",
                "native_road_fail",
                "body_road_fail",
            )
        ):
            q = a[k]
            for dx, h, c in [
                (0.16, int(q["n10"]) + int(q["n11"]), GREY),
                (-0.16, int(q["n01"]) + int(q["n11"]), GREEN),
            ]:
                ax.barh(4 - i + dx, h, 0.27, color=c)
                ax.text(h + 2, 4 - i + dx, str(h), va="center", fontsize=10)
        ax.set_yticks(range(5), labels[::-1])
        ax.grid(False, axis="y")
    fig.legend(
        handles=[Patch(color=GREY, label="P"), Patch(color=GREEN, label="OUT")],
        loc="upper right",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.965, 0.97),
    )
    fig.savefig(DEST / "overview.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True)
    cases = [
        ("C-S4-026", "后车追近，窗口内消除接触"),
        ("C-S4-011", "接触推迟到窗口末端"),
        ("B-S4-025", "提前通过，窗口内未接触"),
        ("B-S4-053", "外推环境与记录交通"),
        ("B-S5-022", "保留几何参考时序"),
        ("B-S5-039", "调速后仍有帧间疑点"),
        ("B-S5-040", "矩形已触线，原生起点清洁"),
        ("B-S5-041", "P 与 T 的接纳差异"),
        ("B-S5-042", "继承触线与恢复"),
        ("B-S5-045", "急弯离散与稠密约束"),
        ("B-S5-048", "近端支撑 1.375 m"),
        ("C-S5-045", "E 组弯道对照"),
        ("C-S5-041", "只调速消融未找到合格解"),
        ("B-S2-110", "近停曲率可观测性"),
    ]
    overview()
    with ProcessPoolExecutor(5) as pool:
        write("figures", list(pool.map(draw, cases)))
