"""Render locked decisions in the common t0 frame. Display values only are rounded."""

from matplotlib import pyplot as plt, font_manager as fm
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
from grid import cells, closed, environment, map_info
from crosscheck import disk
from guard import verify_lock
from common import *

CASE = [
    ("S1c", 0, "正常窗口", "六条均无原生触发。新选的进度达到饱和，净距相同，舒适度略低。"),
    ("S2", 5, "避开原生接触", "仅 2 号无原生触发。六条都进缓冲区，2 号最晚，在第 64 帧仍计触发。"),
    ("S4", 6, "避开追近车辆", "3、4 号无原生触发。只有 3 号同时避开两种规划缓冲区。"),
    ("S5", 41, "同分后改选成功", "六条在第 1 帧进入路缘缓冲，S 相等。5 号 Q 最高，避开原生道路触发。"),
    (
        "S5",
        42,
        "同分后仍有道路触发",
        "六条在第 1 帧进入路缘缓冲，S 相等。仅 5 号有原生道路触发，Q 最高。",
    ),
    (
        "S5",
        43,
        "同分后仍有道路触发",
        "六条在第 1 帧进入路缘缓冲，S 相等。仅 3 号有原生道路触发，Q 最高。",
    ),
    ("S5", 44, "同分后改选成功", "六条在第 1 帧进入路缘缓冲，S 相等。0、4 号无原生触发，4 号 Q 最高。"),
    ("S4", 40, "全冲突 · 提前", "六条同在第 19 帧进入障碍缓冲，Q 决定改选。原生首触提前 0.1 秒。"),
    ("S2", 111, "全冲突 · 推迟", "均与 O010 接触。缓冲首触由 3.9 推迟至 5.2 秒，原生首触推迟 1.3 秒。"),
]
INK = "#172f45"
OLD = "#ad3a17"
NEW = "#00766b"
RAIL = "#6b4399"
GOLD = "#efb445"
PEER = "#74879d"


def axis(fig, box, center, span):
    ax = fig.add_axes(box)
    ax.set(
        xlim=(center[0] - span[0] / 2, center[0] + span[0] / 2),
        ylim=(center[1] - span[1] / 2, center[1] + span[1] / 2),
        facecolor="#f2f6f9",
        aspect="equal",
        adjustable="datalim",
    )
    ax.set_aspect("equal", adjustable="box")
    ax.tick_params(labelsize=9, colors="#506779", length=0, pad=5)
    for side in ax.spines.values():
        side.set_color("#cbd7df")
    ax.xaxis.set_major_locator(MaxNLocator(7))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.set_axisbelow(True)
    ax.grid(color="white", lw=1.2)
    return ax


def raster(ax, shapes, face, halo):
    if not len(shapes):
        return
    raw = np.unique(np.vstack([cells(p) for p in shapes]), axis=0)
    spread = np.unique((raw[:, None, :] + disk()).reshape(-1, 2), axis=0)
    for seq, color, z in [(spread, halo, 0.6), (raw, face, 0.7)]:
        sq = LOW + (seq[:, None, :] + np.array([[0, 0], [1, 0], [1, 1], [0, 1]])) * RES
        ax.add_collection(
            PolyCollection(sq, facecolor=color, linewidths=0.12, edgecolor="#ffffff", zorder=z)
        )


def draw(r, s, label, note, z, c, g, t, output):
    a, b = int(z["edge"]), int(z["winner"])
    body = g["ego"].reshape(6, 64, 4, 2)[:, t - 1]
    xy = g["centers"].reshape(6, 64, 3)[:, :, :2]
    focus = body[[a, b]].mean((0, 1))
    i = a * 64 + t - 1
    z0 = g["world"][i, 2]
    same = (np.abs(g["actor_z"] - z0) <= (g["height"] + g["vehicle_height"]) / 2) & (g["t"] == t - 1)
    actors = g["body"][same]
    x, y = g["edge_world"].transpose(1, 0, 2)
    along = y - x
    frac = np.sum((g["world"][i] - x)[:, :2] * along[:, :2], axis=1) / np.sum(along[:, :2] ** 2, axis=1)
    lines = g["edge"][np.abs(x[:, 2] + np.clip(frac, 0, 1) * along[:, 2] - z0) <= 3]
    fig = plt.figure(figsize=(15, 10), facecolor="white")
    text = fig.text
    text(0.048, 0.944, f"{r}   /   {s:03d}      {label}", fontsize=22, weight="bold", color=INK)
    text(
        0.952,
        0.947,
        f"Edge  {a}     →     C01  {b}      /      t₀  {z['t0_us']} μs",
        ha="right",
        color=NEW,
        fontsize=14,
    )
    text(0.048, 0.894, note, color=INK, fontsize=14)
    xys = np.vstack([xy.reshape(-1, 2), [0, 0]])
    mid = (xys.max(0) + xys.min(0)) / 2
    width = max(np.ptp(xys[:, 0]) + 12, (np.ptp(xys[:, 1]) + 9) * 2.45)
    ew = max(14.0, np.ptp(body[[a, b], :, 0]) + 6)
    overview = axis(fig, [0.048, 0.539, 0.488, 0.300], mid, [width, width / 2.44])
    detail = axis(fig, [0.586, 0.539, 0.366, 0.300], focus, [ew, ew / 1.83])
    text(0.048, 0.85, "01   六条车身中心轨迹   /   X 向前，Y 向左，单位 m", fontsize=11, color=INK)
    text(
        0.586,
        0.85,
        f"02   第 {t} 帧   /   +{t / 10:.1f} s   /   同高度实录与规划足迹",
        fontsize=11,
        color=INK,
    )
    colors = [PEER] * 6
    colors[a] = OLD
    colors[b] = NEW
    for ax in [overview, detail]:
        zoom = ax is detail
        if zoom:

            def within(arr):
                return arr[
                    (
                        (arr.min(1) < focus + [ew * 0.55, ew * 0.33])
                        & (arr.max(1) > focus - [ew * 0.55, ew * 0.33])
                    ).all(1)
                ]

            raster(ax, within(lines), "#b6a1cc", "#e7def3")
            raster(ax, closed(within(actors)), "#e2a536", "#fae4b8")
        if len(actors):
            ax.add_collection(
                PolyCollection(
                    actors,
                    facecolor="none" if zoom else GOLD,
                    edgecolor="#956203",
                    linewidths=1,
                    zorder=1,
                )
            )
        ax.add_collection(LineCollection(lines, colors=RAIL, linewidths=1.1, zorder=1))
        order = [u for u in range(6) if u not in (a, b)] + [a] + ([b] if b != a else [])
        for u in order:
            selected = u in (a, b)
            q = xy[u]
            ax.plot(
                *q.T,
                color=colors[u],
                ls="--" if u == a and a != b else "-",
                lw=(1.8 if selected else 0.95),
                alpha=0.85 if selected else 0.7,
                zorder=3,
            )
            ax.plot(
                *q[t - 1],
                marker="o" if u != a else "s",
                ms=4 if selected else 2,
                color=colors[u],
                zorder=5,
            )
            if selected or zoom:
                poly = closed(body[u])
                ax.plot(
                    *poly.T,
                    c=colors[u],
                    ls="--" if u == a and a != b else "-",
                    lw=(2.3 if selected else 0.65),
                    alpha=1 if selected else 0.6,
                    zorder=4 if selected else 2,
                )
        if a != b:
            ax.plot(*closed(body[a]).T, c=OLD, ls=(0, (3, 4)), lw=1.9, zorder=5)
        if not zoom:
            ax.add_patch(
                Rectangle(
                    focus - [ew * 0.5, ew / 3.66],
                    ew,
                    ew / 1.83,
                    fill=False,
                    linestyle=":",
                    edgecolor=INK,
                )
            )
            ax.scatter(0, 0, marker="+", color=INK, s=40, zorder=6)
        for j, p in zip(g["j"][same], actors):
            if f"O{j + 1:03d}" == z["edge_target"] and zoom:
                ax.annotate(
                    z["edge_target"],
                    p.mean(0),
                    xytext=(0, 16),
                    textcoords="offset points",
                    ha="center",
                    color=INK,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=2),
                    fontsize=10,
                    zorder=7,
                )
    legend = [
        (0.048, OLD, "虚线  Edge"),
        (0.16, NEW, "实线  C01" if a != b else "C01 与 Edge 重合"),
        (0.29, PEER, "其余候选"),
        (0.39, "#9e6300", "金色  真实占据"),
        (0.53, RAIL, "紫线  道路外缘"),
        (0.685, INK, "浅色格  单侧 0.50 m 圆盘缓冲"),
    ]
    for loc, col, txt in legend:
        if loc == 0.048 and a == b:
            txt = "同一条计划"
        text(loc, 0.48, txt, color=col, fontsize=10.5)
    text(
        0.048,
        0.441,
        "有效域    X ∈ [−80, 240)    Y ∈ [−80, 80) m    ·    0.25 m / 格    ·    交通 64 / 64    ·    道路线代理 384 / 384    ·    行驶面为空，外侧方向未知",
        fontsize=10.5,
        color=INK,
    )
    frame = fig.add_axes([0.048, 0.14, 0.904, 0.27])
    frame.axis("off")
    header = [
        "编号",
        "原生障",
        "原生路",
        "缓冲障",
        "缓冲路",
        "障距 m",
        "路距 m",
        "F",
        "V",
        "安全",
        "进度",
        "舒适",
        "q",
        "Q",
        "S",
    ]
    arr = []
    for k, v in enumerate(c):
        dec = lambda key: "—" if v[key] == "" else f"{float(v[key]):.4f}"
        time = lambda key: "—" if v[key] == "0" else f"{int(v[key]) / 10:.1f}"
        id0 = str(k) + (" E" if k == a else "") + (" C" if k == b else "")
        arr.append(
            [
                id0,
                z["original_v"][k],
                z["original_road"][k],
                time("first_c"),
                time("first_r"),
                dec("min_obs"),
                dec("min_road"),
                v["F"],
                dec("V"),
            ]
            + [dec(j) for j in ["safety", "progress", "comfort", "q", "Q", "S"]]
        )
    tab = frame.table(
        cellText=arr,
        colLabels=header,
        loc="center",
        cellLoc="center",
        bbox=[0, 0, 1, 1],
        colWidths=[
            0.067,
            0.064,
            0.064,
            0.066,
            0.066,
            0.071,
            0.071,
            0.036,
            0.068,
            0.068,
            0.068,
            0.068,
            0.068,
            0.068,
            0.078,
        ],
    )
    tab.auto_set_font_size(False)
    tab.set_fontsize(10.5)
    for (i, j), cell in tab.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor(
            INK
            if i == 0
            else "#d5f0e9"
            if i == b + 1
            else "#fce4d7"
            if i == a + 1
            else ["#f1f5f8", "#e8eff3"][i % 2]
        )
        cell.get_text().set_color("white" if not i else colors[i - 1] if i - 1 in (a, b) else INK)

    def evt(prefix):
        def f(key):
            return "无" if z[key] == "NA" else f"{float(z[key]):.1f} s"

        return f(prefix + "_edge_s") + " → " + f(prefix + "_win_s")

    text(
        0.048,
        0.095,
        f"原生首触    障碍   {evt('obs')}        道路   {evt('road')}          /          原生 C 无触发，H 触发。缓冲列为首次时间（秒），横线表示无触发。",
        color=INK,
        fontsize=11,
    )
    text(
        0.048,
        0.052,
        "距离取全窗最小格心净距，上限分别为 10 和 2 m。进度空缺时贡献为 0。图示按原选所在高度切片，近重合轮廓以数值为准。",
        fontsize=10,
        color="#526679",
    )
    fig.savefig(output, dpi=int(os.environ.get("DPI", "165")))
    plt.close(fig)


def main():
    verify_lock()
    font = fm.FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc").get_name()
    plt.rcParams.update({"font.family": ["DejaVu Sans", font], "axes.unicode_minus": True})
    dest = Path(os.environ["G"]) / "figures"
    dest.mkdir(exist_ok=True)
    p = {(v["run"], int(v["step"])): v for v in rows(OUT / "paired.csv")}
    c = list(rows(OUT / "replay/candidates.csv"))
    events = []
    for r, s, title, note in CASE:
        z = p[r, s]
        d = load(CACHE / (r + ".npz"))
        g = environment(d, s, map_info(d))
        cc = [v for v in c if v["run"] == r and int(v["step"]) == s]
        check(len(cc) == 6 and g["good"].all() and g["support"].all(), "case mask")
        tick = round(float(z["union_edge_s"]) * 10) if z["union_edge_s"] != "NA" else 64
        name = f"{r}_{s:03d}.png"
        draw(r, s, title, note, z, cc, g, tick, dest / name)
        events.append(
            {k: z[k] for k in KEY + ["edge", "winner", "group", "edge_target", "cluster"]}
            | dict(tick=tick, file=name, assessment=note)
        )
    write(dest / "index.csv", events)
    check(not list(rows(OUT / "introduced.csv")), "additional figures required for introduced events")


if __name__ == "__main__":
    main()
