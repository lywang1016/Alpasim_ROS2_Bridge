"""Render real, co-registered path geometry from the diagnostic artifacts."""

import os
from pathlib import Path
from shutil import copy2

import matplotlib.pyplot as plt
import numpy as np
import shapely as sh
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from scipy.spatial.transform import Rotation

from .replay import prepare_cache, rows, table

INK = "#172c40"
GRAY = "#50657b"
WARM = "#c54732"
TEAL = "#007f79"
GOLD = "#f1c163"
PALE = "#f4f7fa"
STAGES = ["raw64", "zerodense", "bestdense"]
COLORS = [INK, WARM, TEAL]
NAMES = ["原选 64 点", "零扰动", "优化后"]
CASES = {
    "B-S5": [
        0,
        9,
        19,
        22,
        30,
        31,
        32,
        33,
        34,
        35,
        36,
        37,
        38,
        39,
        40,
        41,
        42,
        43,
        44,
        45,
        46,
        47,
        48,
        49,
        50,
        51,
        52,
        53,
    ],
    "C-S5": [18, 21, 22, 31, 36, 41, 42, 45, 53],
    "B-S2": [109],
}
TITLES = {
    ("B-S5", 0): "入口处已在缓冲层内",
    ("B-S5", 19): "连续几何缓冲暴露长度增幅最大",
    ("B-S5", 22): "原生路外长度降幅最大",
    ("B-S5", 30): "几毫米的拟合差异改变了路缘接触判定",
    ("B-S5", 31): "入弯前移开车身，解除原生路外触发",
    ("B-S5", 36): "恢复的净距小于 0.5 m",
    ("B-S5", 37): "原生通过，完整矩形仍触及路缘",
    ("B-S5", 41): "最接近实际首次路外的事前窗口",
    ("B-S5", 42): "历史首个路外状态，起点已在路外",
    ("B-S5", 45): "接触影响长度增加，检查采样敏感性",
    ("B-S5", 46): "侵入峰值和原生路外长度小幅增加",
    ("B-S5", 52): "64 个位置漏掉起步段的原生路外",
    ("C-S5", 18): "原选远端的路外触发消失",
    ("C-S5", 21): "弯道外侧的局部侵入消失",
    ("C-S5", 42): "同一步号的 C 自身状态",
    ("C-S5", 53): "等距栅格通过，加密后缓冲触发",
    ("B-S2", 109): "最小净距降幅最大，仍高于缓冲阈值",
}


def style():
    plt.rcParams.update(
        {
            "font.family": "Noto Sans CJK JP",
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": GRAY,
            "axes.edgecolor": "#d6dfe7",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": GRAY,
            "ytick.color": GRAY,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.unicode_minus": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.dpi": 140,
        }
    )


def frame(ax, title):
    ax.grid(True, color="#e4eaf1", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=12, fontweight="medium", pad=9)
    ax.yaxis.set_major_locator(MaxNLocator(5))


def road(ax, a):
    rails = sh.MultiLineString(a["display_edges"].tolist())
    layer = rails.buffer(0.5)
    for p in sh.get_parts(layer):
        ax.fill(*p.exterior.xy, color=GOLD, alpha=0.31, linewidth=0)
        for ring in p.interiors:
            ax.fill(*ring.xy, color="white")
    ax.add_collection(LineCollection(a["display_edges"], colors="#77530e", linewidths=2))


def render(r, a, target):
    step = int(r["step"])
    label = r["label"]
    fig = plt.figure(figsize=(13, 8))
    fig.text(
        0.055,
        0.945,
        f"{label}  /  {step:03d}     {TITLES[label, step]}",
        fontsize=18,
        weight="bold",
    )
    phase = (
        ("历史路外期间" if 42 <= step <= 52 else "首次路外前" if step < 42 else "历史路外后")
        if label == "B-S5"
        else "本组历史无路外"
    )
    fig.text(
        0.055,
        0.907,
        f"{phase}     ·     下发候选 {r['sent']}     ·     主种子      "
        f"J   {float(r['zero_J']):.6f}  →  {float(r['best_J']):.6f}     ·     "
        f"最大横移   {float(r['best_max_abs_d']):.3f} m",
        fontsize=11,
        color=GRAY,
    )
    j = 1 + np.argmin(a["zerodense_gap"][1:])
    u = a["zerodense_u"][j]
    jraw = np.argmin(abs(a["raw64_s"] - u))
    center = a["zerodense_center"][j, :2]
    coords = [a["raw64_rear"], a["zerodense_rear"], a["bestdense_rear"]]
    bounds = np.vstack(coords)
    lo, hi = bounds.min(axis=0), bounds.max(axis=0)
    mid = (hi + lo) / 2
    half = max(7.0, (hi[0] - lo[0]) / 2 + 4.5, ((hi[1] - lo[1]) / 2 + 3) * 1.78)
    for n, (ctr, radius, ax) in enumerate(
        [
            (mid, half, fig.add_axes([0.058, 0.480, 0.414, 0.35])),
            (center, 6.0, fig.add_axes([0.551, 0.480, 0.414, 0.35])),
        ]
    ):
        road(ax, a)
        for idx, (tag, xy, col) in enumerate(zip(STAGES, coords, COLORS)):
            if idx:
                ax.plot(*xy.T, color=col, lw=1.7, ls="--" if idx == 1 else "-")
            else:
                ax.scatter(*xy.T, s=14, facecolors="white", edgecolors=INK, linewidths=1, zorder=6)
            k = jraw if not idx else j
            ax.fill(*a[tag + "_body"][k].T, color=col, alpha=0.055)
            body = a[tag + "_body"][k]
            ax.plot(
                *np.vstack([body, body[0]]).T,
                color=col,
                lw=1.3,
                ls=[":", "--", "-"][idx],
                zorder=4 + idx,
            )
            if n == 0:
                ax.plot(*xy[-1], marker=">", color=col, ms=5)
        ax.set_xlim(ctr[0] - radius, ctr[0] + radius)
        ax.set_ylim(ctr[1] - radius / 1.78, ctr[1] + radius / 1.78)
        ax.set_aspect("equal", adjustable="box")
        frame(
            ax,
            (
                "局部后轴路径  ·  前向 X / 左向 Y  (m)"
                if n == 0
                else f"零扰动最小净距处的完整车身  ·  u = {u:.2f} m"
            ),
        )
    fig.legend(
        handles=[
            Line2D([0], [0], color=INK, marker="o", mfc="white", ls="", label=NAMES[0]),
            Line2D([0], [0], color=WARM, ls="--", lw=2, label=NAMES[1]),
            Line2D([0], [0], color=TEAL, lw=2, label=NAMES[2]),
            Line2D([0], [0], color="#77530e", lw=2, label="USDZ 地图路缘"),
            Patch(facecolor=GOLD, alpha=0.5, label="0.5 m 几何缓冲区"),
        ],
        loc="center",
        bbox_to_anchor=(0.5, 0.430),
        ncol=5,
        frameon=False,
    )
    ax = fig.add_axes([0.065, 0.14, 0.565, 0.232])
    ax.axhspan(0, 0.5, color=GOLD, alpha=0.16)
    ax.axhline(0, color=INK, lw=1)
    ax.axhline(0.5, color="#ac7606", lw=1, ls=":")
    ax.axvline(u, color=GRAY, lw=0.9, ls=":")
    for tag, col, ls in zip(STAGES, COLORS, ["", "--", "-"]):
        if tag == "raw64":
            ax.scatter(
                a[tag + "_s"], a[tag + "_gap"], s=15, facecolors="white", edgecolors=col, zorder=4
            )
        else:
            ax.plot(a[tag + "_u"][1:], a[tag + "_gap"][1:], ls=ls, lw=1.8, color=col)
    ax.set_xlim(0, a["zerodense_u"][-1])
    ax.set_xlabel("原路径弧长 u  (m)")
    frame(ax, "完整矩形与路缘的局部净距  (m)    ·    负值表示侵入")
    fig.text(0.678, 0.364, "独立复核", size=12, weight="medium")
    for i, name in enumerate(["原选", "零扰动", "优化后"]):
        fig.text(0.819 + i * 0.068, 0.318, name, ha="center", color=COLORS[i], size=10)
    for k, (title, field, fmt) in enumerate(
        [
            ("最小净距 / m", "min_m", ".5f"),
            ("路缘接触 / m", "touch_m", ".4f"),
            ("原生路外 / m", "native_m", ".4f"),
            ("缓冲暴露 / m", "vector_m", ".2f"),
        ]
    ):
        y = 0.271 - k * 0.046
        fig.text(0.675, y, title, color=GRAY)
        for i, tag in enumerate(STAGES):
            fig.text(
                0.819 + i * 0.068,
                y,
                format(float(r[tag + "_" + field]), fmt),
                ha="center",
                size=10,
                color=COLORS[i],
            )
    fig.text(
        0.06,
        0.035,
        "原选取 64 个原始姿态，足迹取最近对应点。另两条路径按不大于 0.05 m 加密。长度按各自弧长积分，固定起点单列。地图仅展示附近同层路缘。",
        fontsize=9,
        color=GRAY,
    )
    fig.savefig(target)
    plt.close(fig)


def overview(data, target):
    fig, axs = plt.subplots(2, 2, figsize=(13, 7.6))
    fig.subplots_adjust(left=0.075, right=0.97, top=0.812, bottom=0.135, hspace=0.46, wspace=0.18)
    fig.text(0.064, 0.927, "S5    /    路外暴露减少，部分近路缘冲突仍在", size=19, weight="bold")
    fig.text(
        0.064,
        0.874,
        "两组使用各自的历史状态与下发轨迹。灰色区间标出 B 实际路外第 42–52 步，C 仅对齐步号。",
        size=11,
        color=GRAY,
    )
    for j, g in enumerate("BC"):
        sub = [v for v in data if v["label"] == g + "-S5" and int(v["step"]) < 60]
        for i, (k, n) in enumerate(
            [("native_m", "原生路外影响长度"), ("min_m", "完整矩形最小净距")]
        ):
            ax = axs[i, j]
            ax.axvspan(41.5, 52.5, color="#dde5ed", alpha=0.6)
            if i:
                ax.axhline(0.5, ls=":", color="#a97000")
                ax.axhline(0, lw=1, color=INK)
                ax.set_ylim(-0.71, 2.1)
            else:
                ax.set_ylim(-0.2, 8.2)
            for tag, col, m in zip(STAGES[1:], COLORS[1:], ["o", "s"]):
                ax.plot(
                    [int(r["step"]) for r in sub],
                    [float(r[tag + "_" + k]) for r in sub],
                    lw=1.6,
                    marker=m,
                    markersize=3.3,
                    color=col,
                    ls="-" if tag == "bestdense" else "--",
                )
            frame(ax, f"{g}    {n}  (m)")
            ax.set_xlim(-0.6, 59.6)
            ax.set_xticks([0, 10, 18, 22, 31, 36, 42, 47, 52, 59])
            if i:
                ax.set_xlabel("发控步号")
    fig.legend(
        handles=[
            Line2D([0], [0], lw=2, color=WARM, ls="--", label="零扰动"),
            Line2D([0], [0], lw=2, color=TEAL, label="优化后"),
            Line2D([0], [0], lw=1, color="#a97000", ls=":", label="0.5 m 净距"),
        ],
        loc="center",
        bbox_to_anchor=(0.5, 0.038),
        frameon=False,
        ncol=3,
    )
    fig.savefig(target)
    plt.close(fig)


def run():
    style()
    out = Path(os.environ["O"])
    root = Path(os.environ["P"])
    work = Path(os.environ["Z"])
    for name in ("figures", "cases"):
        (out / name).mkdir(exist_ok=False)
    data = rows(out / "tables/main.csv")
    overview(data, out / "figures/S5.png")
    manifest = []
    maps = {run: prepare_cache(Path(os.environ["BASE"]), "B", run)[0] for run in ("S5", "S2")}
    binding = {i["sha256"]: i["choice"] for i in rows(work / "input/inputs.csv")}
    for r in data:
        label, step = r["label"], int(r["step"])
        if step not in CASES.get(label, []):
            continue
        name = r["artifact"]
        f = out / "cases" / name
        copy2(root / "full/paths" / name, f)
        copy2(work / "audit_full/paths" / name, f.with_suffix(".geometry.npz"))
        with np.load(f) as geo, np.load(binding[r["sha256"]]) as raw:
            rig = geo["rig"]
            mp = maps[r["run"]]
            local = (mp.edges - rig[:3]) @ Rotation.from_quat(rig[3:]).as_matrix()
            select = (np.abs(local[:, :, 2]) < 3).all(axis=1) & (
                np.abs(local[:, :, :2]).min(axis=1) < 75
            ).all(axis=1)
            display = local[select, :, :2]
            k = int(r["sent"])
            np.savez_compressed(
                f.with_suffix(".map.npz"),
                local=local[select],
                ids=np.flatnonzero(select),
                endpoints=mp.ends[select],
                om=raw["om"][k],
                rm=raw["rm"][k],
                k=k,
            )
        plot = ""
        if (label, step) in TITLES:
            with np.load(f) as geom, np.load(f.with_suffix(".geometry.npz")) as a:
                plot = f.stem + ".png"
                render(
                    r,
                    dict(a) | {"raw64_rear": geom["xyz"][:, :2], "display_edges": display},
                    out / "figures" / plot,
                )
        manifest.append(
            {
                "label": label,
                "step": step,
                "session": r["session"],
                "sent": r["sent"],
                "path": name,
                "geometry": f.with_suffix(".geometry.npz").name,
                "map": f.with_suffix(".map.npz").name,
                "plot": plot,
            }
        )
    table(out / "cases/index.csv", manifest)
    print(len(manifest), "case pairs;", len(TITLES) + 1, "plots")


if __name__ == "__main__":
    run()
