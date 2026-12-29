"""Offline, decision-local road geometry and four-way path comparisons."""

import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from scipy.spatial.transform import Rotation

from ..stomp_e01.replay import prepare_cache, rows, table
from ..stomp_e01.vector_check import body_corners

Z = Path(os.environ["Z"])
OUT = Path(os.environ["O"]) / "cases"
COLORS = {
    "original": "#677690",
    "zero": "#ad7c00",
    "e01": "#893cb4",
    "r2": "#047b71",
    "prior": "#cf3342",
}
TITLES = {
    "original": "Original",
    "zero": "Zero",
    "e01": "E01",
    "r2": "R2.7",
    "prior": "Rejected revision",
}


@lru_cache(3)
def rails(scene):
    return prepare_cache(Path(os.environ["BASE"]), "B", scene)[0].edges


def compact(path, dim):
    with np.load(path) as z:
        gap = z["gap"]
        s = z["s"]
        idx = np.unique(
            np.r_[
                z["coarse"],
                z["idx64"],
                z["nodes"],
                np.argmin(gap),
                np.flatnonzero(s <= 3.0),
                np.flatnonzero(np.diff(z["native"])),
            ]
        )
        d = {
            k: z[k][idx]
            for k in (
                "rear",
                "center",
                "yaw",
                "s",
                "u",
                "native",
                "gap",
                "grid",
                "k",
                "valid",
            )
        }
        d.update(
            idx64=np.searchsorted(idx, z["idx64"]),
            nodes=np.searchsorted(idx, z["nodes"]),
        )
    d["foot"] = body_corners(d["center"], d["yaw"], dim)
    return d


def plot(file, tag, old):
    with np.load(file) as pack:
        edges = pack["edges"]
        data = {
            k: {j[len(k) + 1 :]: pack[j] for j in pack.files if j.startswith(k + "_")}
            for k in COLORS
            if k + "_s" in pack.files
        }
    g = data["r2"]
    idx = g["gap"].argmin()
    fig = plt.figure(figsize=(12.8, 8.2), facecolor="#f7f9fc")
    xy = np.vstack([d["foot"].reshape(-1, 2) for d in data.values()])
    if np.ptp(xy[:, 1]) > 0.57 * np.ptp(xy[:, 0]):
        grid = fig.add_gridspec(
            3,
            2,
            left=0.064,
            right=0.968,
            bottom=0.084,
            top=0.84,
            width_ratios=[0.90, 1.1],
            height_ratios=[1.45, 1, 1],
            wspace=0.23,
            hspace=0.57,
        )
        ax = fig.add_subplot(grid[:, 0])
        detail = fig.add_subplot(grid[0, 1])
    else:
        grid = fig.add_gridspec(
            3,
            2,
            left=0.064,
            right=0.968,
            bottom=0.084,
            top=0.84,
            width_ratios=[1.12, 1],
            height_ratios=[1.35, 1, 1],
            wspace=0.23,
            hspace=0.52,
        )
        ax = fig.add_subplot(grid[0, :])
        detail = fig.add_subplot(grid[1:, 0])
    gapax = fig.add_subplot(grid[1, 1])
    bend = fig.add_subplot(grid[2, 1])
    axes = [ax, detail, gapax, bend]
    for a in axes:
        a.set_facecolor("white")
        a.tick_params(colors="#34475b", labelsize=8)
        for spine in a.spines.values():
            spine.set_color("#d6dfeb")
        a.grid(color="#e9eef5", linewidth=0.55)
        a.set_axisbelow(True)
    fig.text(
        0.064,
        0.937,
        tag + ("    /    " + old if old else ""),
        size=16,
        color="#122b47",
        weight="bold",
    )
    fig.text(
        0.064,
        0.894,
        "R2.7    |    minimum body gap  %+.4f m      peak |κ|  %.3f m⁻¹      arc  %.2f m"
        % (g["gap"][idx], abs(g["k"]).max(), g["s"][-1]),
        size=10,
        color="#075b55",
    )
    fig.legend(
        [Line2D([], [], color=COLORS[k], lw=2) for k in data]
        + [
            Line2D([], [], color="#d36527", lw=2),
            Line2D([], [], color="#ffc787", lw=6),
        ],
        [TITLES[k] for k in data] + ["Road edge", "0.5 m"],
        loc="upper right",
        bbox_to_anchor=(0.978, 0.953),
        ncol=4,
        fontsize=8,
        frameon=False,
    )
    for a, lo, hi in [
        (ax, xy.min(0) - [1, 0.9], xy.max(0) + [1, 0.9]),
        (detail, [-1.7, -2.85], [8.25, 2.85]),
    ]:
        a.set_xlim(lo[0], hi[0])
        a.set_ylim(lo[1], hi[1])
        a.set_aspect("equal", adjustable="box")
        a.apply_aspect()
        lw = (
            0.5
            * (
                a.transData.transform((1.0, 0.0))[0]
                - a.transData.transform((0.0, 0.0))[0]
            )
            * 72
            / fig.dpi
        )
        a.add_collection(
            LineCollection(
                edges[:, :, :2],
                colors="#ffedd5",
                lw=2 * lw,
                alpha=1.0,
                capstyle="round",
                zorder=1,
            )
        )
        a.add_collection(
            LineCollection(edges[:, :, :2], colors="#d36527", lw=1.2, zorder=2)
        )
        for k, d in data.items():
            style = {
                "original": ":",
                "zero": "--",
                "e01": "-.",
                "r2": "-",
                "prior": "--",
            }[k]
            a.plot(*d["rear"].T, style, color=COLORS[k], lw=1.65, zorder=5)
            if a is detail and k in ("e01", "r2", "prior"):
                for at in [1.1, 2.8]:
                    a.fill(
                        *d["foot"][np.abs(d["s"] - at).argmin()].T,
                        ec=COLORS[k],
                        fc="none",
                        lw=1,
                        ls=style,
                        alpha=0.72,
                    )
        a.fill(*g["foot"][0].T, fc="#334b6920", ec="#334b69", lw=1.2, zorder=3)
        a.fill(*g["foot"][idx].T, fc="#049a8420", ec="#047b71", lw=1.3, zorder=4)
        a.scatter([0], [0], s=19, c="#122b47", zorder=8)
        a.scatter(*g["rear"][idx], s=49, c="#047b71", marker="x", zorder=8)
        a.set_ylabel("Left  /  m", size=8)
        a.set_xlabel("Forward  /  m", size=8)
    ax.set_title(
        "Full paths   ·   dot = rear axle at start    × = minimum gap",
        loc="left",
        fontsize=9,
    )
    detail.set_title(
        "First metres   ·   outlines at 0, 1.1 and 2.8 m", loc="left", fontsize=10
    )
    for a, key, title in (
        (gapax, "gap", "Full rectangle clearance  /  m"),
        (bend, "k", "Curvature  /  m⁻¹"),
    ):
        a.set_title(title, loc="left", fontsize=10)
        if key == "gap":
            a.axhspan(0, 0.5, color="#fff4de")
            a.axhline(0, color="#c04835", lw=0.9)
        for k, d in data.items():
            a.plot(
                d["s"],
                d[key],
                color=COLORS[k],
                lw=1.6 if k == "r2" else 1.15,
                linestyle="--" if k in ("zero", "prior") else "-",
            )
        a.set_xlim(0, min(9, g["s"][-1]))
        a.set_xlabel("Path arc  /  m", size=8)
    fig.savefig(file.with_suffix(".png"), dpi=118)
    plt.close(fig)


def case(task):
    r, prior = task
    tag = r["artifact"]
    name = r["name"]
    seed = r["replicate"]
    m = "main" if seed == "0" else "extra"
    old = "refs" if seed == "0" else "oldextra"
    dst = OUT / (prior + "_" + tag if prior else tag)
    with np.load(Z / "snapshots" / (name + ".npz")) as z:
        dims = z["dims"]
        rig = z["rig"]
        save = dict(
            dims=dims,
            offset=z["offset"],
            rig=rig,
            selected_xyz=z["xyz"],
            selected_rot=z["rot"],
        )
    files = {
        "original": ("refs", name + "-original-s0"),
        "zero": ("refs", name + "-zero-s0"),
    }
    if name != "B-S2-110":
        files["e01"] = (old, name + "-e01-s" + seed)
    files["r2"] = (m, tag)
    if prior:
        files["prior"] = (prior, tag)
        shutil.copyfile(
            Path(os.environ["PREV"]) / prior / "trials" / (tag + ".json.gz"),
            dst.with_suffix(".json.gz"),
        )
    for key, (mode, artifact) in files.items():
        source = Path(os.environ["PREV"]) if key == "prior" else Z
        g = compact(source / ("review_" + mode) / "paths" / (artifact + ".npz"), dims)
        save.update({key + "_" + k: v for k, v in g.items()})
        sweep = source / ("sweep_" + mode) / "paths" / (artifact + ".npz")
        if key in ("prior", "r2") and sweep.exists():
            with np.load(sweep) as a:
                for f in ("s", "gap", "native", "valid"):
                    save["fine_" + key + "_" + f] = a[f]
    ed = rails(name.split("-")[1])
    local = (
        Rotation.from_quat(rig[3:])
        .inv()
        .apply((ed - rig[:3]).reshape(-1, 3))
        .reshape(-1, 2, 3)
    )
    center = save["r2_center"]
    ok = (
        (local.max(1) >= center.min(0) - [8, 8, 3])
        & (local.min(1) <= center.max(0) + [8, 8, 3])
    ).all(1)
    save["edges"] = local[ok]
    save["map_indices"] = np.flatnonzero(ok)
    save["edges_world"] = ed[ok]
    save["margin_m"] = 0.5
    p = dst.with_suffix(".npz")
    np.savez_compressed(p, **save)
    plot(p, tag, prior)
    return dict(
        artifact=tag,
        prior=prior,
        file=dst.name,
        replicate=seed,
        native0=r["native0"],
        body0=r["body0"],
        source=m,
        has_e01=int("e01" in files),
    )


if __name__ == "__main__":
    OUT.mkdir()
    tasks = []
    for r in rows(OUT.parent / "tables/main.csv") + rows(
        OUT.parent / "tables/extra.csv"
    ):
        st = int(r["step"])
        if (
            r["name"] == "B-S2-110"
            or (r["label"] == "B-S5" and (st in (19, 22) or 30 <= st <= 53))
            or (r["label"] == "C-S5" and st in (18, 21, 42, 43, 44, 45, 53))
        ):
            tasks.append((r, ""))
        if r["label"] == "B-S5" and "PREV" in os.environ:
            i = int(r["replicate"])
            if (st, i) == (46, 0):
                tasks.append((r, "ablation"))
            if (st, i) in ((46, 1), (46, 2), (44, 4)):
                tasks.append((r, "stress"))
            if st == 41:
                tasks.append((r, "probe25"))
    with ProcessPoolExecutor(max_workers=int(sys.argv[1])) as pool:
        table(OUT / "index.csv", list(pool.map(case, tasks)))
    print("cases", len(tasks))
