"""Additional offline review of planner-space intersample conflicts and S5 failures."""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.spatial.transform import Rotation

from .audit import (
    EXTRA,
    FINAL,
    MAPS,
    MODES,
    TIME,
    VEH,
    Axis,
    Clock,
    V,
    VectorCheck,
    at_native,
    preload,
    series,
)
from .export import check, map_for, read, write
from .traffic import intersample


def onewindow(folder):
    b = folder.parent.name
    doc = json.loads((folder / "record.json").read_text())
    art = folder.name
    z = read(V / "feed" / b[0] / (doc["input"]["name"] + ".npz"))
    plans = read(folder / "plans.npz")
    _, dims, off = map_for(V / "feed" / b[0] / (art.split("-")[1] + ".npz"))
    axes = {}
    reuse = {}
    records = []
    for mode in EXTRA if len(b) > 1 else MODES:
        item = doc["results"][mode]
        if not item:
            continue
        key = item["plan_hash"]
        y = series(plans, mode)
        if key not in reuse:
            n = (
                "P"
                if item["key"] == "P"
                else "Z"
                if item["key"].startswith("Z")
                else "G"
            )
            if n not in axes:
                c = json.loads(doc["input"]["c"]) if n == "G" else np.zeros(8)
                axes[n] = None if n == "P" else Axis(z, c, float(doc["input"]["near"]))
            _, mid = intersample(
                y,
                z,
                axes[n],
                Clock(y, z),
                np.concatenate([z["now"][None], z["actors"]]),
                z["sizes"],
                off,
                dims,
                z["keys"],
            )
            reuse[key] = mid
        records.append(
            dict(
                artifact=art,
                mode=mode,
                **reuse[key],
                body_tick=int(y["box_o"].min() <= 0),
                frame_only_warning=int(
                    reuse[key]["interpolated_hit"] and y["box_o"].min() > 0
                ),
                raw_grid=item["raw_c"],
            )
        )
    return records


def fresh(i):
    folder = FINAL / "D" / f"B-S5-{i:03d}-r8-s0"
    z = read(V / "feed/D" / f"B-S5-{i:03d}.npz")
    plans = read(folder / "plans.npz")
    mp, vm, sc, _ = MAPS["S5"]
    rig = Rotation.from_quat(z["rig"][3:])
    _, dims, off = map_for(V / "feed/D/S5.npz")
    vector = VectorCheck(mp, z["rig"], rig, dims)
    tt = np.linspace(0, 6.4, 6401)
    result = []
    for mode in ("P", "T"):
        y = series(plans, mode)
        if mode == "P":
            xyz = np.column_stack(
                [np.interp(tt, TIME, x) for x in np.vstack((np.zeros(3), y["x"])).T]
            )
            rv = Rotation.from_matrix(
                np.concatenate((np.eye(3)[None], y["r"]))
            ).as_rotvec()
            rot = Rotation.from_rotvec(
                np.column_stack([np.interp(tt, TIME, x) for x in rv.T])
            )
        else:
            p = json.loads((folder / "record.json").read_text())["input"]
            axis = Axis(z, json.loads(p["c"]), float(p["near"]))
            xyz, r, *_ = axis.pose(Clock(y, z).at(tt)[0])
            rot = Rotation.from_matrix(r)
        ctr = xyz + rot.apply(off)
        _, gap, _, mixed = vector.evaluate(ctr, rot.as_euler("ZYX")[:, 0])
        world = rig.apply(ctr) + z["rig"][:3]
        flag, _ = at_native(
            vm, sc, VEH["B-S5"], dict(world=world, q=(rig * rot).as_quat())
        )
        check(
            not mixed and (flag.any() == (mode == "P")) and not flag[0],
            "direct recheck",
        )
        for j, t in enumerate(tt):
            result.append(
                dict(
                    step=i,
                    mode=mode,
                    t=t,
                    native=int(flag[j]),
                    body_gap=gap[j],
                    body=int(gap[j] <= 0),
                )
            )
    return result


if __name__ == "__main__":
    check((FINAL / "SEALED").exists(), "unsealed")
    preload({"B-S5"})
    with ProcessPoolExecutor(2) as pool:
        write("S5_direct_1ms", [r for a in pool.map(fresh, [40, 41]) for r in a])
    jobs = [p for b in ("E", "D", "Ex", "Dx") for p in (FINAL / b).glob("*-r8-*")]
    with ProcessPoolExecutor(10) as pool:
        logs = [r for a in pool.map(onewindow, sorted(jobs)) for r in a]
    write("planning_interframe", logs)
    print(
        "fresh S5 PASS, planner interframe",
        len(logs),
        sum(r["frame_only_warning"] for r in logs),
    )
