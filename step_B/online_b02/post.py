"""Post-seal official evaluation, full-window contacts and per-ID risk diagnostics."""

import sys
from collections import defaultdict

import grid
import numpy as np
from dynamics import sdk_to_rig

from step_B.cv_b01.checks.replay import visibility
from step_C.online_c02.bridge import candidate_geometry
from step_C.online_c02.contacts import measure
from step_C.online_c02.datasets import X, peak_stats, readback
from step_C.online_c02.evaluate import evaluate
from step_C.online_c02.geometry import run as geometry
from step_C.online_c02.local import (
    DT_US,
    P,
    get_source,
    load,
    meta_for,
    read,
    require,
    rows,
    save,
    write,
)
from step_C.online_c02.validate import job_for
from step_C.online_c02.world import RearAxle, Snapshot

from .readback import seal

FOCUS = {"S2": "15", "S4": "11", "S5": "110"}


def pair_hits(z, backend, keys, actors, sizes, channels, expected):
    """Re-evaluate all nearby pairs so ties cannot hide a second risky actor."""
    poses, centers = candidate_geometry(
        z["sdk_xyz"], z["sdk_rot"], backend.offset, sdk_to_rig
    )
    data = dict(
        actors=np.concatenate([np.full_like(actors[:1], np.nan), actors]),
        rig=z["rig"][None],
        valid=np.r_[False, np.ones(64, dtype=bool)],
        poses=poses[None],
        centers=centers[None],
        dims=backend.dims,
        offset=backend.offset,
        extent=backend.extent,
        sizes=sizes,
        channel=channels,
    )
    scene = grid.environment(data, 0, backend.mp)
    links = grid.links(scene)
    q, v = links["q"], links["v"]
    gap = grid.distances(
        scene["ego"], scene["body"], scene["edge"], np.c_[q, grid.M + v]
    )
    obs = np.full(grid.M, 10.0)
    np.minimum.at(obs, q, gap)
    np.testing.assert_allclose(obs.reshape(6, 64).min(1), expected, atol=1e-8, rtol=0)
    hits = defaultdict(lambda: np.zeros((6, 64), dtype=np.uint8))
    for j in np.flatnonzero(gap <= 0.5):
        key = keys[scene["j"][v[j]]]
        hits[key][q[j] // 64, q[j] % 64] = 2 if gap[j] == 0 else 1
    return hits


def first(x):
    indexes = np.flatnonzero(x)
    return int(indexes[0]) + 1 if indexes.size else 0


def diagnose(label):
    job = job_for(label)
    mode, r = label.split("-")
    clock, objects, vm, info = get_source(r)
    env = meta_for(job, clock, objects, vm, info)
    dest = X / "tables" / label
    records = rows(P / "reviews" / label / "recorded.csv")
    scores = rows(dest / "scores.csv")
    native = rows(dest / "diagnostics.csv")
    motion = rows(dest / "motion.csv")
    choices = rows(dest / "choices.csv")
    controls = rows(dest / "controls.csv")
    timing = read(dest / "summary.json")
    cost = timing["cost"]
    for name in ("observation", "observation_write", "evidence"):
        peak_stats(cost, name, [row[name + "_ms"] for row in choices[:-1]])
        cost["terminal_" + name + "_ms"] = float(choices[-1][name + "_ms"])
    cost["terminal_model_ms"] = float(choices[-1]["model_ms"])
    cost["terminal_actual_control"] = 0
    timing["clock"]["requested_seed"] = read(job / "request.json")["seed"]
    timing["clock"]["last_observed_us"] = clock.last
    timing["clock"]["forecast_until_us"] = clock.last + 64 * DT_US
    timing["clock"]["preheat_frames"] = 20
    save(dest / "summary.json", timing)
    targets = []
    node_rows = []
    previous = set(load(job / "live/frame_-01.npz")["keys"])
    seen = {
        key
        for h in range(-20, 0)
        for key in load(job / "live" / f"frame_{h:03d}.npz")["keys"]
    }
    for i, row in enumerate(choices):
        t = clock.first + DT_US * i
        z = load(job / "live" / f"choice_{i:03d}.npz")
        f = load(job / "live" / f"frame_{i:03d}.npz")
        keys = list(z["keys"])
        rig = RearAxle(env.scope, t, z["rig"])
        gt = env.world.snapshot(rig)
        local = gt.local(f["poses"][:, :3])
        fc = Snapshot(rig, z["times"], tuple(keys), z["poses"], z["sizes"], z["ch"])
        outside, excluded, entered = visibility(fc, f["poses"])
        sample = records[i * 6 : i * 6 + 6]
        b = pair_hits(
            z, env.backend, keys, z["poses"], z["sizes"], z["ch"], z["obs"].min(1)
        )
        c = pair_hits(
            z,
            env.backend,
            gt.keys,
            gt.poses,
            gt.sizes,
            gt.channels,
            [float(a["recorded_min"]) for a in sample],
        )
        for j, item in enumerate(sample):
            require(
                first(np.any([v[j] > 0 for v in b.values()], axis=0))
                == int(item["b_first"])
                and first(np.any([v[j] > 0 for v in c.values()], axis=0))
                == int(item["recorded_first"]),
                "per-pair first mismatch",
            )
        chosen = int(row["winner"])
        edge = int(row["edge"])
        actual = None if i == clock.intervals else int(row["sent"])
        event = motion[i]
        require(int(event["t0_us"]) == t, "motion")
        ids = set(b) | set(c) | set(event["contact_ids"].split("|")) - {"-"}
        if r in FOCUS:
            ids.add(FOCUS[r])
        for n in native[i * 6 : i * 6 + 6]:
            ids.update(set(n["actors"].split("|")) - {"-"})
        key = dict(
            group=mode,
            run=r,
            session=env.scope.session,
            step=i,
            t0_us=t,
            terminal=i == clock.intervals,
            edge=edge,
            winner=chosen,
            sent=actual,
        )
        node_rows.append(
            key
            | dict(
                current=len(keys),
                new=len(set(keys) - seen),
                new_keys="|".join(sorted(set(keys) - seen)) or "-",
                returned=len((set(keys) - previous) & seen),
                lost=len(previous - set(keys)),
                single=int((z["counts"] == 1).sum()),
                full=int((z["counts"] == 21).sum()),
                center_out=int(outside.sum()),
                box_out=int(excluded.sum()),
                enter=int((entered > 0).sum()),
                enter_keys="|".join(str(keys[k]) for k in np.flatnonzero(entered))
                or "-",
                enter_ticks="|".join(str(tick) for tick in entered if tick) or "-",
                predicted_clear=sum(
                    not int(s["first_c"]) and not int(s["first_r"])
                    for s in scores[i * 6 : i * 6 + 6]
                ),
                recorded_clear=sum(
                    not int(a["recorded_first"])
                    and not int(scores[i * 6 + j]["first_r"])
                    for j, a in enumerate(sample)
                ),
                native_clear=sum(
                    not int(v["native_collision"]) and not int(v["native_offroad"])
                    for v in native[i * 6 : i * 6 + 6]
                ),
            )
        )
        previous = set(keys)
        seen.update(previous)
        for actor in sorted(ids):
            here = actor in keys
            item = key | dict(
                actor=actor,
                focus=actor == FOCUS.get(r),
                current=here,
                contact=actor in event["contact_ids"].split("|"),
                vx=row["v0"],
                a0=row["a0"],
                ego_accel_next=controls[i]["acceleration"],
                offroad=event["offroad"],
                cv_hits=int(np.any(b[actor] > 0, axis=1).sum()),
                ref_hits=int(np.any(c[actor] > 0, axis=1).sum()),
                cv_earliest=first(np.any(b[actor] > 0, axis=0)),
                ref_earliest=first(np.any(c[actor] > 0, axis=0)),
                native_hits=sum(
                    actor in d["actors"].split("|") for d in native[i * 6 : i * 6 + 6]
                ),
            )
            if here:
                j = keys.index(actor)
                item.update(
                    history=z["counts"][j],
                    x=local[j, 0],
                    y=local[j, 1],
                    vx_world=z["vel"][j, 0],
                    vy_world=z["vel"][j, 1],
                )
                pos = gt.poses[:, gt.keys.index(actor)]
                for h in (10, 30, 64):
                    p = pos[h - 1, :2]
                    if np.isfinite(p).all():
                        item[f"xy_{h}_m"] = float(
                            np.linalg.norm(p - z["poses"][h - 1, j, :2])
                        )
                        item[f"forecast_x_{h}"] = gt.local(z["poses"][h - 1, j, :3])[0]
                        item[f"recorded_x_{h}"] = gt.local(pos[h - 1, :3])[0]
            for name, k in (("edge", edge), ("b", chosen)):
                for typ, source in (("cv", b), ("ref", c)):
                    flag = source[actor][k]
                    item[name + "_" + typ + "_tick"] = first(flag)
                    item[name + "_" + typ + "_raw_tick"] = first(flag == 2)
                item[name + "_native_hit"] = int(
                    actor in native[i * 6 + k]["actors"].split("|")
                )
            targets.append(item)
    write(
        dest / "targets.csv",
        targets,
        fields=None
        if targets
        else ["group", "run", "session", "step", "t0_us", "actor"],
    )
    write(dest / "visibility.csv", node_rows)
    print(label, "risk and object rows", len(targets))


def post(label):
    gate = read(P / "reviews" / label / "gate.json")
    require(gate["status"] == "PASS", "not sealed or verified")
    seal(job_for(label))
    evaluate(label)
    geometry(label)
    readback(label)
    measure(label)
    diagnose(label)


if __name__ == "__main__":
    for label in sys.argv[1:]:
        post(label)
