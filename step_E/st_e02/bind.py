"""Outer provenance and original six-choice replay. Only the stripped feed is exported."""

import json
import os
import sys
from pathlib import Path
from time import perf_counter

import dynamics
import grid
import numpy as np
import scoring

from step_B.cv_b01.cv import Box, Frame, History
from step_C.online_c02.bridge import C01Adapter
from step_C.online_c02.clock import Clock
from step_C.online_c02.navigation import route_progress
from step_C.online_c02.world import RearAxle, Scope, Snapshot

from ..stomp_e01.replay import check, rows, table, verify
from ..stomp_r2.prepare import sha


def load(f):
    with np.load(f, allow_pickle=False) as a:
        return dict(a)


def frame(scope, z):
    return Frame(
        scope,
        int(z["t_us"]),
        tuple(
            Box(str(k), p, s, int(c))
            for k, p, s, c in zip(
                z["keys"], z["poses"], z["sizes"], z["channels"], strict=True
            )
        ),
    )


def forecast(hist, now, d):
    f = hist.forecast(now)
    q = f.snapshot
    check(f.frames_available == 21, "history")
    for k, v in dict(
        keys=np.array(q.keys),
        sizes=q.sizes,
        ch=q.channels,
        poses=q.poses,
        vel=f.velocity_xy,
        counts=f.observations,
        times=q.times,
    ).items():
        np.testing.assert_array_equal(v, d[k], err_msg=k)
    return q


def bind(branch):
    v, root, kit, batch, cache, sv = [
        Path(os.environ[k]) for k in ("V", "Z", "K", "BP", "F", "S")
    ]
    group = {"E": "C", "D": "B"}[branch]
    dest = v / "feed" / branch
    dest.mkdir(parents=True)
    ctable = {(r["session"], r["step"]): r for r in rows(batch / "return/choices.csv")}
    stable = {
        (r["session"], r["step"], r["k"]): r for r in rows(batch / "return/scores.csv")
    }
    parents = rows(kit / "scope.csv")
    expected = {r["artifact"]: r for r in parents + rows(kit / "scope_s5_extra.csv")}
    ids = {(r["session"], r["step"]): r for r in parents}
    roster = {r["name"]: r for r in rows(root / "roster.csv")}
    inputs = {(r["session"], r["step"]): r for r in rows(root / "input/inputs.csv")}
    results = []
    log = []
    jobs = []
    mods = []
    for session in rows(root / "input/sessions.csv"):
        label = session["label"]
        if not label.startswith(group + "-"):
            continue
        scene = label[2:]
        job = Path(session["job"])
        live = job / "live"
        header = json.loads((live / "start.json").read_text())
        scope = Scope(**header["scope"])
        check(scope.session == session["session"] and header["mode"] == group, session)
        for mod in ("dynamics.py", "scoring.py", "progress_score.py"):
            found = list((job / "extension").rglob(mod))
            check(len(found) == 1 and sha(found[0]) == sha(sv / mod), str(found))
            mods.append(dict(label=label, file=found[0], sha256=sha(found[0])))
        first, last = map(int, [session["first"], session["last"]])
        clock = Clock(first, last, last + 6400000)
        src = cache / "cache" / (scene + ".npz")
        verify(src, session["map_sha"])
        with np.load(src) as ar:
            static = {
                k: ar[k] for k in ["edge", "split", "lane", "extent", "dims", "offset"]
            }
            if branch == "E":
                actors, sizes, ch, valid, ts = [
                    ar[k] for k in ["actors", "sizes", "channel", "valid", "ts"]
                ]
                keys = tuple(a["key"] for a in header["actors"])
                check(
                    len(keys) == len(sizes)
                    and len(set(keys)) == len(keys)
                    and "EGO" not in keys,
                    "non ego",
                )
        np.savez(dest / (scene + ".npz"), **static)
        adapter = C01Adapter(
            scope,
            grid,
            dynamics.sdk_to_rig,
            **{k: static[k] for k in ("edge", "split", "lane", "extent")},
            vehicle_size=static["dims"],
            rig_to_box=np.r_[static["offset"], 0, 0, 0, 1],
            road_source="road_edge_proxy",
        )
        if branch == "D":
            hist = History(scope, clock)
            obslog = {
                r["step"]: r
                for r in map(
                    json.loads, (live / "observations.jsonl").read_text().splitlines()
                )
            }
        controllers = {
            r["timestamp_us"]: r
            for r in rows(next(job.glob("native/controller/alpasim_controller_*.csv")))
        }
        for step in range(-20 if branch == "D" else 0, clock.intervals):
            if branch == "D":
                obs = live / f"frame_{step:03}.npz"
                verify(obs, obslog[step]["sha256"])
                fr = frame(scope, load(obs))
                check(fr.t_us == first + step * 100000, "prefix clock")
                hist.observe(fr)
                if step < 0:
                    continue
            key = (scope.session, str(step))
            r = inputs[key]
            ref = ids[key]
            name = ref["name"]
            c = ctable[key]
            t = int(r["t0_us"])
            check(
                t == first + step * 100000
                and t + 6400000 == int(c["last"])
                and int(c["first"]) == t + 100000,
                "clock",
            )
            for field in ["label", "t0_us", "sha256", "session", "step"]:
                check(c[field] == ref[field] == r[field], name + field)
            check(r["k"] == ref["sent"] == c["winner"] == c["sent"], name)
            check(
                r["obs_sha"]
                == ref["obs_sha"]
                == (session["map_sha"] if branch == "E" else obslog[step]["sha256"]),
                "observation",
            )
            path = Path(r["choice"])
            verify(path, r["sha256"])
            d = load(path)
            snapfile = root / "snapshots" / (name + ".npz")
            verify(snapfile, ref["snapshot_sha"])
            z = load(snapfile)
            check(roster[name]["source"] == ref["snapshot_sha"], "roster")
            sent = int(r["k"])
            for x, y in [
                (d["rig"], z["rig"]),
                (d["sdk_xyz"][sent], z["xyz"]),
                (d["sdk_rot"][sent], z["rot"]),
                (d["control"], [float(c[k]) for k in ("v0", "delta0", "a0")]),
                (
                    d["control"][1:],
                    [
                        float(controllers[str(t)][k])
                        for k in ("front_steering_angle", "acceleration")
                    ],
                ),
            ]:
                np.testing.assert_array_equal(x, y)
            now = RearAxle(scope, t, d["rig"])
            begin = perf_counter()
            if branch == "E":
                check(
                    ts[step] == t
                    and valid[step : step + 65].all()
                    and len(valid[step : step + 65]) == 65,
                    "E traffic coverage",
                )
                snap = Snapshot(
                    now,
                    np.array(list(clock.ticks(t))),
                    keys,
                    actors[step + 1 : step + 65],
                    sizes,
                    ch,
                )
                start = actors[step]
            else:
                snap = forecast(hist, now, d)
                start = np.array([x.pose for x in fr.boxes]).reshape(-1, 7)
            env_ms = 1000 * (perf_counter() - begin)
            query = adapter.query(
                snap, scope=scope, t_us=t, xyz=d["sdk_xyz"], rot=d["sdk_rot"]
            )
            check(query["known"], name)
            layers = query["layers"]
            for k in ("obs", "road", "om", "rm"):
                np.testing.assert_array_equal(d[k], layers[k], err_msg=name + " " + k)
            ctx = route_progress(d["route"], adapter.offset, query["centers"])
            check(ctx.available == (ref["progress_ok"] == "True"), name + " prog")
            if ctx.available:
                check(abs(ctx.reference_m - float(ref["p_ref"])) < 1e-7, "reference")
            scores = scoring.score(
                query["poses"],
                dynamics.Initial(*d["control"]),
                layers["obs"],
                layers["road"],
                ctx,
            )
            winner = scoring.choose(scores, int(c["edge"]))
            check(winner == sent, name + " winner")
            diffs = []
            for j in range(6):
                old = stable[(*key, str(j))]
                raw = dict(
                    S=scores.s[j],
                    Q=scores.q[j],
                    F=bool(scores.dynamics.feasible[j]),
                    V=scores.dynamics.violation[j],
                    safety=scores.safety[j],
                    progress=scores.progress_term[j],
                    comfort=scores.dynamics.comfort[j],
                    first_c=scores.first_collision_tick[j],
                    first_r=scores.first_road_tick[j],
                )
                errors = []
                for k, x in raw.items():
                    refval = old[k] == "True" if k == "F" else float(old[k])
                    errors.extend([abs(float(x) - float(y)) for y in (refval, d[k][j])])
                check(max(errors) <= 1e-7 and int(old["win"]) == int(winner == j), name)
                diffs.extend(errors)
                results.append(
                    dict(
                        name=name,
                        k=j,
                        chosen=int(j == winner),
                        **raw,
                        progress_ok=int(ctx.available),
                        advance=ctx.advances_m[j],
                        max_error=max(errors),
                        first_raw=int((layers["obs"][j] == 0).any()),
                    )
                )
            # No historical score, winner table, actor lifetime or future ego in this file.
            out = dest / (name + ".npz")
            np.savez_compressed(
                out,
                t0=t,
                sent=sent,
                rig=d["rig"],
                xyz=d["sdk_xyz"],
                rot=d["sdk_rot"],
                route=d["route"],
                state=d["control"],
                times=snap.times,
                keys=np.asarray(snap.keys),
                sizes=snap.sizes,
                actors=snap.poses,
                now=start,
                channels=snap.channels,
            )
            log.append(
                dict(
                    name=name,
                    session=scope.session,
                    step=step,
                    t0=t,
                    last=snap.times[-1],
                    n=len(snap.keys),
                    progress_ok=int(ctx.available),
                    winner=winner,
                    max_error=max(diffs),
                    choice_sha=r["sha256"],
                    obs_sha=r["obs_sha"],
                    feed_sha=sha(out),
                    env_ms=env_ms,
                )
            )
        print(label, len(log), flush=True)
    for mode in ("main", "extra"):
        for r in rows(root / mode / "runs.csv"):
            if r["label"][0] != group:
                continue
            ref = expected[r["artifact"]]
            check(
                all(ref[k] == r[k] for k in ref.keys() & r.keys())
                and r["config_id"] == "e0c144182eed3e95",
                r["artifact"],
            )
            f = root / mode / "paths" / (r["artifact"] + ".npz")
            verify(f, r["path_sha"])
            (dest / "geom").mkdir(exist_ok=True)
            with np.load(f) as g:
                np.savez(
                    dest / "geom" / f.name,
                    **{n: g[n] for n in "s u at rear yaw kappa offset".split()},
                )
            jobs.append(
                {
                    k: r[k]
                    for k in "name artifact replicate path_sha seed near c".split()
                }
            )
    check(
        len(results) == 3360
        and len(jobs) == 1008
        and sum(x["progress_ok"] for x in log) == (378 if branch == "E" else 384),
        "coverage",
    )
    table(dest / "paths.csv", jobs)
    for key, data in [("scores", results), ("bindings", log), ("versions", mods)]:
        table(v / (branch + "_" + key + ".csv"), data)
    print("PASS", len(results), len(jobs), max(x["max_error"] for x in results))


if __name__ == "__main__":
    bind(sys.argv[1])
