"""Recompute C01 in the new adapter from actual native scene trajectories, then compare."""

from scipy.spatial.transform import Rotation

from .clock import OutsideWindow, ProtocolError
from .local import (
    RUNS,
    F,
    G,
    a_job,
    get_source,
    layout,
    load,
    meta_for,
    np,
    read,
    read_actors,
    require,
    rows,
    save,
    sha,
    write,
)
from .source import errors
from .world import RearAxle


def fork_probe(online, d, t):
    now = d["rig"][0].copy()
    ref = online.world.snapshot(RearAxle(online.scope, t, now))
    q = now.astype(float)
    q[:3] += [2.0, 1.0, 0.25]
    q[3:] = (Rotation.from_euler("ZYX", [0.19, 0.035, 0.021]) * Rotation.from_quat(q[3:])).as_quat()
    fork = online.world.snapshot(RearAxle(online.scope, t, q))
    require(np.array_equal(ref.poses, fork.poses, equal_nan=True), "fork world drift")
    pr = fork.projected_boxes()
    old = ref.projected_boxes()
    v = fork.poses[np.isfinite(fork.poses[..., 0])]
    alt = Rotation.from_quat(q[3:]).inv().apply(v[:, :3] - q[:3])
    e = np.linalg.norm(pr["center"] - alt, axis=1)
    shift = np.linalg.norm(pr["center"] - old["center"], axis=1)
    require(e.max() < 1e-8 and shift.max() > 1, "stale projection")
    return dict(
        objects=len(v),
        max_error_m=e.max(),
        max_shift_m=shift.max(),
        median_shift_m=np.median(shift),
        world_equal=1,
    )


def run():
    gdir = G / "history"
    gdir.mkdir(exist_ok=True)
    res = F / "result"
    base = F / "cache"
    for name, h in read(res / "lock.json")["files"].items():
        require(sha(res / name) == h, "seal")
    inp = load(res / "inputs.npz")
    dec = rows(res / "replay/decisions.csv")
    cand = rows(res / "replay/candidates.csv")
    old = load(base / "layers.npz")
    geom = []
    replay = []
    evidence = []
    forks = []
    branch = None
    for run in (*RUNS, "R1"):
        clock, objects, vm, info = get_source(run)
        job = a_job(run)
        meta = read(job / "binding.json")
        require(sha(layout(job / "native")["asl"]) == meta["asl_sha256"], "asl digest")
        online = meta_for(job, clock, objects, vm, info)
        d = load(base / (run + ".npz"))
        tracks, exists = read_actors(job, clock, online.world.keys)
        require(
            exists.all() and np.array_equal(tracks, d["actors"], equal_nan=True), "ASL cache identity"
        )
        x = online.world._series
        pos, rot = errors(x, tracks[1:])
        require(pos <= 0.001 and rot <= 0.001, "historical source")
        visible = np.isfinite(tracks[..., 0])
        active = np.isfinite(x[..., 0])
        source_ok = dict(
            info,
            session=online.scope.session,
            world_sha=online.signature,
            pos_m=pos,
            rot_rad=rot,
            frames=len(tracks),
            visible_boxes=int(active.sum()),
            births=int((~visible[:-1] & visible[1:]).sum()),
            exits=int((visible[:-1] & ~visible[1:]).sum()),
            static=sum(a["static"] for a in online.source.catalog),
            largest_source_spacing_us=max(a["max_spacing_us"] for a in online.source.catalog),
        )
        save(gdir / (run + ".json"), source_ok)
        evidence.append(source_ok)
        forks.append(dict(run=run, **fork_probe(online, d, clock.first)))
        if run == "S2":
            branch = RearAxle(online.scope, clock.first, d["rig"][0])
        if run == "R1":
            require(
                branch.t_us == clock.first and branch.scope.session != online.scope.session,
                "repeated session identity",
            )
            try:
                online.world.snapshot(branch)
            except ProtocolError:
                pass
            else:
                raise ValueError("leaked S2 snapshot")
        indexes = np.flatnonzero(inp["run"] == run)
        require(len(indexes) == clock.nodes + clock.tail, "clock length")
        entered = set()
        for i, k in enumerate(indexes):
            t = int(d["ts"][i])
            r = dec[k]
            key = dict(group="history", run=run, session=online.scope.session, step=i, t0_us=t)
            require(int(r["step"]) == i and int(r["t0_us"]) == t, "row")
            rig = RearAxle(online.scope, t, d["rig"][i])
            try:
                s = online.world.snapshot(rig)
            except OutsideWindow:
                require(r["scored"] == "0" and np.isnan(inp["obs"][k]).any(), "tail")
                replay.append(
                    key | dict(status="tail", available_frames=int(np.isfinite(inp["obs"][k, 0]).sum()))
                )
                continue
            p, a = errors(s.poses, tracks[i + 1 : i + 65])
            pick, sc, ctx, out = online.choose(
                s, d["xyz"][i], d["rot"][i], int(r["edge_idx"]), *d["control"][i], d["route"][i]
            )
            layers = out["layers"]
            prediction = cand[6 * k : 6 * k + 6]
            checks = compare(
                sc,
                layers,
                {f: old[f][k] for f in layers},
                {
                    f: np.array([float(z[f]) for z in prediction])
                    for f in ("S", "Q", "first_c", "first_r", "F", "V")
                },
            )
            check_row = key | dict(
                status="verified",
                available_frames=64,
                original=int(r["edge_idx"]),
                winner=pick,
                reference=int(r["winner"]),
                **checks,
            )
            replay.append(check_row)
            require(
                int(r["winner"]) == pick
                and checks["S_max"] < 1e-8
                and checks["Q_max"] < 1e-8
                and not checks["first_diff"]
                and not checks["mask_diff"]
                and not checks["raw_flips"]
                and not checks["halo_flips"]
                and checks["obs_max"] < 1e-9
                and checks["road_max"] < 1e-9,
                check_row,
            )
            pred = s.projected_boxes()
            box = pred["corners"]
            inside = ((box.min(1) < [240, 80]) & (box.max(1) >= [-80, -80])).all(1)
            init = tracks[i]
            on = np.flatnonzero(np.isfinite(init[:, 0]))
            outside = on[
                (np.abs(s.local(init[on, :3])[:, 1]) >= 80)
                | (s.local(init[on, :3])[:, 0] < -80)
                | (s.local(init[on, :3])[:, 0] >= 240)
            ]
            entered.update(np.intersect1d(pred["actor"][inside], outside).tolist())
            geom.append(
                key
                | dict(
                    query_frames=64,
                    asl_frames=64,
                    missing=0,
                    boxes=len(box),
                    max_pos_m=p,
                    max_rot_rad=a,
                    **out["meta"],
                )
            )
        forks[-1]["entered_from_outside_ids"] = len(entered)
        print(run, clock.nodes, clock.tail, pos, rot, len(entered), flush=True)
    require(
        sum(z["status"] == "verified" for z in replay) == 678 and len(replay) == 1056, "total coverage"
    )
    write(gdir / "geometry.csv", geom)
    write(gdir / "replay_check.csv", replay)
    write(gdir / "fork.csv", forks)
    write(gdir / "clock.csv", evidence)
    save(
        gdir / "PASS.json",
        {"n": len(replay), "scored": len(geom), "mismatch": 0, "other_session_rejected": True},
    )


def compare(sc, layers, old, expected):
    prior = ("obs", "road")
    return dict(
        obs_max=float(np.max(np.abs(layers["obs"] - old["obs"]))),
        road_max=float(np.max(np.abs(layers["road"] - old["road"]))),
        mask_diff=sum(int(np.sum(old[k] != layers[k])) for k in ["om", "rm", "obs_cap", "road_cap"]),
        raw_flips=sum(int(np.sum((old[k] == 0) != (layers[k] == 0))) for k in prior),
        halo_flips=sum(int(np.sum((old[k] <= 0.5) != (layers[k] <= 0.5))) for k in prior),
        S_max=float(np.max(np.abs(sc.s - expected["S"]))),
        Q_max=float(np.max(np.abs(sc.q - expected["Q"]))),
        first_diff=int(
            np.sum(sc.first_collision_tick != expected["first_c"])
            + np.sum(sc.first_road_tick != expected["first_r"])
        ),
        F_diff=int(np.sum(sc.dynamics.feasible != expected["F"])),
        V_max=float(np.max(np.abs(sc.dynamics.violation - expected["V"]))),
    )


if __name__ == "__main__":
    run()
