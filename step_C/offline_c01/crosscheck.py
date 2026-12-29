"""Independent full-window mask, permutation and direct cell checks."""

import sys
from scipy.spatial import cKDTree
from common import *
from guard import verify_lock
from scoring import score, choose
from dynamics import Initial, evaluate
from progress_score import freeze
from grid import environment, map_info, evaluate_grid, sh
from prepare import route_progress

SEED = 20261226


def direct(g, line=False):
    # Separate GEOS enumeration, using explicit cell polygons for a thin line.
    b = (np.array(g.bounds).reshape(2, 2) - LOW) / RES
    a = np.maximum(0, np.floor(b[0]).astype(int) - 1)
    c = np.minimum([1280, 640], np.ceil(b[1]).astype(int) + 1)
    cells = np.mgrid[a[0] : c[0], a[1] : c[1]].reshape(2, -1).T
    xy = LOW + cells * RES
    hits = (
        sh.intersects(g, sh.box(*xy.T, *(xy + RES).T))
        if line
        else sh.intersects_xy(g, *(xy + RES * 0.5).T)
    )
    return cells[hits]


def disk():
    off = np.mgrid[-2:3, -2:3].reshape(2, -1).T
    return off[np.sum(off**2, axis=1) <= 4]


def raw_safety(ego, targets, limit):
    if not targets:
        return limit, 0, 0, True
    cloud = np.vstack(targets)
    if not len(cloud):
        return np.nan, 0, 0, False
    dist = cKDTree(cloud).query(ego)[0].min() * RES
    car = set(map(tuple, ego))
    raw = set(map(tuple, cloud))
    halo = (cloud[:, None] + disk()).reshape(-1, 2)
    safe = set(map(tuple, halo))
    return (
        min(dist, limit),
        int(not car.isdisjoint(raw)),
        int(not car.isdisjoint(safe)),
        bool(dist > limit),
    )


def direct_check(g, k, j, ref):
    # j is the 0-based time column. Enumerate every compatible recorded target,
    # including those excluded by the production spatial index.
    i = k * 64 + j
    poly = sh.Polygon(g["ego"][i])
    ego = direct(poly)
    o = bool(g["covered"][j] and g["good"][j])
    road_ok = g["support"][i]
    outs = {}
    pts = []
    z_hit = 0
    for ix in np.flatnonzero(g["t"] == j):
        if abs(g["world"][i, 2] - g["actor_z"][ix]) > (g["vehicle_height"] + g["height"][ix]) / 2:
            z_hit += 1
            continue
        b = sh.Polygon(g["body"][ix])
        if poly.distance(b) <= 10.5:
            pts.append(direct(b))
    obj = raw_safety(ego, pts, 10) if o else (np.nan, 0, 0, False)
    lines = sh.linestrings(g["edge"])
    rails = []
    for ix in np.flatnonzero(sh.dwithin(lines, poly, 2.5)):
        a, b = g["edge_world"][ix]
        w = sh.LineString([a[:2], b[:2]])
        s = w.project(sh.Point(g["world"][i, :2]), normalized=True)
        if abs(a[2] + s * (b[2] - a[2]) - g["world"][i, 2]) <= 3:
            rails.append(direct(lines[ix], True))
    road = raw_safety(ego, rails, 2) if road_ok else (np.nan, 0, 0, False)
    for name, values in [("obs", obj), ("road", road)]:
        d, raw, safe, cap = values
        v = ref[name][k, j]
        check(
            np.isclose(d, v, atol=1e-10, rtol=0, equal_nan=True)
            and raw == (v == 0)
            and safe == (v <= 0.5)
            and cap == ref[name + "_cap"][k, j],
            ("direct", name, k, j, d, v),
        )
        outs.update(
            {
                name + "_m": d,
                name + "_raw": raw,
                name + "_halo": safe,
                name + "_valid": int(np.isfinite(d)),
                name + "_cap": int(cap),
            }
        )
    return outs | dict(different_height_skipped=z_hit, ego_cells=len(ego))


def masked_slice(d, i):
    # A single origin, no later ego, executed labels, GT, selection tables or telemetry.
    z = {
        k: d[k]
        for k in [
            "dims",
            "offset",
            "edge",
            "edge_id",
            "split",
            "lane",
            "lsplit",
            "sizes",
            "extent",
            "channel",
        ]
        if k in d
    }
    for key in ["centers", "rig", "poses"]:
        z[key] = d[key][i : i + 1].copy()
    for key in ["valid", "actors"]:
        z[key] = d[key][i : i + 65].copy()
    return z


def controls(n):
    rng = np.random.default_rng(SEED)
    ix = sorted(rng.choice(n, size=8, replace=False))
    return {i: [(int(rng.integers(6)), int(rng.integers(64)))] for i in ix}


def permutation(d, poses, state, obs, road, ctx, orig, edge, win, rng):
    ix = rng.permutation(6)
    nxt = score(poses[ix], state, obs[ix], road[ix], freeze([ctx.advances_m[j] for j in ix]))
    selected = ix[choose(nxt, int(np.flatnonzero(ix == edge)[0]))]
    check(np.array_equal(orig.s[ix], nxt.s) and np.array_equal(orig.q[ix], nxt.q), "permuted scores")
    same = (orig.s == orig.s[win]) & (orig.q == orig.q[win])
    if same.sum() == 1 or same[edge]:
        check(win == selected, "non-tie")
    return int(same.sum() > 1), int(win != selected)


def check_all():
    verify_lock()
    layers = load(CACHE / "layers.npz")
    inp = load(OUT / "inputs.npz")
    dec = list(rows(OUT / "replay/decisions.csv"))
    cand = list(rows(OUT / "replay/candidates.csv"))
    rng = np.random.default_rng(SEED)
    stats = dict(
        rebuilt=0,
        masked_scored=0,
        masked_tails=0,
        permutations=0,
        ties_SQ=0,
        tie_reorders=0,
        physical_line_zeros=0,
        physical_score_changed=0,
        physical_winner_changed=0,
        actuator_missing_changes=0,
        handover_changes=0,
        progress_masked_changes=0,
    )
    special = {"S2": 5, "S4": 6, "S5": 44, "S1c": 0}
    direct_rows = []
    tests = []
    chosen = set()
    cur = None
    for ix, z in enumerate(dec):
        r = z["run"]
        i = int(z["step"])
        if cur != r:
            cur = r
            d = load(CACHE / (r + ".npz"))
            mp = map_info(d)
            sel = controls(len(d["ts"]))
        # Masked input check. Only the six SDK forecasts and t0 state + environment survive.
        safe = masked_slice(d, i)
        g = environment(safe, 0, mp)
        b, _ = evaluate_grid(g)
        for k in ["obs", "road", "om", "rm", "obs_cap", "road_cap"]:
            check(np.array_equal(b[k], layers[k][ix], equal_nan=True), "future ego exclusion " + k)
        stats["rebuilt"] += 1
        poses = safe["poses"][0]
        ctx = route_progress(d["route"][i], safe["offset"], safe["centers"][0])
        state = Initial(*d["control"][i])
        obs, road = b["obs"], b["road"]
        edge = int(z["edge_idx"])
        win = None
        if np.isfinite(obs).all() and np.isfinite(road).all():
            orig = score(poses, state, obs, road, ctx)
            win = choose(orig, edge)
            check(
                str(win) == z["winner"]
                and np.array_equal(orig.s, [float(c["S"]) for c in cand[6 * ix : 6 * ix + 6]]),
                "masked result",
            )
            stats["masked_scored"] += 1
            ties, diff = permutation(d, poses, state, obs, road, ctx, orig, edge, win, rng)
            stats["permutations"] += 1
            stats["ties_SQ"] += ties
            stats["tie_reorders"] += diff
            # A physical line crossing with no common pixel is labelled zero in
            # the continuous planning diagnostic. Check if the discrete scores differ.
            forced = (b["box_r"] == 0) & (road > 0)
            stats["physical_line_zeros"] += int(forced.sum())
            alt = score(poses, state, obs, np.where(forced, 0.0, road), ctx)
            stats["physical_score_changed"] += int((alt.s != orig.s).sum())
            stats["physical_winner_changed"] += int(choose(alt, edge) != win)
            masked = score(poses, Initial(state.speed), obs, road, ctx)
            alternative = choose(masked, edge)
            stats["actuator_missing_changes"] += int(win != alternative)
            stats["handover_changes"] += int(win != alternative and i == 0)
            missing = choose(score(poses, state, obs, road, freeze([None] * 6)), edge)
            stats["progress_masked_changes"] += int(missing != win)
            tests.append(
                keys(r, i, z["t0_us"])
                | dict(
                    locked=win,
                    no_future_ego=win,
                    score_diff=0,
                    permutation_tie=ties,
                    perm_changed=diff,
                    no_initial=alternative,
                    no_progress=missing,
                    contact_override=choose(alt, edge),
                )
            )
        else:
            check(not z["winner"] and z["scored"] == "0", "tail")
            stats["masked_tails"] += 1
        # Frozen sample plan, plus all timestamps for selected/original critical paths.
        cases = {(k, t): "random" for k, t in sel.get(i, [])}
        if special.get(r) == i or (r == "S4" and i == 40):
            for k in {edge, win}:
                for t in range(64):
                    cases[k, t] = "key"
        if i == len(d["ts"]) - 1:
            cases[0, 0] = "tail_valid"
            cases[0, 63] = "tail_unknown"
        if state.speed < 1 and "low" not in chosen:
            cases[0, 0] = "low"
            chosen.add("low")
        masks = {
            "4to10": (obs > 4) & (obs < 10),
            "half_obs": obs == 0.5,
            "half_road": road == 0.5,
            "cross_height": (b["box_o"] <= 2),
            "turn": np.abs(poses[:, :, 2]) > 1.0,
            "slow_segment": np.linalg.norm(np.diff(poses[:, :, :2], axis=1), axis=2) < 0.02,
        }
        if g["covered"].all() and np.any(g["height"]):
            dz = abs(g["world"][g["t"], 2] - g["actor_z"]) > (g["vehicle_height"] + g["height"]) / 2
            if dz.any() and "z" not in chosen:
                cases[0, int(g["t"][np.argmax(dz)])] = "z"
                chosen.add("z")
        if i < len(d["ts"]) - 1:
            presence = np.isfinite(d["actors"][i : i + 2, :, 0])
            for tname, change in [
                ("enter", ~presence[0] & presence[1]),
                ("leave", presence[0] & ~presence[1]),
            ]:
                if tname not in chosen and change.any():
                    cases[1 if tname == "enter" else 2, 0] = tname
                    chosen.add(tname)
        for name, mask in masks.items():
            if name not in chosen and mask.any():
                k, t = np.argwhere(mask)[0]
                cases[k, t] = name
                chosen.add(name)
        for (k, j), kind in cases.items():
            direct_rows.append(
                keys(r, i, z["t0_us"]) | dict(idx=k, tick=j + 1, kind=kind) | direct_check(g, k, j, b)
            )
    (OUT / "tests").mkdir(exist_ok=True)
    write(OUT / "tests/direct.csv", direct_rows)
    write(OUT / "tests/masked.csv", tests)
    stats["direct_rows"] = len(direct_rows)
    stats["direct_pairs"] = 2 * len(direct_rows)
    stats["seed"] = SEED
    put(CACHE / "crosscheck.json", stats)
    print(stats)


if __name__ == "__main__":
    check_all()
