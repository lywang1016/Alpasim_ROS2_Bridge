"""Fresh V-infinity on the archived ASL readback, after the choices were sealed."""

from guard import verify_lock
from common import *
import shapely as sh
import pickle, sys
from context_audit import footprints
from eval.scorers.candidate_trajectory import CandidateWorldScorer


def edge_index(vm, ids, xyz):
    best = np.inf
    which = -1
    for road in vm.get_road_edges_within(xyz, 10.0):
        pts = road.polyline.points[:, :3]
        p = pts[np.argmin(np.linalg.norm(pts[:, :2] - xyz[:2], axis=1))]
        dist = np.linalg.norm(p.astype(float) - xyz)
        if abs(float(p[2]) - xyz[2]) <= 3 and dist < best:
            best = dist
            which = ids[id(road)]
    check(which >= 0, "edge attribution")
    return which


def label(over, good):
    return "".join("H" if v.any() else ("C" if good else "?") for v in over)


def vectors(r):
    with (CACHE / "audit" / (r + ".pkl")).open("rb") as f:
        d = pickle.load(f)
    x = d["data"]
    n = len(x["a_idx"])
    vm = d["vm"]
    sc = CandidateWorldScorer.__new__(CandidateWorldScorer)
    sc._lane_polygons = {}
    sc._lane_unions = {}
    edge_numbers = {id(e): i for i, e in enumerate(vm.road_edges)}
    raw = load(CACHE / (r + ".npz"))
    check(
        np.array_equal(x["origin_us"], raw["ts"]) and np.array_equal(raw["valid"], d["valid"]),
        "new independent clocks",
    )
    check(np.allclose(x["rig"][:-1], raw["rig"][:, :3], rtol=0, atol=0.0002), "true pose")
    check(
        np.allclose(raw["poses"][..., :2], x["wire_rig"][..., :2], rtol=0, atol=0.001), "original poses"
    )
    check(np.array_equal(raw["dims"], d["case"]["ego_lwh_m"]), "true dimensions")
    trees = []
    for t, s in enumerate(d["targets"]):
        names = list(s)
        ok = np.isfinite(raw["actors"][t, :, 0])
        check(set(names) == {"O%03d" % (j + 1) for j in np.flatnonzero(ok)}, "presence")
        trees.append((names, list(s.values()), sh.STRtree([z.footprint for z in s.values()])))
    layers = []
    table = []
    events = []
    event = min(k for k in [d["first_hit"], d["first_off"], n] if k is not None)
    for i, edge in enumerate(x["a_idx"]):
        xyz = x["plans"][i, :, 1:].astype(float)
        q = x["plans_q"][i, :, 1:]
        plans = [
            b for pos, rot in zip(xyz, q) for b in footprints(x["grid_us"][i, 1:], pos, rot, d["box"])
        ]
        p = np.array([b.footprint for b in plans])
        pose = np.c_[xyz.reshape(-1, 3), Rotation.from_quat(q.reshape(-1, 4)).as_euler("ZYX")[:, 0]]
        off = sc._offroad(vm, pose, p)
        rid = np.full(384, -1, np.int32)
        for a in np.flatnonzero(off):
            rid[a] = edge_index(vm, edge_numbers, pose[a, :3])
        gap = np.full(384, np.nan)
        who = np.full(384, -1, np.int32)
        valid = np.zeros(64, bool)
        for j in range(min(n - i, 64)):
            names, vol, tr = trees[i + j + 1]
            valid[j] = d["valid"][i + j + 1]
            if not names:
                continue
            row = p[j::64]
            (u, _), dist = tr.query_nearest(row, return_distance=True, all_matches=False)
            gap[u * 64 + j] = dist
            ks, ts = tr.query(row, predicate="intersects")
            for k, t in zip(ks, ts):
                a = k * 64 + j
                if plans[a].intersects(vol[t]):
                    oid = int(names[t][1:]) - 1
                    if who[a] < 0 or who[a] > oid:
                        who[a] = oid
                    events.append(
                        dict(
                            **keys(r, i, raw["ts"][i]),
                            idx=k,
                            tick=j + 1,
                            target=names[t],
                            static=int(raw["static"][oid]),
                        )
                    )
        check(np.array_equal(valid, x["stored_world_mask"][i, 1:]), "temporal")
        hit = (who >= 0).reshape(6, 64)
        edge_hit = off.reshape(6, 64)
        full = bool(valid.all())
        z = hit.any(1) | edge_hit.any(1)
        group = (
            "partial"
            if not full
            else "all_conflict"
            if z.all()
            else "opportunity"
            if z[edge]
            else "keep"
        )
        before = int(d["first_hit"] is None or i < d["first_hit"])
        counts = keys(r, i, raw["ts"][i]) | dict(
            edge_idx=edge,
            complete=int(full),
            observed_ticks=int(valid.sum()),
            pre_contact=before,
            pre_event=int(i < event),
            repeat=int(r == "R1"),
            primary=int(r != "R1" and i < event and full),
            hist_v=label(hit, full),
            hist_road=label(edge_hit, True),
            hist_group=group,
            hist_joint_clear=ids(~z) if full else "",
        )
        table.append(counts)
        layers.append(
            dict(
                vobj=hit,
                vroad=edge_hit,
                vid=who.reshape(6, 64),
                veid=rid.reshape(6, 64),
                vgap=gap.reshape(6, 64),
            )
        )
    return table, layers, events


def verify():
    verify_lock()
    groups = {}
    blocks = {}
    events = []
    for r in RUNS:
        z, y, e = vectors(r)
        events.extend(e)
        groups.update({(a["run"], a["step"]): a for a in z})
        blocks.update({(a["run"], a["step"]): b for a, b in zip(z, y)})
        print(r, len(z), sum(a["primary"] for a in z), len(e), flush=True)
    original = list(rows(HAND / "audit_only/reference.csv"))
    prior = {(a["run"], int(a["step"])): a for a in original}
    checks = []
    arr = []
    for key in index():
        k = key["run"], int(key["step"])
        z = groups[k]
        old = prior[k]
        arr.append(blocks[k])
        diffs = [
            field
            for field in z
            if str(z[field]) != old[field] and (field != "hist_joint_clear" or z["complete"])
        ]
        checks.append(
            z
            | dict(
                old_progress_ok=old["old_progress_ok"],
                old_v=old["hist_v"],
                old_road=old["hist_road"],
                differences=words(diffs),
            )
        )
    write(OUT / "vector_check.csv", checks)
    write(OUT / "contact_objects.csv.gz", events)
    np.savez_compressed(CACHE / "vectors.npz", **{k: np.stack([a[k] for a in arr]) for k in arr[0]})
    mismatches = [z for z in checks if z["differences"] != "-"]
    print("mismatch", len(mismatches), mismatches[:1])
    check(len(prior) == len(checks) == 1056 and not mismatches, "vector label or group changed")


if __name__ == "__main__":
    verify()
