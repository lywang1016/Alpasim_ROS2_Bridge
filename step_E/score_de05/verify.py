"""Portable post-export audit. Only Python, NumPy and the returned evidence are needed."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from collections import defaultdict
import numpy as np

from dynamics import Initial, evaluate, sdk_to_rig
from independent import check, close, metrics, quality


def read(f):
    return json.loads(f.read_text())


def rows(f):
    with f.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def digest(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def number(f):
    return f == "True" if f in ("True", "False") else float(f)


def rank(a):
    return (float(a["S"]), float(a["Q"]))


def hash_plan(t, x, r):
    h = hashlib.sha256()
    for a, d in [(t, "<i8"), (x, "<f8"), (r, "<f8")]:
        h.update(np.ascontiguousarray(a, dtype=d).tobytes())
    return h.hexdigest()


def reference_geometry(native):
    """Compare all local request and controller poses, including t0. Quaternions are xyzw."""
    rotations=native["out_r"]
    u,_,vh=np.linalg.svd(rotations)
    check((np.linalg.det(u@vh)>0).all(),"proper rotation")
    expected=np.concatenate([np.tile(np.eye(3),(len(u),1,1,1)),u@vh],axis=1)
    pos=np.concatenate([np.zeros((len(u),1,3)),native["out_x"]],axis=1)
    for tag in ("req","mpc"):
        q=native[tag+"_q"].astype(float)
        x,y,z,w=np.moveaxis(q/np.linalg.norm(q,axis=2,keepdims=True),-1,0)
        rot=np.stack([1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),
                      2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),
                      2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)],axis=-1).reshape(expected.shape)
        angle=np.arccos(np.clip(((expected*rot).sum(axis=(2,3))-1)/2,-1,1))
        check(angle.max()<.001 and np.linalg.norm(pos-native[tag+"_x"],axis=2).max()<.001,tag+" 65 poses")


def verify_session(root):
    g = read(root / "gate.json")
    label = g["label"]
    group = label[0]
    pure = group in "BC"
    receipt = read(root / "export.json")
    check(
        g["status"] == "PASS"
        and label == root.name
        and g["seal"] == receipt["seal"] == digest(root / "evidence/sealed.json"),
        label,
    )
    for k, h in receipt["archive"].items():
        check(digest(root / k) == h, k)
    steps = rows(root / "pilot.csv")
    controls = rows(root / "delivery.csv")
    ds = rows(root / "decisions.csv")
    sdk = rows(root / "scores.csv")
    outcomes = rows(root / "outcome.csv")
    orig = read(root / "evidence/request.json")
    for file in ("live/start.json","setup/verified.json"):
        stamp=read(root/"evidence"/file)
        check(stamp["score_version"]=="S_v2_DE05" and stamp["group"]==group,"version")
    clock = orig["clock"]
    check(
        g["nodes"] == len(ds) == len(steps) == len(controls) + 1 == clock["nodes"],
        "counts",
    )
    check(len(sdk) == 6 * len(steps) and len(outcomes) == 1, "SDK")
    o = outcomes[0]
    check(
        o["session"] == g["session"]
        and int(o["evaluation_end_us"]) == clock["last"]
        and clock["last"]
        == min(
            clock["planned_last"],
            clock["first"]
            + ((clock["source_last"] - 6400000 - clock["first"]) // 100000) * 100000,
        )
        and abs(float(o["U_common"]) - float(o["native_at_cut"])) < 1.0e-9,
        "U clock",
    )
    events = rows(root / "events.csv")
    check(
        [int(e["ts"]) for e in events]
        == list(range(clock["first"], clock["last"] + 1, 100000)),
        "event clock",
    )
    cut = next(
        (
            i
            for i, e in enumerate(events)
            if float(e["collision_any"])
            or float(e["offroad"])
            or float(e["dist_to_gt_trajectory"]) >= 4
        ),
        len(events) - 1,
    )
    check(
        int(events[cut]["ts"]) == int(o["score_end_us"])
        and all((i <= cut) == bool(int(e["in_score"])) for i, e in enumerate(events)),
        "score prefix",
    )
    for name in ("collision_any", "offroad", "fault"):
        check(
            sum(float(e[name]) for e in events) == float(o[name + "_frames"]),
            "raw event counts",
        )
    blocked = any(
        float(e["collision_front"])
        or float(e["collision_lateral"])
        or float(e["offroad"])
        or float(e["left_corridor_laterally"])
        for e in events[: cut + 1]
    )
    u = (
        1.0
        if float(events[cut]["gt_dist_traveled_m"]) < 5
        else np.clip(float(events[cut]["progress_rel_to_total"]) / 0.8, 0.0, 1.0)
    )
    close(0.0 if blocked else u, float(o["U_common"]), "official U", 1.0e-9)
    trace = rows(root / "trace_index.csv")
    indices = defaultdict(list)
    for j, r in enumerate(trace):
        check(int(r["row"]) == j and r["label"] == label, "trace index")
        indices[int(r["step"])].append(j)
    with np.load(root / "traces.npz", allow_pickle=False) as z:
        data = dict(z)
    check(
        len(trace) == receipt["rows"]
        and all(v.shape == (len(trace), 64) for v in data.values()),
        "trace shape",
    )
    check(
        np.array_equal(data["obs"] <= 0.5, data["hit_c"])
        and np.array_equal((data["road"]<=.5)&(data["rm"]==0), data["hit_r_grid"])
        and np.array_equal((data["box_r"]<=.5)&(data["rm"]==0), data["hit_r_geom"])
        and np.array_equal(data["hit_r_geom"],data["hit_r"]),
        "hit traces",
    )
    check(np.isfinite(data["box_r"][data["rm"]==0]).all(),"valid road")
    known = ~np.any((data["om"] != 0) | (data["rm"] != 0), axis=1)
    ok = np.array([r["ranked"] == "1" for r in trace])
    check(
        (~ok | known).all()
        and np.array_equal(known, [r["known"] == "1" for r in trace]),
        "unknown",
    )
    valid = [r for r in trace if r["ranked"] == "1"]

    def col(k):
        return np.array([number(r[k]) for r in valid])

    selected = {k: v[ok] for k, v in data.items()}
    q = col("Q")
    terms = metrics(selected, q)
    for k, x in terms.items():
        close(x, col(k), k, 1.0e-9)
    close(col("duration_r_s"),.1*terms["ticks_r"],"duration")
    close(col("min_box_r"),selected["box_r"].min(1),"min gap")
    six = np.array([r["key"] == "SDK" for r in valid])
    check(int(six.sum()) == len(sdk), "ordered SDK")
    violation = np.asarray([float(z["V"]) if z["key"] != "SDK" else 0.0 for z in valid])
    violation[six] = [float(z["V"]) for z in sdk]
    close(
        quality(selected, col("F"), violation, col("progress"), col("comfort")),
        q,
        "Q",
        1.0e-9,
    )
    if (~six).any():
        peak_fields = [k for k in valid[0] if k.startswith("peak_") and k not in ("peak_r_m","peak_c_m")]
        ratio = np.array([[float(r[k]) for k in peak_fields] for r in valid if r["key"]!="SDK"])
        check(ratio.shape[1] >= 8, "constraint peaks")
        v = np.maximum(0.,ratio.max(1)-1)
        v[v<=1.e-9] = 0.
        close(violation[~six],v,"hard constraint excess")
        close(col("F")[~six],v==0,"F derived from constraints")
    with np.load(root / "native.npz", allow_pickle=False) as stream:
        native = dict(stream)
    with np.load(root / "proposals.npz", allow_pickle=False) as stream:
        proposals = dict(stream)
    reference_geometry(native)
    maxd = 0.0
    for i, (a, d) in enumerate(zip(steps, ds, strict=True)):
        t = clock["first"] + i * 100000
        term = i == len(steps) - 1
        check(
            t == int(a["t0_us"])
            and a["session"] == g["session"]
            and int(a["step"]) == i
            and int(a["future_end_us"]) == t + 6400000 <= clock["source_last"]
            and int(a["input_end_us"]) == (t if group in "BD" else t + 6400000)
            and int(a["terminal"]) == term
            and int(a["issued"]) == int(not term),
            "session/clock",
        )
        ix = indices[i]
        six = [trace[k] for k in ix[:6]]
        check(len(six) == 6 and [int(m["index"]) for m in six] == list(range(6)), "six")
        for k in ("S","Q","F","first_c","first_r"):
            close(proposals[k][i], [number(z[k]) for z in six], k)
        for j,z in enumerate(six):
            check(hash_plan(proposals["t"][i],proposals["x"][i,j],proposals["r"][i,j])==z["plan_hash"],"SDK hash")
        init=Initial(*proposals["control"][i])
        dyn=evaluate(sdk_to_rig(proposals["x"][i],proposals["r"][i]),init)
        close(dyn.feasible,proposals["F"][i],"SDK F")
        close(dyn.violation,[float(m["V"]) for m in six],"SDK violation")
        close(dyn.comfort,[float(m["comfort"]) for m in six],"SDK comfort")
        edge = int(a["edge_idx"])
        p = max(
            range(6),
            key=lambda j: (int(number(six[j]["F"])), *rank(six[j]), j == edge, -j),
        )
        n = sum(int(number(m["F"])) for m in six)
        check(
            p == int(a["parent_idx"])
            and n == int(a["feasible"])
            and int(a["all_infeasible"]) == (n == 0),
            "ranking",
        )
        check(int(a["repair_only"]) == (not (pure or term or n)), "repair")
        check(
            np.array_equal(proposals["t"][i], t + np.arange(1, 65) * 100000),
            "time origin",
        )
        if term:
            check(
                len(ix) == 6
                and int(a["st_calls"]) == int(a["stomp_calls"]) == 0
                and a["out_hash"] == "NA",
                "terminal",
            )
            continue
        wire = controls[i]
        parent = hash_plan(
            proposals["t"][i], proposals["x"][i, p], proposals["r"][i, p]
        )
        check(parent == a["p_hash"], "parent hash")
        if pure:
            check(
                len(ix) == 6
                and a["out_hash"] == parent
                and a["branch"] == "PURE"
                and int(a["stomp_calls"]) == int(a["st_calls"]) == 0
                and int(a["out_F"]) == (n > 0),
                "pure",
            )
        else:
            on = (
                int(a["first_r"]) > 0
                or float(a["t0_gap_m"]) <= 0
                or int(a["road_ok"]) == 0
                or not n
            )
            check(
                int(a["stomp_calls"]) == int(on)
                and a["branch"] == ("T" if on else "ZT")
                and (int(a["st_calls"]) == 1 or a["fit_rejected"] == "1"),
                "gate",
            )
            pool = [trace[j] for j in ix[6:] if trace[j]["ranked"] == "1"]
            first = trace[int(d["p_row"])]
            check(
                first["key"] == "P"
                and first["plan_hash"] == parent
                and len(pool) == int(a["plans_checked"]),
                "P",
            )
            for m in pool:
                eligible = all(
                    int(m[k]) for k in ["F", "monotone", "road_ok", "in_bounds"]
                ) and (int(first["raw_c"]) or not int(m["raw_c"]))
                check(bool(eligible) == bool(int(m["eligible"])), "eligible")
            for k in ("obs", "road", "box_o", "box_r"):
                close(data[k][ix[p]], data[k][int(d["p_row"])], k)
            opt = max(
                (m for m in pool if m["eligible"] == "1" and m["key"] != "P"),
                key=rank,
                default=None,
            )
            if opt is None:
                check(a["option_method"] == "NONE", "optimizer absent")
            else:
                close(
                    rank(opt),
                    [float(a["option_s"]), float(a["option_q"])],
                    "branch winner",
                )
            keep = int(first["eligible"]) and (not opt or rank(first) >= rank(opt))
            out = trace[int(d["out_row"])]
            check(
                (out["key"] == "P") == bool(keep)
                and out["plan_hash"] == a["out_hash"]
                and out["eligible"] == "1"
                and out["F"] == "1"
                and rank(out) == rank(first if keep else opt),
                "acceptance",
            )
        check(
            hash_plan(proposals["t"][i], native["out_x"][i], native["out_r"][i])
            == a["out_hash"],
            "OUT digest",
        )
        check(
            wire["out_wire"] == wire["request_wire"]
            and all(int(wire[z]) for z in ["out_mpc", "request_exact", "exact_mpc"]),
            "actual wire",
        )
        for name in ["t", "req_t", "mpc_t"]:
            check(
                np.array_equal(native[name][i], t + np.arange(65) * 100000), "MPC time"
            )
        check(int(a["next_t_us"]) == t + 100000, "next")
        delta = float(
            np.linalg.norm(native["out_x"][i] - native["mpc_x"][i, 1:], axis=1).max()
        )
        check(delta < 0.001 and float(a["max_rot_rad"]) < 0.001, "delivery")
        maxd = max(maxd, delta)
    print(
        label, "PASS", len(steps), len(controls), len(trace), round(maxd, 9), flush=True
    )
    return g, orig


def check_ledger(base, folder, row):
    label=row["label"]
    mode="D" if label[0] in "BD" else "E"
    cfg=read(folder/"evidence/setup/verified.json")
    expected=read(base/"evidence"/f"container_{mode}.json")
    check(cfg["extension"]==expected["bundle"],"binary and code manifest")
    for rel,h in expected["bundle"].items():
        if not rel.endswith(".so"):
            check(digest(base/"code/active"/mode/rel)==h,rel)
    for mark in ("start","complete"):
        live=read(folder/"evidence/live"/(mark+".json"))
        check(live["origins"]==expected["paths"] and len(live["libraries"])==3,"loaded tree")
    path=base/"evidence/rpc"/label
    (rpc,)=path.glob("controller_rpc-*.jsonl")
    events=[json.loads(s) for s in rpc.read_text().splitlines()]
    check(not any(v["timeout"] or v["error"] for v in events),"transport")
    failed={v["t0_us"] for v in events if v["fallback"]}
    done=[json.loads(s) for s in (folder/"evidence/live/done.jsonl").read_text().splitlines()]
    log=[r for r in rows(base/"tables/mpc_failures.csv") if r["label"]==label]
    check(failed=={int(r["t0_us"]) for r in log}=={r["t0_us"] for r in done if r["n_fail"]},
          "solver failure times")
    check(len(log)==int(row["mpc_failed"]),"solver count")
    for r in log:
        with np.load(path/f'mpc_{r["t0_us"]}.npz') as z:
            check(z["command"].item()=="None" and z["status"].item()==r["status"] and
                r["before_steer"]==r["after_steer"] and r["before_act"]==r["after_act"],"solver hold")
    (summary,)=[r for r in rows(base/"tables/road_consistency.csv") if r["label"]==label and r["population"]=="all"]
    with np.load(folder/"traces.npz") as z:
        valid=z["rm"]==0
        left=valid&(z["road"]<=.5)
        right=valid&(z["box_r"]<=.5)
        check(not int(summary["mismatch"]) and int(summary["valid_frames"])==valid.sum() and
            int(summary["grid_only"])==(left&~right).sum() and int(summary["geom_only"])==(right&~left).sum(),
            "published denominators")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "root", type=Path, nargs="?", default=Path(__file__).resolve().parent
    )
    parser.add_argument("--session")
    args = parser.parse_args()
    base = args.root
    if args.session:
        verify_session(base / "closed_loop" / args.session)
        return
    if (base / "SHA256SUMS").is_file():
        for line in (base / "SHA256SUMS").read_text().splitlines():
            h, rel = line.split("  ", 1)
            check(digest(base / rel) == h, rel)
    import subprocess
    import sys
    subprocess.run([sys.executable, "-B", base/"task/verify_road.py", "--actual",
                    base/"fixed/production.npz"], check=True)
    sessions = rows(base / "tables/sessions.csv")
    check(
        {r["label"] for r in sessions}
        == {g + "-" + s for g in "BCDE" for s in ["S5", "S4", "S2"]}
        and len(sessions) == 12,
        "expected development set",
    )
    check([r["label"] for r in sessions]==[g+"-"+s for s in ("S5","S4","S2") for g in "BCDE"],"order")
    ids = set()
    config = {}
    totals = defaultdict(list)
    for row in sessions:
        name = row["label"]
        path = base / "closed_loop" / name
        if row["status"] != "PASS":
            check(
                row["U_common"] == "NA" and (path / "gate.json").exists(),
                "failure score",
            )
            print("incomplete", name, row["status"])
            continue
        g, req = verify_session(path)
        check_ledger(base,path,row)
        check(
            g["session"] not in ids and g["session"] == row["session"], "unique session"
        )
        ids.add(g["session"])
        settings = req["seed"], req["clock"]
        check(config.setdefault(name[2:], settings) == settings, "unpaired settings")
        u = float(rows(path / "outcome.csv")[0]["U_common"])
        check(u == float(row["U_common"]), "U")
        totals[name[0]].append(u)
    print(
        "closed loop verified",
        len(ids),
        {k: round(float(np.mean(v)), 7) for k, v in totals.items()},
    )


if __name__ == "__main__":
    main()
