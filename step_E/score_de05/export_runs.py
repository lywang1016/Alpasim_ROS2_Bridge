"""Write complete native-session evidence only after that session is scored and sealed."""

import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from step_C.online_c02.local import P, O, sha, read, save, rows, write, require
from step_E.online_de03.batch import ORDER
from step_E.online_de03.diagnostics import inspect
from step_E.online_de03.check_de04 import check
from independent import plans

X = Path(os.environ["X"])
ROOT = O / "closed_loop"
TRACES = ("obs", "road", "box_o", "box_r", "hit_c", "hit_r", "hit_r_grid", "hit_r_geom", "om", "rm")
FIELDS = (
    "first_c",
    "first_r",
    "hit_ticks_c",
    "hit_ticks_r",
    "risk_c",
    "risk_r",
    "peak_c_m",
    "peak_r_m",
    "integral_c_m_sec",
    "integral_r_m_sec",
    "raw_c",
    "raw_tick",
    "S",
    "Q",
    "comfort",
    "progress",
    "quality",
    "F",
    "advance",
    "end_s",
    "end_v",
    "wait",
    "eligible",
    "reject",
    "road_ok",
    "monotone",
    "in_bounds",
    "min_box_r",
)


def add(stack, arr):
    for name in TRACES:
        x = arr[name]
        require(len(x.shape) == 2 and x.shape[1] == 64, "horizon")
        stack[name].append(x)


def results(job, folder, pilot):
    stack = {k: [] for k in TRACES}
    sdk = rows(folder / "scores.csv")
    refs = []
    pure = []
    schedules = []
    decisions = []
    traces = []
    for i, row in enumerate(pilot):
        base = dict(label=job.parent.name, step=i, t0_us=row["t0_us"])
        path = job / "live" / f"choice_{i:03d}.npz"
        with np.load(path, allow_pickle=False) as z:
            x = {
                n: z[n]
                for n in (
                    "obs",
                    "road",
                    "hit_c",
                    "hit_r",
                    "hit_r_grid",
                    "hit_r_geom",
                    "safety",
                    "V",
                    "advance",
                    "om",
                    "rm",
                    "F",
                    "first_c",
                    "first_r",
                    "S",
                    "Q",
                    "ticks_c",
                    "ticks_r",
                    "risk_c",
                    "risk_r",
                    "integral_c_m_sec",
                    "integral_r_m_sec",
                    "peak_c_m",
                    "peak_r_m",
                    "comfort",
                    "progress",
                )
            }
            x.update(box_o=z["signed_o"], box_r=z["signed_r"])
            require(z["score_version"] == "S_v2_DE05", "wrong live data")
            x["end_s"] = np.linalg.norm(np.diff(z["sdk_xyz"][:,:,:2],axis=1,
                       prepend=np.zeros((6,1,2))),axis=2).sum(1)
            x["min_box_r"] = x["box_r"].min(1)
            winner = int(row["parent_idx"])
            add(stack, x)
            raw_base = len(refs)
            for j in range(6):
                refs.append(
                    dict(
                        **base,
                        row=len(refs),
                        key="SDK",
                        plan_hash=sdk[i*6+j]["sdk_hash"],
                        index=j,
                        known=1,
                        ranked=1,
                        selected=int(j == winner),
                        delivered=int(j == winner and row["out_method"] == "P"),
                        **{k: v[j] for k, v in x.items() if k not in TRACES},
                    )
                )
            info = dict(
                **base,
                **{
                    k: row[k]
                    for k in (
                        "terminal",
                        "issued",
                        "parent_idx",
                        "feasible",
                        "all_obs_hit",
                        "all_road_hit",
                        "all_infeasible",
                        "repair_only",
                        "stomp_calls",
                        "st_calls",
                        "branch",
                        "out_method",
                        "out_F",
                    )
                },
                raw_row=raw_base + winner,
            )
            if row["terminal"] == "1":
                decisions.append(info | dict(kind="terminal"))
                continue
            if row["branch"] == "PURE":
                pure.append(refs[raw_base + winner] | dict(plan="OUT", method="P", parent=winner,
                    all_infeasible=row["all_infeasible"]))
                decisions.append(
                    info
                    | dict(
                        kind="pure",
                        out_row=raw_base + winner,
                        raw_F=int(x["F"][winner]),
                    )
                )
                continue
            for n in ("P", "OUT"):
                traces.append(
                    dict(
                        **base,
                        role=n,
                        **{k: z[n + "_" + k] for k in ("s", "x", "r", "v", "a")},
                    )
                )
        js = read(job / "live" / f"search_{i:03d}.json")
        branch = js["branch"]
        parent = js["results"]["P"]
        out = js["results"]["OUT"]
        option = js["results"].get(branch)
        ref = "G" if branch == "T" else "Z0"
        geom = js["results"].get(ref)
        ok_path = bool(
            geom and geom["monotone"] and geom["in_bounds"] and geom["road_ok"]
        )
        pool = js["pool"]
        status = js["metrics"]["S_v2"]
        with np.load(job / "live" / f"tree_{i:03d}.npz", allow_pickle=False) as tree:
            data = {k: tree[k] for k in tree.files if "_trace_" in k}
            commands = {k.removesuffix("_schedules"): tree[k] for k in tree.files if k.endswith("_schedules")}
        n = plans(
            data,
            js["results"],
            pool,
            winner,
            x,
            js["calls"],
            js["st_calls"],
            js["reasons"],
            js["gap0"],
            js["method"],
            branch,
            status,
        )
        require(n == int(row["plans_checked"]), "pool count")

        def ptr(m):
            return (m["key"], m["index"]) if m else None

        table = {ptr(m): m for m in [parent, geom] + pool if m}
        loc = {}
        for tag in sorted({k.split("_trace_")[0] for k in data}):
            block = {k: data[tag + "_trace_" + k] for k in TRACES}
            add(stack, block)
            for j in range(len(block["obs"])):
                key = (tag, j)
                loc[key] = len(refs)
                valid = not (block["om"][j].any() or block["rm"][j].any())
                entry = dict(
                    **base,
                    row=len(refs),
                    key=tag,
                    index=j,
                    ranked=int(key in table),
                    known=int(valid),
                    selected=int(key == ptr(option)),
                    delivered=int(key == ptr(out)),
                )
                if tag in commands:
                    entry["command_row"] = len(schedules)
                    schedules.append(commands[tag][j])
                if key in table:
                    m = table[key]
                    entry["safety"] = m["safety"]
                    entry.update({k:v for k,v in m.items() if k.startswith("peak_")})
                    entry.update(
                        {
                            k.replace("hit_ticks_", "ticks_"): m[k]
                            for k in FIELDS + ("plan_hash", "V", "source", "reason")
                        }
                    )
                else:
                    entry["reject"] = "progress_support" if valid else "unknown"
                refs.append(entry)
        require(set(table) <= set(loc) and len(table) == n, "proposal coverage")
        moved = out["plan_hash"] != parent["plan_hash"]
        shape = bool(any(js["offsets"]))
        kind = (
            "retain"
            if js["method"] == "P"
            else "reshape"
            if shape
            else "speed"
            if js["method"] == "SEARCH"
            else "zero_refit"
        )
        rowout = info | dict(
            kind=kind,
            gate="|".join(js["reasons"]),
            gap0=js["gap0"],
            fit_fix=js["fit_fix"],
            fit_rejected=status["fit_rejection"],
            path_returned=int(geom is not None),
            path_road_ok=int(ok_path),
            offset_nonzero=int(shape),
            optimizer_eligible=int(bool(option)),
            optimizer_adopted=int(js["method"] != "P"),
            changed=int(moved),
            decision_reason=out["reason"],
            pool_size=len(pool),
            pool_legal=sum(m["eligible"] for m in pool),
            pool_unknown_or_unsupported=len(loc) - len(table),
            p_row=loc[ptr(parent)],
            ref_row=loc.get(ptr(geom)),
            option_row=loc.get(ptr(option)),
            out_row=loc[ptr(out)],
            opt_reason=None if not option else option["reason"],
        )
        for role, m in [("p", parent), ("ref", geom), ("option", option), ("out", out)]:
            if m:
                rowout.update({role + "_" + k: m[k] for k in FIELDS})
        decisions.append(rowout)
    for ref in refs:
        if ref["ranked"]:
            ref["duration_r_s"] = .1 * int(ref["ticks_r"])
    if pure:
        write(folder / "plans.csv", pure)
    if schedules:
        np.savez_compressed(folder / "schedules.npz", b=np.stack(schedules))
    write(folder / "decisions.csv", decisions)
    write(folder / "trace_index.csv", refs)
    if traces:
        np.savez_compressed(
            folder / "trajectories.npz",
            **{
                k: np.stack([t[k] for t in traces])
                for k in ("s", "x", "r", "v", "a", "step", "role")
            },
        )
    flat = {k: np.concatenate(v) for k, v in stack.items()}
    require(all(len(v) == len(refs) for v in flat.values()), "index alignment")
    np.savez_compressed(folder / "traces.npz", **flat)
    return len(refs)


def tamper(pilot, label):
    check(pilot, label)
    attempts = [
        (-1, "issued", "1"),
        (-1, "out_method", "P"),
        (0, "out_hash", "0" * 64),
        (1, "input_end_us", "0"),
        (1, "out_F", str(1 - int(pilot[1]["out_F"]))),
        (2, "max_rot_rad", "0.001"),
        (3, "n_mpc", "64"),
        (4, "repair_only", str(1 - int(pilot[4]["repair_only"]))),
        (5, "stomp_calls", str(1 - int(pilot[5]["stomp_calls"]))),
        (0, "ref_last_us", "0"),
    ]
    for i, k, v in attempts:
        test = pilot.copy()
        test[i] = test[i] | {k: v}
        try:
            check(test, label)
        except ValueError:
            continue
        raise AssertionError(("accepted modified evidence", label, i, k))
    return len(attempts)


def process(label, watch):
    require(label in ORDER,"batch scope")
    folder = ROOT / label
    review = P / "reviews" / label
    home = X / "tables" / label
    while not (review / "gate.json").exists():
        if not watch:
            raise ValueError("pending " + label)
        time.sleep(10)
    g = read(review / "gate.json")
    if (folder / "export.json").exists():
        require(read(folder / "export.json")["seal"] == g["seal"], "stale export")
        return
    folder.mkdir(parents=True, exist_ok=True)
    if g["status"] != "PASS":
        print("STOP", label, g["status"], flush=True)
        return
    while not (home / "done.json").exists():
        if not watch:
            raise ValueError("score pending " + label)
        time.sleep(10)
    require(g["seal"] == read(home / "done.json")["seal"], "stale U")
    job = Path(g["job"])
    if not (home / "checked.json").exists():
        inspect(label)
    require(g["seal"] == read(home / "checked.json")["seal"], "stale diagnostics")
    pilot = rows(review / "pilot.csv")
    rejected = tamper(pilot, label)
    for src in [home, review]:
        for f in src.iterdir():
            if f.is_file():
                shutil.copyfile(f, folder / f.name)
    for name in [
        "request.json",
        "sealed.json",
        "finished.json",
        "setup/verified.json",
        "live/start.json",
        "live/complete.json",
        "live/choices.jsonl",
        "live/sent.jsonl",
        "live/done.jsonl",
    ]:
        dest = folder / "evidence" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(job / name, dest)
    count = results(job, folder, pilot)
    receipt = dict(
        label=label,
        seal=g["seal"],
        rows=count,
        session=g["session"],
        tamper_rejected=rejected,
        archive={f.name: sha(f) for f in folder.iterdir() if f.is_file()},
    )
    save(folder / "export.json", receipt)
    print("EXPORTED", label, count, rejected, flush=True)


if __name__ == "__main__":
    watch = "--watch" in sys.argv
    names = [a for a in sys.argv[1:] if a != "--watch"]
    for label in names or ORDER:
        process(label, watch)
