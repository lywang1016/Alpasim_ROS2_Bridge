"""Reconcile sealed RPC flags, native solver taps and the controller state ledger."""

import json
import shutil
import numpy as np
from report import ROOT, ORDER, O, read, rows, check, write, Path


def audit(label):
    d = ROOT / label
    g = read(d / "gate.json")
    job = Path(g["job"])
    dest = O / "evidence" / "rpc" / label
    dest.mkdir(exist_ok=True, parents=True)
    ctrls = rows(d / "controls.csv")[:-1]
    ds = rows(d / "decisions.csv")
    deliveries = rows(d / "delivery.csv")
    for name in ("driver_rpc", "controller_rpc"):
        (src,) = (job / "trace").glob(name + "-*.jsonl")
        shutil.copyfile(src, dest / src.name)
        items = [json.loads(s) for s in src.read_text().splitlines()]
        check(not any(x["timeout"] or x["error"] for x in items), name)
        if name == "driver_rpc":
            check(not any(x["fallback"] for x in items), name)
        else:
            rpc = {r["t0_us"]: r for r in items}
    log = job / "native/controller" / f"alpasim_controller_{g['session']}.csv"
    ledger = {int(r["timestamp_us"]): r for r in rows(log)}
    done = {
        r["t0_us"]: r
        for r in map(
            json.loads, (d / "evidence/live/done.jsonl").read_text().splitlines()
        )
    }
    check(set(done) == set(rpc), label)
    failed = {t for t, r in rpc.items() if r["fallback"]}
    check(
        failed
        == {t for t, r in done.items() if r["n_fail"]}
        == {int(c["t0_us"]) for c in ctrls if int(c["failed"])},
        label,
    )
    for i, c in enumerate(ctrls):
        t = int(c["t0_us"])
        check((t in failed) == c["status"].startswith("failed:"), label)
        if t not in failed:
            continue
        tap = log.parent / f"mpc_{t}.npz"
        shutil.copyfile(tap, dest / tap.name)
        with np.load(tap) as ar:
            check(
                ar["status"].item() == c["status"] and ar["command"].item() == "None",
                label,
            )
        u, v = ledger[t], ledger[t + 100000]
        for k in ("u_steering_angle", "u_longitudinal_actuation"):
            check(u[k] == v[k], k)
        yield dict(
            label=label,
            step=i,
            t0_us=t,
            status=c["status"],
            n_fail=c["failed"],
            method=ds[i]["out_method"],
            F=ds[i]["out_F"],
            exact_mpc=deliveries[i]["exact_mpc"],
            reference_hash=c["reference_hash"],
            held=1,
            before_steer=u["u_steering_angle"],
            after_steer=v["u_steering_angle"],
            before_act=u["u_longitudinal_actuation"],
            after_act=v["u_longitudinal_actuation"],
            vx=u["vx"],
            vx_next=v["vx"],
            rpc_ms=rpc[t]["ms"],
        )


def main():
    data = [
        r
        for label in ORDER
        if (ROOT / label / "export.json").exists()
        for r in audit(label)
    ]
    write(
        "mpc_failures",
        data,
        ["label", "step", "t0_us", "status", "n_fail", "method", "exact_mpc"],
    )
    print("verified native holds", [(r["label"], r["step"], r["status"]) for r in data])


if __name__ == "__main__":
    main()
