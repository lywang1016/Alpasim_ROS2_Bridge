"""All D decisions under two suffix interventions, vs the sealed full-run digests."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ..stomp_e01.layers import library
from .export import ROOT, V, check, map_for, read, rows, write
from .isolation import Clock, History, RearAxle, Scope, frame
from .planner import Planner, digest


def test(args):
    row, parents, ref = args
    dest = V / "feed/D"
    name = row["name"]
    art = row["artifact"]
    z = read(dest / (name + ".npz"))
    arc = read(dest / "geom" / (art + ".npz"))
    static = map_for(dest / (name.split("-")[1] + ".npz"))
    results = dict(name=name, **ref)
    for key, snap in parents.items():
        f = dict(
            z,
            actors=snap.poses,
            keys=snap.keys,
            sizes=snap.sizes,
            channels=snap.channels,
            times=snap.times,
        )
        p = Planner(f, static)
        m = p.run(json.loads(row["c"]), float(row["near"]), arc)
        sig = dict(
            prediction=digest(snap.poses, snap.sizes, z["keys"], snap.times),
            pool=m["candidates"],
            output=m["results"]["OUT"]["plan_hash"],
        )
        check(sig == ref, name)
        results.update({key + "_" + k: v for k, v in sig.items()})
    return results


def clean_process():
    def guard(event, args):
        if event == "open" and isinstance(args[0], str):
            x = Path(args[0]).absolute()
            if str(x).startswith((str(ROOT), "/media/")):
                check(x.is_relative_to(V / "feed/D") or x == ROOT / "e02.so", x)

    sys.addaudithook(guard)


def outer():
    roster = {
        r["name"]: r for r in rows(V / "feed/D/paths.csv") if not int(r["replicate"])
    }
    for session in rows(V / "input/sessions.csv"):
        label = session["label"]
        if not label.startswith("B-"):
            continue
        live = Path(session["job"]) / "live"
        clock = Clock(
            int(session["first"]), int(session["last"]), int(session["last"]) + 6400000
        )
        scope = Scope(**json.loads((live / "start.json").read_text())["scope"])
        frames = {
            i: frame(scope, read(live / f"frame_{i:03}.npz"))
            for i in range(-20, clock.intervals + 1)
        }
        for i in range(clock.intervals):
            name = label + ("-%03d" % i)
            job = roster[name]
            rec = json.loads(
                (ROOT / "final/D" / job["artifact"] / "record.json").read_text()
            )
            z = read(V / "feed/D" / (name + ".npz"))
            axle = RearAxle(scope, int(z["t0"]), z["rig"])
            parents = {}
            for key, stream in (
                ("cut", {j: v for j, v in frames.items() if j <= i}),
                ("swap", {j: v if j <= i else frames[-20] for j, v in frames.items()}),
            ):
                history = History(scope, clock)
                for j, f in stream.items():
                    if j <= i:
                        history.observe(f)
                parents[key] = history.forecast(axle).snapshot
            ref = dict(
                prediction=digest(z["actors"], z["sizes"], z["keys"], z["times"]),
                pool=rec["candidates"],
                output=rec["results"]["OUT"]["plan_hash"],
            )
            yield job, parents, ref


if __name__ == "__main__":
    library()
    with ProcessPoolExecutor(12, initializer=clean_process) as workers:
        data = []
        for r in workers.map(test, outer()):
            data.append(r)
            if len(data) % 100 == 0:
                print(len(data), flush=True)
        check(len(data) == 560, "coverage")
        write("D_blind", data)
        print("PASS", len(data))
