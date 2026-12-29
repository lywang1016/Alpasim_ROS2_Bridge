"""Counterfactual future truncation and substitution outside the planner process."""

import json
import os
import sys
from pathlib import Path

from ..stomp_e01.replay import rows, table
from .bind import Clock, History, RearAxle, Scope, frame
from .geometry import map_for, np, read, require
from .planner import Planner, digest


def subsets():
    v, k = map(lambda key: Path(os.environ[key]), ("V", "K"))
    for b in "ED":
        smoke = []
        more = []
        for r in rows(k / "scope.csv"):
            if b != r["branch"]:
                continue
            i = int(r["step"])
            label = r["label"]
            if r["smoke"] == "1":
                smoke.append(r["name"])
            elif (
                (label == "B-S5" and 40 <= i <= 52)
                or (label == "C-S5" and 44 <= i <= 46)
                or label.endswith("S4")
                and 9 <= i <= 66
                or r["name"] == "B-S2-110"
            ):
                more.append(r["name"])
        for tag, seq in [("smoke", smoke), ("more", more)]:
            (v / "feed" / b / (tag + ".txt")).write_text("\n".join(seq) + "\n")


def forecast(stream, step, scope, clock, z):
    hist = History(scope, clock)
    for i in range(-20, step + 1):
        hist.observe(stream[i])
    snap = hist.forecast(RearAxle(scope, int(z["t0"]), z["rig"])).snapshot
    for k, u in [
        ("actors", snap.poses),
        ("sizes", snap.sizes),
        ("keys", snap.keys),
        ("times", snap.times),
        ("channels", snap.channels),
    ]:
        np.testing.assert_array_equal(u, z[k])
    return snap.poses


def test(dev):
    v = Path(os.environ["V"])
    folder = v / "feed/D"
    jobs = {r["name"]: r for r in rows(folder / "paths.csv") if r["replicate"] == "0"}
    output = []
    for r in rows(v / "input/sessions.csv"):
        label = r["label"]
        if not label.startswith("B-"):
            continue
        live = Path(r["job"]) / "live"
        clock = Clock(int(r["first"]), int(r["last"]), int(r["last"]) + 6400000)
        scope = Scope(**json.loads((live / "start.json").read_text())["scope"])
        stream = {
            j: frame(scope, read(live / f"frame_{j:03}.npz"))
            for j in range(-20, clock.intervals)
        }
        for i in range(clock.intervals):
            name = label + ("-%03d" % i)
            z = read(folder / (name + ".npz"))
            row = jobs[name]
            art = row["artifact"]
            sliced = {j: u for j, u in stream.items() if j <= i}
            replaced = {j: u if j <= i else stream[-20] for j, u in stream.items()}
            evidence = dict(name=name, n_future=len(stream) - len(sliced))
            run = i == 41
            for key, raw in zip(
                ["full", "cut", "permuted"], [stream, sliced, replaced]
            ):
                actors = forecast(raw, i, scope, clock, z)
                evidence[key + "_prediction"] = digest(
                    actors, z["sizes"], z["keys"], z["times"]
                )
                if run:
                    p = Planner(
                        dict(z, actors=actors), map_for(folder / (label[2:] + ".npz"))
                    )
                    x = p.run(
                        json.loads(row["c"]),
                        float(row["near"]),
                        read(folder / "geom" / (art + ".npz")),
                    )
                    evidence[key + "_candidates"] = x["candidates"]
                    evidence[key + "_output"] = x["results"]["OUT"]["plan_hash"]
            for suffix in ["prediction"] + (["candidates", "output"] if run else []):
                require(
                    len(
                        set(
                            evidence[k + "_" + suffix]
                            for k in ("full", "cut", "permuted")
                        )
                    )
                    == 1,
                    "leak",
                )
            output.append(evidence)
            if run:
                print(name, evidence["full_output"], flush=True)
    table(dev / "isolation.csv", output)
    print(
        "PASS",
        len(output),
        "forecasts",
        sum("cut_output" in r for r in output),
        "planner triplets",
    )


if __name__ == "__main__":
    if sys.argv[1] == "subsets":
        subsets()
    else:
        test(Path(sys.argv[1]))
