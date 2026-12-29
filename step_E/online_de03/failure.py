"""Preserve an algorithm stop without sending a replacement or generating a score."""

import sys
from step_C.online_c02.local import P, read, save, sha, load, require, rows
from step_C.online_c02.validate import job_for, lines
from .conditional import gate


def record(label):
    job = job_for(label)
    seal = read(job / "sealed.json")
    require(
        read(job / "finished.json")["seal"] == sha(job / "sealed.json")
        and all(sha(job / k) == v for k, v in seal.items()),
        "stop seal",
    )
    live = job / "live"
    req = read(job / "request.json")
    clock = req["clock"]
    stop = read(live / "no_output.json")
    i = stop["step"]
    t = stop["t0_us"]
    seq = lines(live / "choices.jsonl")
    z = load(live / f"choice_{i:03d}.npz")
    search = read(live / f"search_{i:03d}.json")
    p = search["results"]["P"]
    branch = search["branch"]
    require(
        not p["eligible"]
        and search["results"][branch] is None
        and search["results"]["OUT"] is None
        and search["method"] == "NO_VALID_OUTPUT"
        and "OUT_x" not in z
        and len(seq) == i + 1
        and seq[-1]["t0_us"] == t,
        "unexpected stop",
    )
    require(
        search["calls"] == int(bool(gate(p["first_r"], p["road_ok"], search["gap0"])))
        and search["st_calls"] == 1,
        "stop branch",
    )
    for name in ["sent", "done"]:
        stamps = [
            v["t0_us"]
            for v in lines(live / (name + ".jsonl"))
            if v["t0_us"] >= clock["first"]
        ]
        require(stamps == list(range(clock["first"], t, 100000)), "extra control")
    folder = job / "native/controller"
    require(not (folder / f"mpc_{t}.npz").exists(), "unexpected MPC entry")
    ledger = rows(next(folder.glob("alpasim_controller_*.csv")))
    require(int(ledger[-1]["timestamp_us"]) == t, "unexpected state")
    dest = P / "reviews" / label
    dest.mkdir(exist_ok=True)
    save(
        dest / "gate.json",
        dict(
            label=label,
            status="NO_VALID_OUTPUT",
            job=job,
            session=seq[-1]["session"],
            nodes=len(seq),
            intervals=i,
            stop=stop,
            branch=branch,
            parent=p,
            pool_rejections=sorted(set(v["reject"] for v in search["pool"])),
            seal=sha(job / "sealed.json"),
            incomplete=True,
        ),
    )


if __name__ == "__main__":
    record(sys.argv[1])
