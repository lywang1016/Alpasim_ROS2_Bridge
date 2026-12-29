"""Host only. Preflight before first service, mandatory integrity and event review after S5."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from build import hashes
from step_D.online_de05.protocol import ORDER
from verify import read, rows, check, verify_session

T, G, K, O, PA, P = [Path(os.environ[k]) for k in ("T", "G", "K", "O", "PA", "P")]


def offline():
    check(
        ORDER == tuple(g + "-" + s for s in ("S5", "S4", "S2") for g in "BCDE"), "scope"
    )
    host = hashes(T / "host")
    check(host == read(G / "host_sources.json"), "host files")
    for mode in "DE":
        name = "bundle" + mode
        bundle = read(G / f"container_{mode}.json")["bundle"]
        check(
            bundle == read(G / f"{name}_sources.json") == hashes(T / name),
            "bundle drift",
        )
        for path in (
            "scoring.py",
            "step_E/path_cost/spatial.py",
            "step_E/st_e02/kernel.cpp",
            "step_E/st_e02/search.py",
            "step_E/st_e02/planner.py",
            "step_E/online_de03/live.py",
        ):
            check(bundle[path] == host[path], path)
        check(
            bundle["e02.so"]
            != read(PA / "log" / f"container_{mode}.json")["bundle"]["e02.so"],
            "ABI",
        )
    clocks = read(G / "history/scenes.json")
    check(set(clocks) == {"S5", "S4", "S2"}, "clocks")
    counts = [int(clocks[label[2:]]["intervals"]) for label in ORDER]
    check(
        sum(counts) == 1348 and (G / "tests.log").read_text().strip().endswith("OK"),
        "tests",
    )
    check((G / "historical.log").read_text().strip().endswith("PASS 3"), "historical")
    check(
        "PASS production fixed-pool arrays 12035" in (G / "actual.log").read_text(),
        "fixture",
    )
    check(len(rows(O / "tests/internal.csv")) == 14, "kernel evidence")
    print("PASS offline", ORDER, counts, sum(counts))


def s5():
    review = {}
    passed = []
    for label in ORDER[:4]:
        g = read(P / "reviews" / label / "gate.json")
        if g["status"] != "PASS":
            check(
                g["status"] in {"NO_VALID_OUTPUT", "ISOLATED_FAULT"}, "unknown failure"
            )
            review[label] = {"status": g["status"], "seal": g["seal"], "safety": "NA"}
            continue
        root = O / "closed_loop" / label
        proof, _ = verify_session(root)
        check(g == proof and g["intervals"] == 112, "S5 count")
        (out,) = rows(root / "outcome.csv")
        road = rows(root / "road.csv")
        check(len(road) == 113, "S5 poses")
        contacts = read(root / "episodes.json")
        safety = {
            k: out[k]
            for k in (
                "score_end_reason",
                "collision_any_frames",
                "collision_rear_frames",
                "collision_front_frames",
                "collision_lateral_frames",
                "fault_frames",
                "offroad_frames",
                "mpc_failed",
                "driven_xy_m",
                "v_last_mps",
                "U_common",
            )
        }
        review[label] = dict(
            status=g["status"],
            seal=g["seal"],
            intervals=g["intervals"],
            contacts=contacts,
            min_gap=min(float(z["gap_m"]) for z in road),
            **safety,
        )
        print(label, "SAFETY", safety, review[label]["min_gap"], flush=True)
        passed.append(label)
    if passed:
        subprocess.run(
            [
                sys.executable,
                "-B",
                K / "verify_road.py",
                "--closed",
                O,
                "--session",
                *passed,
            ],
            check=True,
        )
    (G / "s5_review.json").write_text(
        json.dumps(dict(complete=True, review=review), indent=2)
    )
    print("S5 reviewed", len(review))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("offline", "s5"))
    (offline if parser.parse_args().stage == "offline" else s5)()
