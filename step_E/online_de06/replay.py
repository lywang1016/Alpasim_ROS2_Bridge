"""Replay a sealed NO_VALID_OUTPUT input with a built D or E runtime tree."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import dynamics
import scoring
from alpasim_utils.artifact import Artifact
from step_C.online_c02.navigation import polylines, route_progress
from step_E.stomp_e01.layers import Map
from step_E.st_e02.geometry import angles
from step_E.online_de03.r27 import R27
from step_E.online_de06.selection import run


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def primitive(v):
    return v.tolist() if isinstance(v, np.ndarray) else v.item()


def replay(job, asset, output, scratch):
    live = job / "live"
    stop = read(live / "no_output.json")
    start = read(live / "start.json")
    clock = read(job / "clock.json")
    i = stop["step"]
    f = json.loads((live / "choices.jsonl").read_text().splitlines()[i])
    old_file = live / f"search_{i:03d}.json"
    old = read(old_file)
    sample = live / f"choice_{i:03d}.npz"
    if not (
        sha(sample) == f["sha256"]
        and f["method"] == old["method"] == "NO_VALID_OUTPUT"
        and f["t0_us"] == stop["t0_us"]
        and stop["parent"] == f["winner"]
    ):
        raise ValueError("wrong replay identity")
    with np.load(sample, allow_pickle=False) as a:
        feed = dict(
            t0=f["t0_us"],
            sent=f["winner"],
            rig=a["rig"],
            xyz=a["sdk_xyz"],
            rot=a["sdk_rot"],
            route=a["route"],
            state=a["control"],
            times=a["times"],
            keys=a["keys"],
            sizes=a["sizes"],
            actors=a["poses"],
            channels=a["ch"],
        )
        off = np.asarray(start["offset"][:3])
        progress = route_progress(feed["route"], off, feed["xyz"] + feed["rot"] @ off)
        if progress.reference_m != f["p_ref"] or progress.available != f["progress_ok"]:
            raise ValueError("six-way reference")
        scores = scoring.score(
            np.dstack((feed["xyz"][:, :, :2], angles(feed["rot"]))),
            dynamics.Initial(*feed["state"]),
            a["obs"],
            a["road"],
            progress,
            signed_o=a["signed_o"],
            signed_r=a["signed_r"],
        )
        np.testing.assert_allclose(scores.s, a["S"], atol=1e-9, rtol=0)
        np.testing.assert_allclose(scores.q, a["Q"], atol=1e-9, rtol=0)
        np.testing.assert_array_equal(scores.dynamics.feasible, a["F"])
        if scoring.choose(scores, f["edge"]) != f["winner"]:
            raise ValueError("parent mismatch")
        solver = R27(clock["run"], i, a["static_pose"], a["static_size"])
    vm = Artifact(str(asset), _smooth_trajectories=True).map
    edges, split = polylines([v.polyline for v in vm.road_edges])
    lanes, _ = polylines([v.center for v in vm.lanes])
    static = Map(edges, split, lanes, vm.extent), np.asarray(start["size"]), off
    dec, planner = run(feed, static, solver, scores, progress)
    report = planner.diagnostics["DE06"]
    if report["old_method"] != old["method"] or list(dec.reasons) != old["reasons"]:
        raise ValueError("replayed branch")

    def records(results, pool):
        return [results["P"], results["G"]] + list(pool)

    baseline = records(old["results"], old["pool"])
    rebuilt = records(planner.results, planner.pool)
    errors = []
    for k, (a, b) in enumerate(zip(baseline, rebuilt, strict=True)):
        for name in [
            "key",
            "index",
            "F",
            "plan_hash",
            "eligible",
            "reject",
            "raw_c",
            "road_ok",
            "violation",
        ]:
            if a[name] != b[name]:
                raise ValueError((k, name, a[name], b[name]))
        errors.extend(
            abs(a[field] - b[field])
            for field in ("Q", "S", "progress", "V", "comfort", "end_s")
        )
    if max(errors) > 1e-7:
        raise ValueError(("score difference", max(errors)))
    logs = {}
    with np.load(live / f"tree_{i:03d}.npz", allow_pickle=False) as tree:
        for name in tree.files:
            if "_trace_" in name or name.endswith(
                ("_distance", "_margin", "_schedules", "_valid", "_mask", "_ids")
            ):
                np.testing.assert_allclose(
                    planner.tree[name], tree[name], atol=1e-7, rtol=0
                )
                logs[name] = list(tree[name].shape)
    np.testing.assert_allclose(dec.offsets, old["offsets"], atol=1e-10, rtol=0)
    if (
        not dec.output["F"]
        or not dec.parent["F"]
        or (dec.output["S"], dec.output["Q"]) < (dec.parent["S"], dec.parent["Q"])
    ):
        raise ValueError("lost feasible P")
    data = dict(
        group=start["group"],
        parent=dec.parent,
        output=dec.output,
        step=i,
        method=dec.method,
        t_us=f["t0_us"],
        control=feed["state"],
        selection=report,
        matched_arrays=logs,
        max_score_delta=max(errors),
        hashes_matched=len(rebuilt),
        search_sha256=sha(old_file),
        beam_offsets=dec.offsets,
        stomp_calls=solver.calls,
        mpc_received=None,
    )
    output.write_text(json.dumps(data, allow_nan=False, default=primitive))
    scratch.mkdir(parents=True, exist_ok=True)
    np.savez(scratch / "tree.npz", **planner.tree)
    np.savez(scratch / "arrays.npz", **planner.arrays)
    print(
        "REPRODUCED",
        start["group"],
        i,
        len(rebuilt),
        len(report["pool"]),
        report["chosen_id"],
        dec.parent["S"],
        dec.output["S"],
        dec.output["Q"],
        max(errors),
        flush=True,
    )


if __name__ == "__main__":
    replay(*(Path(v) for v in sys.argv[1:]))
