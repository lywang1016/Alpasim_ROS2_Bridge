"""Repeat every sealed B decision with C label reads and world access blocked."""

import argparse
import json
import sys
from collections import Counter, deque
from pathlib import Path
from unittest.mock import patch

import numpy as np
import shapely as sh
from scipy.spatial.transform import Rotation

from step_C.online_c02.world import HIGH, LOW, RecordedWorld

from ..a01r_io import RUNS, check, digest, frames_from_asl, metadata, plans, read, write
from ..cv import DT_US, HISTORY
from ..predict_local import replay

FIELDS = {
    "ts",
    "edge",
    "split",
    "lane",
    "extent",
    "dims",
    "offset",
    "rig",
    "xyz",
    "rot",
    "route",
    "control",
}


def check_seal(root):
    src = root / "forecast"
    seal = json.loads((src / "sealed.json").read_text())
    files = {f"{r}/{i:03d}.npz" for r in RUNS for i in range(metadata(r)[1].nodes)}
    check(set(seal) == files | {"decisions.csv", "prefix_checks.csv"}, "unexpected seal")
    for name, sha in seal.items():
        check(digest(src / name) == sha, name)
    return src


def observe(frames, clock, run, log, history):
    seen = set()
    previous = {}
    for frame_number, frame in enumerate(frames):
        step = (frame.t_us - clock.first) // DT_US
        current = {b.key: b for b in frame.boxes}
        first = current.keys() - seen
        back = (current.keys() - previous.keys()) & seen
        changed = {
            k for k in current.keys() & previous.keys() if current[k].channel != previous[k].channel
        }
        log.append(
            {
                "run": run,
                "step": step,
                "t_us": frame.t_us,
                "objects": len(current),
                "empty": int(not current),
                "initial": int(frame_number == 0),
                "first_seen": len(first),
                "reappeared": len(back),
                "changed": len(changed),
                "left": len(previous.keys() - current.keys()),
            }
        )
        for key in previous.keys() - current.keys() | changed:
            history.pop(key)
        for key, box in current.items():
            history.setdefault(key, deque(maxlen=HISTORY + 1)).append(box.pose[:2])
        seen.update(current)
        previous = current
        yield frame


def visibility(snapshot, now):
    """Full oriented footprints in the fixed current rear axle frame, before rasterization."""
    centers = snapshot.local(now[:, :3])
    outside = ((centers[:, :2] < LOW) | (centers[:, :2] >= HIGH)).any(-1)
    entered = np.zeros(len(now), int)
    absent = np.zeros(len(now), bool)
    if outside.any():
        j = np.flatnonzero(outside)
        rotation = snapshot.R.T @ Rotation.from_quat(now[j, 3:]).as_matrix()
        angle = np.arctan2(rotation[:, 1, 0], rotation[:, 0, 0])
        x, y = np.cos(angle), np.sin(angle)
        rot = np.stack([x, y, -y, x], axis=1).reshape(-1, 2, 2)
        shape = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * snapshot.sizes[j, None, :2] / 2
        paths = np.concatenate([now[None, j, :3], snapshot.poses[:, j, :3]])
        corners = snapshot.local(paths)[..., :2, None].swapaxes(-1, -2) + shape @ rot
        roi = sh.box(*LOW, *np.nextafter(HIGH, -np.inf))
        visible = sh.intersects(sh.polygons(corners), roi)
        absent[j] = ~visible[0]
        entered[j] = np.where(visible[0] | ~visible.any(0), 0, visible.argmax(0))
    return outside, absent, entered


def guarded(w, f, src, dest, accessed):
    frames, ids, sessions = [], [], []
    jobs = {r["run"]: w / "raw" / r["job_dir"] for r in read(w / "raw/jobs.csv")}
    decisions = {(r["run"], int(r["step"])): r for r in read(src / "decisions.csv")}
    for run in RUNS:
        scope, clock, tracks, edge = metadata(run)
        d = plans(f, run, scope, clock)
        history = {}
        raw = frames_from_asl(w, run, scope, clock, tracks)
        stream = observe(raw, clock, run, frames, history)
        residual = 0.0
        counts = Counter()
        n = 0
        for i, t, frame, b, _ in replay(scope, clock, edge, d, stream):
            n += 1
            row = decisions[run, i]
            fc = b.forecast
            shot = fc.snapshot
            with np.load(jobs[run] / "trace" / f"sdk_{t}.npz", allow_pickle=False) as sdk:
                for k in ("xyz", "rot"):
                    np.testing.assert_array_equal(sdk[k], d[k][i])
            now = np.array([v.pose for v in frame.boxes]).reshape(-1, 7)
            check(shot.keys == tuple(sorted(history)), "missing or unexpected instance")
            check(
                int(row["b"]) == b.winner
                and int(row["edge"]) == edge[i]
                and int(row["frames"]) == fc.frames_available
                and int(row["t0_us"]) == t,
                "decision",
            )
            with np.load(src / run / f"{i:03d}.npz", allow_pickle=False) as z:
                for key, value in dict(
                    key=np.array(shot.keys, dtype=str),
                    now=now,
                    poses=shot.poses,
                    size=shot.sizes,
                    ch=shot.channels,
                    times=shot.times,
                    vel=fc.velocity_xy,
                    counts=fc.observations,
                    winner=b.winner,
                    s=b.scores.s,
                    q=b.scores.q,
                    **{k: b.query["layers"][k] for k in ("obs", "road", "om", "rm")},
                ).items():
                    np.testing.assert_array_equal(z[key], value, err_msg=f"{run} {i} {key}")
            outside, absent, entered = visibility(shot, now)
            for j, key in enumerate(shot.keys):
                xy = np.array(history[key])
                m = len(xy)
                counts[m] += 1
                check(m == fc.observations[j], "contiguous length")
                avg = np.diff(xy, axis=0).mean(0) * 10 if m > 1 else np.zeros(2)
                residual = max(residual, float(np.max(abs(avg - fc.velocity_xy[j]))))
                ids.append(
                    {
                        "run": run,
                        "step": i,
                        "key": key,
                        "channel": shot.channels[j],
                        "frames": m,
                        "center_out": int(outside[j]),
                        "box_out": int(absent[j]),
                        "entry_tick": entered[j],
                    }
                )
        rows = [x for x in frames if x["run"] == run]
        check(n == clock.nodes and rows[-1]["t_us"] == clock.last, run)
        check(residual < 1e-9 and accessed[run] == FIELDS, "velocity or allowlist")
        sessions.append(
            dict(
                run=run,
                nodes=n,
                first_us=rows[0]["t_us"],
                warm=len(rows) - n,
                first_objects=rows[len(rows) - n]["objects"],
                first_full=decisions[run, 0]["full"],
                empty=sum(v["empty"] for v in rows),
                gaps=rows[-1]["step"] - rows[0]["step"] + 1 - len(rows),
                **{
                    k: sum(v[k] for v in rows if v["step"] >= 0)
                    for k in ("first_seen", "left", "reappeared", "changed")
                },
                total=counts.total(),
                max_velocity_residual=residual,
                **{
                    k: sum(int(v[k] > 0) for v in ids if v["run"] == run)
                    for k in ("center_out", "box_out", "entry_tick")
                },
                **{f"n{j}": counts[j] for j in range(1, 22)},
            )
        )
        print(
            run,
            "checked",
            n,
            "steps against SDK, ASL and sealed results. max |dv|",
            residual,
            flush=True,
        )
    write(dest / "frames.csv", frames)
    write(dest / "instance_history.csv", ids)
    write(dest / "history.csv", sessions)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("a01r", "c01", "run", "dest"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    src = check_seal(args.run)
    f = args.c01.resolve()
    allowed = {f / "cache" / f"{run}{ext}" for run in RUNS for ext in (".npz", "_meta.json")}
    accessed = {run: set() for run in RUNS}
    original = np.lib.npyio.NpzFile.__getitem__

    def fields(file, key):
        path = Path(file.zip.filename)
        if path.parent == f / "cache":
            check(key in FIELDS, f"forbidden field {key}")
            accessed[path.stem].add(key)
        return original(file, key)

    def limit(event, args):
        if event == "open" and isinstance(args[0], str):
            path = Path(args[0])
            if path.is_relative_to(f):
                check(path in allowed, f"blocked C input {path}")
        if event == "import":
            check(args[0] not in {"source", "step_C.online_c02.source"}, "C world import")

    sys.addaudithook(limit)
    with (
        patch.object(np.lib.npyio.NpzFile, "__getitem__", fields),
        patch.object(RecordedWorld, "__init__", side_effect=AssertionError("C world")),
        patch.object(RecordedWorld, "snapshot", side_effect=AssertionError("C snapshot")),
    ):
        guarded(args.a01r, f, src, args.dest, accessed)
    check(not ({"source", "step_C.online_c02.source"} & sys.modules.keys()), "C world loaded")
    print("No C world calls, no C01 result reads. C01 cache fields per run:", sorted(FIELDS))


if __name__ == "__main__":
    main()
