"""Read-only bridge for this project's six archived A01R sessions.

The only moving-object input is the next timestamped ASL observation.
The adapters below live outside the planner. This fixture is not for live B.
"""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

from step_C.online_c02.clock import ProtocolError, Clock, DT_US
from step_C.online_c02.world import Scope
from .cv import Box, Frame, HISTORY

FIX = Path(__file__).parent / "a01r"
RUNS = ("S2", "S4", "S5", "S1c", "S3", "R1")


def check(ok, reason):
    if not ok:
        raise ProtocolError(reason)


def read(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_fields(path, keys):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in keys.split()}


def metadata(run):
    (q,) = [r for r in read(FIX/"clocks.csv") if r["run"] == run]
    scope = Scope(q["scene"], q["session"], q["asset_sha"])
    clock = Clock(*(int(q[k]) for k in ("first", "planned_last", "source_last")))
    # R1 is another recording session of the same scene as S2. Only the
    # ID/geometry dictionary is shared. Its dynamic history starts empty.
    source = "S2" if run == "R1" else run
    if run == "R1":
        (s2,) = [r for r in read(FIX/"clocks.csv") if r["run"] == "S2"]
        check(s2["asset_sha"] == scope.source_revision and s2["session"] != scope.session,
              "invalid repeat")
    entries = sorted([r for r in read(FIX/"tracks.csv") if r["run"] == source],
                     key=lambda r: int(r["idx"]))
    tracks = {r["key"]: (int(r["channel"]), [float(r[k]) for k in ("length","width","height")])
              for r in entries}
    check(len(entries)==len(tracks)>0 and [int(e["idx"]) for e in entries]==list(range(len(entries))),
          "invalid static specs")
    rows = [r for r in read(FIX/"choices.csv") if r["run"] == run]
    check(len(rows)==clock.nodes, "fixed set length")
    for i, r in enumerate(rows):
        check(r["session"] == scope.session and i==int(r["step"])
              and clock.index(int(r["t0_us"]))==i and int(r["edge"]) in range(6), "Edge key")
    return scope,clock,tracks,[int(r["edge"]) for r in rows]


def plans(c01, run, scope, clock):
    base = c01 / "cache"
    meta = json.loads((base / f"{run}_meta.json").read_text())
    check((meta["scene"],meta["session"],meta["asset_sha"]) ==
          (scope.scene,scope.session,scope.source_revision), "A01R binding")
    check(meta["surface_vertices"]==0, "expected road-edge proxy")
    # Strict allowlist. Neither actors nor C scores or winning indices are read.
    data = load_fields(base / f"{run}.npz",
                       "ts edge split lane extent dims offset rig xyz rot route control")
    check(np.array_equal(data["ts"],np.arange(clock.first,clock.planned_last+1,DT_US)),
          "mismatched SDK decisions")
    return data


def frames_from_asl(root, run, scope, clock, tracks):
    from a_pilot.native import layout, messages
    from alpasim_utils.geometry import pose_from_grpc
    (row,) = [r for r in read(root/"raw/jobs.csv") if r["run"]==run]
    check(row["batch_id"]==root.name,"A01R version")
    job = root/"raw"/row["job_dir"]
    asl = Path(layout(job/"native")["asl"])
    check(digest(asl) == json.loads((job/"binding.json").read_text())["asl_sha256"], "ASL digest")
    stream = iter(messages(asl))
    meta = next(stream).rollout_metadata
    check(meta.session_metadata.session_uuid==scope.session and
          meta.session_metadata.nre_uuid+".usdz"==scope.scene,"scene/session mismatch")
    sizes = {z.actor_id: [z.aabb.size_x,z.aabb.size_y,z.aabb.size_z]
             for z in meta.actor_definitions.actor_aabb}
    # Stop at the last common decision, even though the ASL file continues.
    lower = clock.first - HISTORY*DT_US
    for msg in stream:
        if msg.WhichOneof("log_entry") != "actor_poses":
            continue
        a = msg.actor_poses
        t = int(a.timestamp_us)
        if t < lower:
            continue
        check(t <= clock.last, "missing ASL decision before end")
        boxes = []
        for z in a.actor_poses:
            key = z.actor_id
            if key == "EGO":
                continue
            ch, size = tracks[key]
            np.testing.assert_allclose(size,sizes[key],rtol=0,atol=1e-4)
            p = pose_from_grpc(z.actor_pose)
            boxes.append(Box(key,np.r_[p.vec3,p.quat],size,ch))
        yield Frame(scope,t,boxes)
        if t == clock.last:
            return
