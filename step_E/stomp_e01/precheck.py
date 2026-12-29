"""Read-only provenance gate before spatial optimization. Run in a separate process."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from a_pilot.native import layout, messages
from alpasim_utils.geometry import pose_from_grpc
from common import channel

from step_E.stomp_e01.replay import (
    CACHE,
    LOCK,
    RUNS,
    check,
    index,
    locate,
    rows,
    table,
    verify,
)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def audit(base, dest):
    dest.mkdir(parents=True, exist_ok=False)
    seq, clocks, jobs = index(base)
    records = []
    sessions = []
    excluded = []
    seen = set()
    for group in ("C", "B"):
        batch = base / RUNS[group]
        for name in ("S2", "S4", "S5", "S1c", "S3"):
            label = group + "-" + name
            c = clocks[label]
            q = seq[label]
            live, header = locate(base, label, q, c, jobs)
            job = live.parent
            gate = batch / "reviews" / label / "gate.json"
            proof = json.loads(gate.read_text())
            sid = c["session"]
            check(
                sid not in seen
                and proof["session"] == sid
                and proof["status"] == "PASS"
                and Path(proof["job"]) == job,
                label,
            )
            seen.add(sid)
            check(
                int(c["dt"]) == 100000
                and header["clock"] == proof["clock"]
                and c["asset_sha"] == header["scope"]["source_revision"],
                "identity",
            )
            f = base / CACHE / "cache" / (name + ".npz")
            verify(f, LOCK["maps"][name])
            asl = layout(job / "native")["asl"]
            check(sha(asl) == proof["asl_sha"], "ASL hash")
            stream = messages(asl)
            meta = next(stream).rollout_metadata
            check(
                meta.session_metadata.session_uuid == sid
                and meta.session_metadata.nre_uuid + ".usdz" == c["scene"],
                label,
            )
            specs = {
                v.actor_id: ([v.aabb.size_x, v.aabb.size_y, v.aabb.size_z], v.actor_label)
                for v in meta.actor_definitions.actor_aabb
            }
            np.testing.assert_array_equal(specs.pop("EGO")[0], header["size"])
            off = pose_from_grpc(meta.transform_ego_coords_rig_to_aabb)
            np.testing.assert_array_equal(off.vec3, header["offset"][:3])
            np.testing.assert_array_equal(off.quat, [0.0, 0.0, 0.0, 1.0])
            with np.load(f, allow_pickle=False) as z:
                np.testing.assert_array_equal(z["dims"], header["size"])
                np.testing.assert_array_equal(z["offset"], header["offset"][:3])
                if group == "C":
                    ids = [r["key"] for r in header["actors"]]
                    check(ids == sorted(specs), "actor enumeration")
                    np.testing.assert_array_equal([specs[k][1] for k in ids], z["labels"])
                    np.testing.assert_array_equal([specs[k][0] for k in ids], z["sizes"])
                    np.testing.assert_array_equal([channel(specs[k][1]) for k in ids], z["channel"])
                    times, ok, track = z["ts"], z["valid"], z["actors"]

                    def events(stream, first):
                        for msg in stream:
                            if (
                                msg.WhichOneof("log_entry") == "actor_poses"
                                and msg.actor_poses.timestamp_us >= first
                            ):
                                yield msg.actor_poses

                    it = events(stream, int(c["first"]))
            count = static = 0
            for i, row in enumerate(q):
                t = int(row["t0_us"])
                if group == "C":
                    m = next(it)
                    check(m.timestamp_us == times[i] == t and ok[i], "observation exact clock")
                    current = {}
                    for v in m.actor_poses:
                        if v.actor_id == "EGO":
                            continue
                        check(v.actor_id not in current, "duplicate actor")
                        p = pose_from_grpc(v.actor_pose)
                        current[v.actor_id] = np.r_[p.vec3, p.quat]
                    keys = [k for k, x in zip(ids, track[i]) if np.isfinite(x[0])]
                    check(set(keys) == current.keys(), "C membership")
                    np.testing.assert_array_equal(
                        np.array([current[k] for k in keys]).reshape(-1, 7),
                        track[i, np.isfinite(track[i, :, 0])],
                    )
                if i == len(q) - 1:
                    check(row["sent"] == "NA", "terminal sent")
                    excluded.append(
                        {
                            "label": label,
                            "session": sid,
                            "step": i,
                            "reason": "terminal",
                            "intervals": 0,
                        }
                    )
                    continue
                if group == "B":
                    frame = live / f"frame_{i:03}.npz"
                    verify(frame, row["frame_hash"])
                    with np.load(frame, allow_pickle=False) as z:
                        keys = list(z["keys"])
                        check(
                            len(set(keys)) == len(keys)
                            and int(z["t_us"]) == t
                            and np.isfinite(z["poses"]).all(),
                            "current B",
                        )
                        np.testing.assert_array_equal([specs[k][0] for k in keys], z["sizes"])
                        np.testing.assert_array_equal(
                            [channel(specs[k][1]) for k in keys], z["channels"]
                        )
                n = sum(channel(specs[k][1]) == 3 for k in keys)
                count += len(keys)
                static += n
                file = live / f"choice_{i:03}.npz"
                verify(file, row["sha256"])
                records.append(
                    {
                        "label": label,
                        "session": sid,
                        "step": i,
                        "t0_us": t,
                        "k": row["sent"],
                        "instances": len(keys),
                        "static_boxes": n,
                        "choice": file,
                        "sha256": row["sha256"],
                        "observation": frame if group == "B" else f,
                        "obs_sha": row["frame_hash"] if group == "B" else LOCK["maps"][name],
                    }
                )
            if group == "C":
                check(next(it, None) is None, "extra actor poses")
            stream.close()
            sessions.append(
                {
                    "label": label,
                    "session": sid,
                    "first": c["first"],
                    "last": c["last"],
                    "controls": len(q) - 1,
                    "instances": count,
                    "static": static,
                    "asl": asl,
                    "asl_sha": proof["asl_sha"],
                    "map_sha": LOCK["maps"][name],
                    "asset": c["scene"],
                    "asset_sha": c["asset_sha"],
                    "gate_sha": sha(gate),
                    "job": job,
                }
            )
            print(label, len(q) - 1, count, static, flush=True)
    for r in rows(base / RUNS["B"] / "return/attempts.csv"):
        if r["status"] == "technical_exit":
            excluded.append(
                {
                    "label": r["label"],
                    "session": r["session"],
                    "step": r["stop_step"],
                    "reason": "technical_exit",
                    "intervals": r["sent"],
                }
            )
    for g in ("C", "B"):
        for r in rows(base / RUNS[g] / "return/clocks.csv"):
            if r["group"] == "shadow" or r["run"] == "R1":
                excluded.append(
                    {
                        "label": g + " source " + r["label"],
                        "session": r["session"],
                        "step": "all",
                        "reason": "shadow" if r["group"] == "shadow" else "R1",
                        "intervals": r["intervals"],
                    }
                )
    check(len(records) == 1120, "coverage")
    table(dest / "inputs.csv", records)
    table(dest / "sessions.csv", sessions)
    table(dest / "excluded.csv", excluded)


if __name__ == "__main__":
    audit(*map(Path, sys.argv[1:]))
