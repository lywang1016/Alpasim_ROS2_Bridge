"""Replay the independent control prefix of a sealed map-support failure, outside the scored sessions."""

from pathlib import Path
import sys

from alpasim_utils.geometry import trajectory_from_grpc
import numpy as np
from scipy.spatial.transform import Rotation
from step_C.online_c02.clock import ProtocolError
from step_C.online_c02.local import (
    P,
    G,
    DT_US,
    sha,
    require,
    read,
    load,
    rows,
    save,
    write,
    get_source,
)
from step_C.online_c02.validate import ref_errors
from step_C.online_c02.world import RearAxle
from step_D.online_de03.entry import select_d
from .delivery import verify_requests
from .stop import audit


class UnknownRoad:
    def __init__(self, job):
        self.job = job
        self.label = job.parent.name
        self.dest = G / "technical" / job.name
        self.error = read(self.dest / "failure.json")
        self.t = int(self.error["t0_us"])
        self.rig = np.asarray(self.error["asl_rig"])
        (self.asl,) = job.glob("native/rollouts/*/*/rollout.asl")
        seal = P / "reviews" / self.label / job.name / "stop_seal.json"
        self.digest = sha(seal)
        require(
            sha(self.asl) == self.error["asl_sha"]
            and read(seal) == read(self.dest / "files.json")
            and all(sha(job / k) == v for k, v in read(seal).items()),
            "changed stop evidence",
        )
        ext = job / "extension"
        app = read(G / "container_D.json")
        start = read(job / "live/start.json")
        require(
            self.label.startswith("D-")
            and start["mode"] == "D"
            and start["origins"] == app["paths"]
            and app["bundle"]
            == read(job / "setup/verified.json")["extension"]
            == {str(f.relative_to(ext)): sha(f) for f in ext.rglob("*") if f.is_file()},
            "D runtime",
        )

    def asl_location(self, folder):
        require(folder == self.job / "native", "only stopped attempt")
        return {"asl": self.asl}

    def extent(self, clock):
        from types import SimpleNamespace

        n, r = divmod(self.t - clock.first, DT_US)
        require(
            n == self.error["published"] and not r and 0 < n <= clock.intervals,
            "prefix",
        )
        return SimpleNamespace(first=clock.first, last=self.t, nodes=n + 1, intervals=n)

    def driver(self, model, session, n):
        require(
            n == self.error["published"] and session == self.error["session"],
            "prefix driver",
        )
        return dict(
            t0_us=self.t, session=session, edge=model[self.t]["index"], rig=self.rig
        )

    def replay(
        self,
        planner,
        stream,
        state,
        rec,
        offset,
        static,
        model,
        driver,
        rpc,
        pilot,
        choices,
        score,
        costs,
        controls,
        observed,
        previous,
        env,
    ):
        t = self.t
        s = rec[t]
        m = model[t]
        sdk = load(self.job / "trace" / f"sdk_{t}.npz")
        xyz, rot = sdk["xyz"].astype(float), sdk["rot"].astype(float)
        sample = s["response"].debug_info.sampled_trajectories
        est, v = s["sensed"]
        require(
            len(sample) == 6
            and sample[m["index"]] == s["response"].trajectory
            and m["seed"] == self.error["seed"] + len(pilot)
            and not m["fallback"]
            and previous < observed[-1]["begin"]
            and s["body_order"] < s["request_order"] < s["response_order"]
            and "ctrl" not in s
            and t not in rpc
            and not (self.job / "native/controller" / f"mpc_{t}.npz").exists(),
            "driver endpoint",
        )
        for k, obj in enumerate(sample):
            tr = trajectory_from_grpc(obj).transform(est.inverse())
            np.testing.assert_array_equal(tr.timestamps_us, t + DT_US * np.arange(65))
            require(
                max(
                    ref_errors(
                        tr.positions,
                        tr.quaternions,
                        np.vstack([np.zeros(3), xyz[k]]),
                        Rotation.from_matrix(np.concatenate([np.eye(3)[None], rot[k]])),
                    )
                )
                < 0.001,
                "wire",
            )
        planner.observe(stream[t])
        try:
            select_d(
                planner,
                RearAxle(env.scope, t, self.rig),
                xyz,
                rot,
                m["index"],
                v,
                float(state[t]["front_steering_angle"]),
                float(state[t]["acceleration"]),
                s["route"],
            )
        except ProtocolError as e:
            require(
                str(e).startswith("unknown geometry at")
                and str(e) in (self.job / "launch.log").read_text(errors="replace"),
                "unexpected mask result",
            )
        else:
            raise AssertionError("unresolved mask did not recur")
        return dict(
            group="D",
            session=env.scope.session,
            intervals=len(controls),
            attempt=self.job.name,
            actual_driver_calls=len(driver),
            actual_rpcs=len(rpc),
            scored=False,
        )

    def finish(
        self,
        dest,
        pilot,
        controls,
        prefix,
        observed,
        rec,
        offset,
        slots,
        env,
        geom,
        pmax,
        rmax,
        choices,
    ):
        verify_requests(self.label, dest, rec, offset, slots, dest)
        actual = rows(dest / "delivery.csv")
        require(
            len(actual) == len(controls) == len(pilot) == self.error["published"],
            "actual coverage",
        )
        proof = dict(
            label=self.label,
            session=env.scope.session,
            attempt=self.job.name,
            status="TECHNICAL_UNKNOWN_ROAD",
            published=len(controls),
            observed=len(observed),
            sdk_nodes=len(controls) + 1,
            six_scored=len(pilot),
            driver_cache=len(rows(dest / "cache.csv")),
            max_pos_m=max(q["max_pos_m"] for q in pilot),
            max_rot_rad=max(q["max_rot_rad"] for q in pilot),
            changed=sum(a["planned_change"] == "1" for a in actual),
            mpc_changed=sum(a["parent_mpc"] == "0" for a in actual),
            exact=sum(
                a["request_exact"] == a["out_mpc"] == a["exact_mpc"] == "1"
                for a in actual
            ),
            stomp=sum(int(v["stomp_calls"]) for v in pilot),
            st=sum(int(v["st_calls"]) for v in pilot),
            prefixes=len(prefix),
            mpc_failed=sum(v["failed"] for v in controls),
            seal=self.digest,
        )
        save(dest / "prefix.json", proof)
        print(proof, flush=True)


def unaggregated(data):
    from step_C.online_c02.contacts import details
    from step_C.online_c02.evaluate import reconstruct
    from a_pilot.score import FLAGS
    from eval.schema import EvalConfig
    from omegaconf import OmegaConf

    gate = data.error
    _, run = data.label.split("-")
    clock, _, vm, _ = get_source(run)
    cfg = OmegaConf.merge(
        EvalConfig, OmegaConf.load(data.job / "native/eval-config.yaml")
    )
    df, _, _, sim = reconstruct({"asl": data.asl}, data.job, vm, cfg, data.t)
    events = {
        t: dict(
            ts=t,
            label=data.label,
            session=gate["session"],
            step=i,
            coverage="TECHNICAL_PREFIX",
        )
        for i, t in enumerate(range(clock.first, data.t + 1, DT_US))
    }
    for r in df.to_dicts():
        t = int(r["timestamps_us"])
        if t in events and r["valid"] and r["name"] in FLAGS:
            events[t][r["name"]] = r["values"]
    for r in events.values():
        require(all(r[k] in (0, 1) for k in FLAGS), "event coverage")
        r["fault"] = int(r["collision_front"] or r["collision_lateral"])
    seq = list(events.values())
    write(data.dest / "events.csv", seq)
    details(data.label, sim, vm, seq, data.dest)
    print({k: sum(int(r[k]) for r in seq) for k in FLAGS}, flush=True)


if __name__ == "__main__":
    data = UnknownRoad(Path(sys.argv[1]))
    audit(data.label, data)
    unaggregated(data)
