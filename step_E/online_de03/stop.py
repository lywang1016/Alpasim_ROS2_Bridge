"""Independent ASL readback when a frozen fit rejects a segment before recording OUT."""

from contextlib import ExitStack
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
from alpasim_utils.geometry import trajectory_from_grpc
from a_pilot.native import payload_hash
from step_C.online_c02.local import (
    P,
    G,
    DT_US,
    read,
    save,
    load,
    rows,
    require,
    sha,
    manifest,
)
from step_C.online_c02.source import errors
from step_C.online_c02.validate import ref_errors
from step_C.online_c02.world import RearAxle
from step_D.online_de03.entry import select_d
from step_E.st_e02.planner import Planner, final, plan_hash
from step_E.path_cost.spatial import Rejected
from .conditional import gate, refine
from .validate import check
from .delivery import verify_requests


class RejectedFit:
    def __init__(self, label):
        self.label = label
        self.dest = P / "reviews" / label
        self.group, self.run = label.split("-")
        require(self.group == "D", "requires committed frames")
        (seal,) = (P / "reviews" / label).glob("run-*/stop_seal.json")
        job = self.job = P / "runs" / label / seal.parent.name
        self.seal = sha(seal)
        self.hashes = read(seal)
        require(
            self.hashes
            == {
                str(f.relative_to(job)): sha(f)
                for f in sorted(job.rglob("*"))
                if f.is_file() and not f.is_symlink() and ".usdz" not in f.name
            },
            "stop seal",
        )
        (self.asl,) = (job / "native").glob("rollouts/*/*/rollout.asl")
        (fault,) = (job / "live").glob("fault_*.npz")
        self.feed = load(fault)
        self.fault = fault
        self.t = int(self.feed["t0"])
        self.req = read(job / "request.json")
        self.header = read(job / "live/start.json")
        ext = job / "extension"
        app = read(G / "container_D.json")
        require(
            app["bundle"]
            == read(job / "setup/verified.json")["extension"]
            == {str(p.relative_to(ext)): sha(p) for p in ext.rglob("*") if p.is_file()}
            and app["paths"] == self.header["origins"]
            and {"e02.so", "span.so", "layers.so"}
            == {Path(v).name for v in self.header["libraries"]}
            and "step_C/online_c02/source.py" not in app["bundle"]
            and "class RecordedWorld"
            not in (ext / "step_C/online_c02/world.py").read_text(),
            "runtime",
        )
        require(
            "step_E.path_cost.spatial.Rejected: reverse segment"
            in (job / "launch.log").read_text(errors="replace")
            and read(fault.with_suffix(".json")) == dict(calls=0, r27=None),
            "specific exception",
        )
        require(
            not (job / "native/controller" / f"mpc_{self.t}.npz").exists()
            and not (job / "live/no_output.json").exists(),
            "unexpected final record",
        )

    def asl_location(self, folder):
        require(folder == self.job / "native", "only stopped ASL")
        return {"asl": self.asl}

    def extent(self, clock):
        n, r = divmod(self.t - clock.first, DT_US)
        require(
            not r and 0 < n < clock.intervals and self.fault.stem == f"fault_{n:03d}",
            "stop timestamp",
        )
        return SimpleNamespace(first=clock.first, last=self.t, nodes=n + 1, intervals=n)

    def driver(self, model, session, n):
        require(self.fault.stem == f"fault_{n:03d}", "truncated prefix")
        return dict(
            t0_us=self.t,
            edge=model[self.t]["index"],
            session=session,
            rig=self.feed["rig"],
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
        job = self.job
        t = self.t
        i = len(pilot)
        key = dict(
            group=self.group, run=self.run, session=env.scope.session, step=i, t0_us=t
        )
        s = rec[t]
        m = model[t]
        edge = m["index"]
        est, v = s["sensed"]
        rig = self.feed["rig"]
        body = rig.copy()
        body[:3] += Rotation.from_quat(rig[3:]).apply(offset.vec3)
        require(max(errors(body[None], s["body"][None])) < 0.001, "last EGO")
        response = s["response"]
        sample = response.debug_info.sampled_trajectories
        require(
            len(sample) == 6
            and response.trajectory == sample[edge]
            and not m["fallback"]
            and m["seed"] == self.req["seed"] + i
            and previous < observed[-1]["begin"]
            and max(s[z + "_order"] for z in ("body", "route", "sensed", "end"))
            < s["request_order"]
            < s["response_order"]
            and "ctrl" not in s
            and t not in rpc,
            "driver boundary",
        )
        sdk_path = job / "trace" / f"sdk_{t}.npz"
        sdk = load(sdk_path)
        xyz, rot = sdk["xyz"].astype(float), sdk["rot"].astype(float)
        inp = (
            v,
            float(state[t]["front_steering_angle"]),
            float(state[t]["acceleration"]),
        )
        planner.observe(stream[t])
        sel = select_d(
            planner, RearAxle(env.scope, t, rig), xyz, rot, edge, *inp, s["route"]
        )
        z = sel.feed()
        require(z.keys() == self.feed.keys() and not sel.terminal, "fault inputs")
        for k, a in z.items():
            np.testing.assert_array_equal(a, self.feed[k], err_msg=k)
        pick, sc, ctx = sel.winner, sel.scores, sel.progress
        layers = sel.query["layers"]
        pl = Planner(z, static)

        def unexpected():
            raise AssertionError("unexpected STOMP")

        try:
            refine(pl, unexpected)
        except Rejected as exc:
            require(str(exc) == "reverse segment", "different reason")
        else:
            raise AssertionError("failure did not reproduce")
        p = pl.results["P"]
        _, gap, mask, _ = pl.w.roads(np.zeros((1, 3)), np.eye(3)[None])
        require(
            not np.any(mask)
            and not gate(p["first_r"], p["road_ok"], float(gap[0]))
            and not p["eligible"]
            and final(p, None) is None
            and p["F"] == int(sc.dynamics.feasible[pick])
            and p["plan_hash"] == plan_hash(z["times"], xyz[pick], rot[pick])
            and np.allclose(
                [p["S"], p["Q"]], [sc.s[pick], sc.q[pick]], rtol=0, atol=1e-7
            ),
            "eligible or different parent",
        )
        pilot.append(
            dict(
                **key,
                asset_sha=self.req["asset"]["sha256"],
                actual_seed=self.req["seed"],
                future_end_us=int(z["times"][-1]),
                input_end_us=t,
                terminal=0,
                issued=0,
                edge_idx=edge,
                parent_idx=pick,
                first_r=p["first_r"],
                road_ok=p["road_ok"],
                t0_gap_m=gap[0],
                stomp_calls=0,
                st_calls=1,
                branch="ZT",
                p_ok=0,
                p_s=p["S"],
                p_q=p["Q"],
                p_hash=p["plan_hash"],
                option_method="NONE",
                out_method="NO_VALID_OUTPUT",
                n_request=0,
                n_mpc=0,
            )
        )
        self.evidence = dict(
            **key,
            origin="post-seal replay of live/fault input",
            status="NO_VALID_OUTPUT",
            parent_idx=pick,
            P=p,
            branch="ZT",
            error="Rejected: reverse segment",
            calls=0,
            st_entries=1,
            completed_searches=0,
            terminal=False,
            issued=False,
            feed_hash=sha(self.fault),
            online_no_output_marker=False,
            container_inspect=False,
        )
        for k, a in enumerate(sample):
            tr = trajectory_from_grpc(a).transform(est.inverse())
            np.testing.assert_array_equal(tr.timestamps_us, t + DT_US * np.arange(65))
            dp, dr = ref_errors(
                tr.positions,
                tr.quaternions,
                np.vstack([np.zeros(3), xyz[k]]),
                Rotation.from_matrix(np.concatenate([np.eye(3)[None], rot[k]])),
            )
            require(max(dp, dr) < 0.001, "final SDK")
            values = dict(
                S=sc.s[k],
                Q=sc.q[k],
                F=sc.dynamics.feasible[k],
                V=sc.dynamics.violation[k],
                progress=sc.progress_term[k],
                safety=sc.safety[k],
                comfort=sc.dynamics.comfort[k],
                first_c=sc.first_collision_tick[k],
                first_r=sc.first_road_tick[k],
                advance=ctx.advances_m[k],
                outside_proxy=int(layers["suspect_outside"][k].any()),
            )
            for name in ("obs", "road", "box_o", "box_r"):
                minimum = layers[name][k].min()
                values[name + "_min"] = minimum
                values[name + "_raw"] = int(minimum == 0)
                if name in ("obs", "road"):
                    values[name + "_halo"] = int(minimum <= 0.5)
            score.append(
                dict(
                    **key,
                    k=k,
                    edge=int(k == edge),
                    win=int(k == pick),
                    issued=0,
                    sdk_hash=plan_hash(z["times"], xyz[k], rot[k]),
                    wire_hash=payload_hash(a),
                    wire_m=dp,
                    wire_rad=dr,
                    **values,
                )
            )
        choices.append(
            dict(
                **key,
                terminal=False,
                edge=edge,
                winner=pick,
                method="NO_VALID_OUTPUT",
                frames=21,
                first=z["times"][0],
                last=z["times"][-1],
                progress_ok=ctx.available,
                p_ref=ctx.reference_m,
                edge_hash=payload_hash(response.trajectory),
                parent_hash=payload_hash(sample[pick]),
                seed=m["seed"],
                driver_start_ns=driver[t]["start_ns"],
                driver_end_ns=driver[t]["end_ns"],
                driver_ms=driver[t]["ms"],
                sdk_sha256=sha(sdk_path),
                model_end_ns=m["model_end_ns"],
                model_ms=m["model_ms"],
                gpu_ms=m["gpu_ms"],
                v0=inp[0],
                delta0=inp[1],
                a0=inp[2],
                x=rig[0],
                y=rig[1],
                z=rig[2],
                qx=rig[3],
                qy=rig[4],
                qz=rig[5],
                qw=rig[6],
                route_n=np.isfinite(s["route"]).all(axis=1).sum(),
                observed_through_us=t,
                issues="|".join(ctx.issues),
                **{f"S{k}": sc.s[k] for k in range(6)},
            )
        )
        gpu = np.loadtxt(job / "gpu.csv", delimiter=",")
        occ = rows(job / "occupancy.csv")
        (attempt,) = (P / "attempts").glob(self.label + "-launch-*.json")
        launch = read(attempt)
        self.evidence.update(
            driver_ms=driver[t]["ms"],
            model_ms=m["model_ms"],
            peak_bytes=m["peak_bytes"],
            wall_s_including_abort=(launch["end"] - launch["start"]) / 1e9,
        )
        return dict(
            label=self.label,
            run=self.run,
            group=self.group,
            session=env.scope.session,
            intervals=i,
            raw_calls=len(driver),
            raw_ctrl_calls=len(rpc),
            warmup_controls=sum(k < env.clock.first for k in rpc),
            native_dir_MB=sum(
                (job / k).stat().st_size for k in self.hashes if k.startswith("native/")
            )
            / 1e6,
            job_MB=sum((job / k).stat().st_size for k in self.hashes) / 1e6,
            gpu_samples=len(gpu),
            gpu_used_peak_MiB=gpu[:, 0].max(),
            gpu_busy_mean_pct=gpu[:, 1].mean(),
            gpu_external_max_MiB=max(float(r["external_mib"]) for r in occ),
            gpu_unresolved=max(int(r["unresolved"]) for r in occ),
            driver_peak_MiB=max(v["peak_bytes"] for v in model.values()) / 2**20,
            setup_ms=self.header["setup_ns"] / 1e6,
            all_driver_s=sum(v["ms"] for v in driver.values()) / 1000,
            all_ctrl_s=sum(v["ms"] for v in rpc.values()) / 1000,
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
        folder = Path(os.environ["X"]) / "tables" / self.label
        folder.mkdir(parents=True, exist_ok=True)
        verify_requests(self.label, dest, rec, offset, slots)
        info = dict(
            label=self.label,
            job=self.job,
            seal=self.seal,
            session=env.scope.session,
            run=self.run,
            clock=manifest(env.clock),
            world_sha=env.signature,
            asl_sha=sha(self.asl),
            status="NO_VALID_OUTPUT",
            stop=self.t,
            nodes=len(pilot),
            intervals=len(controls),
            prefixes=len(prefix),
            obs_frames=len(observed),
            max_ref_m=max(z["max_pos_m"] for z in pilot[:-1]),
            max_ref_rad=max(z["max_rot_rad"] for z in pilot[:-1]),
            max_rig_A_m=max(z["rig_A_m"] for z in geom),
            max_world_pos_m=pmax,
            max_world_angle=rmax,
            failures=sum(z["failed"] for z in controls),
            progress_missing=sum(not x["progress_ok"] for x in choices),
            pilot="prefix verified; failed decision is not a terminal diagnostic",
        )
        save(dest / "rejection.json", self.evidence)
        save(dest / "gate.json", info)
        print(info)


def audit(label, stop=None):
    if stop is None:
        stop = RejectedFit(label)
    # Only redirect the ASL file locator. A native aggregate/parquet is never created on abort.
    with ExitStack() as ctx:
        for mod in (
            "step_C.online_c02.local",
            "step_C.online_c02.validate",
            "step_B.online_b02.readback",
            "step_E.online_de03.proof",
        ):
            ctx.enter_context(patch(mod + ".layout", stop.asl_location))
        check(label, stop)


if __name__ == "__main__":
    audit(sys.argv[1])
