"""Six-camera Alpamayo 2 Edge external planner for AlpaSim lockstep rollouts."""

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

if __package__:
    from . import edge_observations as obs
    from . import ros_step as step
    from .workspace_layout import workspace_root
else:
    import edge_observations as obs
    import ros_step as step
    from workspace_layout import workspace_root


class NavigationInbox:
    """Match independent ROS deliveries, including empty instructions and early arrivals."""

    def __init__(self):
        self.messages = {}

    def add(self, message):
        stamp = message.reference_stamp
        key = (message.session_uuid, stamp.sec * 1_000_000_000 + stamp.nanosec)
        text = message.instruction_text
        if key in self.messages and self.messages[key] != text:
            # A conflicting retransmission makes this step ambiguous.
            text = None
        self.messages[key] = text
        if len(self.messages) > 64:
            del self.messages[next(iter(self.messages))]

    def text_at(self, session, anchor):
        key = (session, anchor)
        if key not in self.messages:
            raise obs.ObservationPending(
                f"No /alpasim/route/model_navigation_text for session={session} t0_ns={anchor}"
            )
        text = self.messages[key]
        if text is None:
            raise ValueError(
                f"Conflicting runtime instructions for session={session} t0_ns={anchor}"
            )
        return text


class Worker:
    def __init__(self, python, checkpoint, deterministic=False):
        env = os.environ.copy()
        for name in (
            "PYTHONPATH",
            "PYTHONHOME",
            "VIRTUAL_ENV",
            "LD_LIBRARY_PATH",
            "LD_PRELOAD",
        ):
            env.pop(name, None)
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONNOUSERSITE="1")
        self.sock, child = socket.socketpair()
        worker = Path(__file__).resolve().with_name("edge_worker.py")
        try:
            self.process = subprocess.Popen(
                [
                    str(python),
                    "-I",
                    "-u",
                    str(worker),
                    "--checkpoint",
                    str(checkpoint),
                    *(["--deterministic"] if deterministic else []),
                    "--fd",
                    str(child.fileno()),
                ],
                pass_fds=(child.fileno(),),
                cwd=worker.parent,
                env=env,
            )
        except BaseException:
            self.sock.close()
            raise
        finally:
            child.close()
        self.stream = self.sock.makefile("rwb")
        try:
            self.sock.settimeout(300)
            self.ready = self.receive()
            if self.ready.get("state") != "ready":
                raise RuntimeError(str(self.ready))
        except BaseException:
            self.close()
            raise

    def receive(self):
        line = self.stream.readline(2_000_000)
        if not line:
            raise RuntimeError(
                f"Edge worker exited or closed its socket (exit={self.process.poll()})"
            )
        return json.loads(line)

    def infer(self, query, timeout):
        self.sock.settimeout(timeout)
        self.stream.write(json.dumps(query, allow_nan=False).encode() + b"\n")
        self.stream.flush()
        try:
            result = self.receive()
        except (TimeoutError, OSError):
            self.process.terminate()
            raise
        if (
            result.get("request_id") != query["request_id"]
            or result.get("state") != "ok"
        ):
            raise RuntimeError(result.get("error", "Mismatched Edge worker response"))
        return result

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.stream.close()
        self.sock.close()


def select_result(result, count, req, previous_plan):
    if count == 1:
        return result["xyz"], result["rot"], 0, None

    if __package__:
        from . import edge_official_selection as selection
    else:
        import edge_official_selection as selection
    from alpasim_utils.geometry import Pose

    if result.get("candidates") != count or "candidate_xyz" not in result:
        raise ValueError(
            "The Edge worker did not return the requested candidate set; update the model worker"
        )
    positions = np.asarray(result["candidate_xyz"], dtype=np.float32)
    rotations = np.asarray(result["candidate_rot"], dtype=np.float32)
    if positions.shape != (count, 64, 3) or rotations.shape != (count, 64, 3, 3):
        raise ValueError(
            f"Unexpected candidate shapes: {positions.shape}, {rotations.shape}"
        )
    if not np.isfinite(positions).all() or not np.isfinite(rotations).all():
        raise ValueError("Non-finite Edge candidate")
    anchor = req["anchor_ns"]
    state = next(s for s in reversed(req["ego_states"]) if s["stamp_ns"] == anchor)
    origin = Pose.from_denormalized_quat(
        np.asarray(state["position"], dtype=np.float32),
        np.asarray(state["quaternion"], dtype=np.float32),
    )
    times = np.uint64(anchor // 1000) + np.arange(1, 65, dtype=np.uint64) * 100_000
    idx = selection.select_trajectory(
        candidate_positions=positions,
        candidate_timestamps_us=times,
        previous_plan_in_local=previous_plan,
        pose_local_to_rig_t0=origin,
        strategy=selection.TrajectorySelectionStrategy.CLOSEST_LATERAL,
        max_num_distance_points=64,
        skip_first_n_distance_points=0,
    )
    plan = selection.plan_in_local_frame(positions[idx], rotations[idx], times, origin)
    return positions[idx], rotations[idx], idx, plan


def ensure_selection_runtime(argv):
    """Use the checkout's simulator Python for direct ROS entry points."""
    sim = workspace_root().parent
    try:
        from alpasim_utils import geometry
    except ImportError:
        geometry = None
    if geometry is not None and Path(geometry.__file__).resolve().is_relative_to(
        sim / "src/utils"
    ):
        return
    if Path(sys.prefix).resolve() == (sim / ".local/alpasim-venv").resolve():
        raise RuntimeError(
            "Missing geometry from this checkout. Run setup_edge_host.py --build."
        )
    launcher = workspace_root() / "scripts/edge_ros"
    os.execv("/bin/bash", ["/bin/bash", str(launcher), "planner", *argv])


def model_history(states, anchor):
    """Use the checkout's float32 geometry as in the official Edge driver."""
    from alpasim_utils.geometry import Trajectory

    history = sorted(
        (r for r in states if r["stamp_ns"] <= anchor), key=lambda r: r["stamp_ns"]
    )
    times = np.array([v["stamp_ns"] // 1000 for v in history], dtype=np.uint64)
    target = np.array(
        [anchor // 1000 - int(i * 0.1 * 1_000_000) for i in range(19, -1, -1)],
        dtype=np.uint64,
    )
    if not len(times) or times[0] > target[0] or times[-1] != target[-1]:
        raise ValueError("Missing exact anchor or insufficient ego history")
    first = max(0, int(np.searchsorted(times, target[0], side="right")) - 1)
    if np.any(np.diff(times[first:]) > 150_000):
        raise ValueError("Ego history gap")
    path = Trajectory(
        times,
        np.asarray([r["position"] for r in history], np.float32),
        np.asarray([r["quaternion"] for r in history], np.float32),
    )
    sampled = path.interpolate(target)
    local = sampled.transform(sampled.last_pose.inverse())
    if hasattr(local, "rotation_matrices"):
        rotations = local.rotation_matrices().copy()
    else:
        # Earlier utils_rs wheels expose the same XYZW values directly.
        from scipy.spatial.transform import Rotation

        rotations = Rotation.from_quat(local.quaternions).as_matrix().astype(np.float32)
    return local.positions.copy(), rotations


def model_frames(images, anchor, tolerance_ns):
    """Wait for the current exposures before taking the causal 21-tick context."""
    from bisect import bisect_right

    frames = []
    for camera, (alias, _) in obs.CAMERAS.items():
        stamps = sorted(t for t in images[camera] if t <= anchor)[-21:]
        if not stamps or stamps[-1] != anchor:
            raise obs.ObservationPending(
                f"Waiting for {alias} at the exact drive time {anchor}"
            )
        offsets = (-20, -10, -5, -1, 0) if camera in (1, 6) else (-10, -1, 0)
        for k in offsets:
            target = anchor + k * obs.TICK
            j = bisect_right(stamps, target) - 1
            if j < 0 or target - stamps[j] > tolerance_ns:
                raise obs.ObservationPending(
                    f"Missing causal {alias} exposure for {target}"
                )
            frames.append((camera, stamps[j], images[camera][stamps[j]]))
    return frames


def run(args, ros_args):
    import rclpy
    from alpasim_msgs.msg import EgoTrajectory, TrajectoryPoint
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Image
    from std_msgs.msg import String

    rclpy.init(args=ros_args)
    navigation_source = getattr(args, "navigation_source", "geometry")

    class Planner(Node):
        def __init__(self, worker):
            super().__init__("alpamayo2_edge_trajectory_planner")
            self.worker = worker
            self.cv = threading.Condition()
            self.pool = ThreadPoolExecutor(max_workers=1)
            self.images = {cam: {} for cam in obs.CAMERAS}
            self.session = self.busy = None
            self.last_selected_plan = None
            self.last_seq = 0
            self.closing = False
            reliable = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
            latched = QoSProfile(
                depth=1,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
            )
            self.out = self.create_publisher(EgoTrajectory, step.TRAJECTORY, reliable)
            self.errors = self.create_publisher(
                String, step.STEP + "response", reliable
            )
            self.create_subscription(
                String, step.STEP + "session", self.on_session, latched
            )
            self.create_subscription(
                String, step.STEP + "request", self.on_request, reliable
            )
            if navigation_source == "official":
                from alpasim_msgs.msg import NavigationInstruction

                self.navigation = NavigationInbox()
                self.create_subscription(
                    NavigationInstruction,
                    "/alpasim/route/model_navigation_text",
                    self.on_navigation,
                    reliable,
                )
            for cam, (alias, _) in obs.CAMERAS.items():
                self.create_subscription(
                    Image,
                    f"/alpasim/camera/{alias}/image",
                    lambda msg, c=cam: self.on_image(c, msg),
                    QoSProfile(depth=32, reliability=ReliabilityPolicy.RELIABLE),
                )

        def on_navigation(self, message):
            with self.cv:
                self.navigation.add(message)
                self.cv.notify_all()

        def on_image(self, camera, msg):
            ts = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
            with self.cv:
                if self.session is None:
                    return
                buf = self.images[camera]
                buf[ts] = msg
                while len(buf) > 32:
                    del buf[min(buf)]
                self.cv.notify_all()

        def on_session(self, msg):
            event = json.loads(msg.data)
            if event.get("protocol") != step.PROTOCOL or event.get("planner") != "edge":
                return
            sid = event["session_uuid"]
            with self.cv:
                if event["event"] == "start" and self.session != sid:
                    self.session = sid
                elif event["event"] == "close" and self.session == sid:
                    self.session = None
                else:
                    return
                self.images = {cam: {} for cam in obs.CAMERAS}
                self.last_seq = 0
                self.last_selected_plan = None
                self.busy = None
                self.cv.notify_all()

        def error(self, req, exc):
            desc = f"{type(exc).__name__}: {exc}"
            record = {
                k: req.get(k)
                for k in ("protocol", "session_uuid", "request_id", "anchor_ns")
            }
            record.update(status="error", error=desc)
            if not self.closing and rclpy.ok():
                self.errors.publish(String(data=json.dumps(record)))
            self.get_logger().error(f"request={req.get('sequence')} {desc}")

        def on_request(self, msg):
            req = {}
            try:
                req = json.loads(msg.data)
                if req.get("protocol") != step.PROTOCOL or req.get("planner") != "edge":
                    return
                with self.cv:
                    if "recording_rig_us" in req:
                        raise ValueError("Edge must never receive replay poses")
                    if req["session_uuid"] != self.session:
                        raise ValueError("Session mismatch; start Edge before Wizard")
                    if req["sequence"] <= self.last_seq:
                        return
                    if self.busy:
                        raise RuntimeError("An earlier Edge request is still active")
                    self.last_seq = req["sequence"]
                    self.busy = req["request_id"]
                self.pool.submit(self.execute, req)
            except Exception as exc:
                self.error(req, exc)

        def execute(self, req):
            start = time.monotonic()
            try:
                anchor = req["anchor_ns"]
                xyz, rotations = model_history(req["ego_states"], anchor)
                if navigation_source == "geometry":
                    nav, source = obs.navigation(req["route"], anchor, args.nav_text)
                with self.cv:
                    while True:
                        if self.closing or self.session != req["session_uuid"]:
                            return
                        try:
                            if navigation_source == "official":
                                nav = self.navigation.text_at(
                                    req["session_uuid"], anchor
                                )
                                if not nav.strip():
                                    raise ValueError(
                                        "Edge requires nonempty runtime navigation text for this step"
                                    )
                                source = "runtime_instruction"
                            frames = model_frames(
                                self.images,
                                anchor,
                                round(args.image_tolerance_ms * 1e6),
                            )
                            break
                        except obs.ObservationPending:
                            remain = start + args.image_wait_s - time.monotonic()
                            if remain <= 0:
                                raise
                            self.cv.wait(remain)
                ids = np.asarray([f[0] for f in frames], np.int64)
                us = np.asarray([f[1] // 1000 for f in frames], np.int64)
                rgb = [obs.rgb_image(m, c) for c, _, m in frames]
                sizes = [list(img.shape[:2]) for img in rgb]
                if req["sequence"] == 1:
                    self.get_logger().info(
                        f"frame_hw={sorted(set(map(tuple, sizes)))} seed_base={args.seed}"
                    )
                self.get_logger().info(
                    f"request={req['sequence']} t0_ns={anchor} nav[{source}]={nav!r} "
                    f"cameras=6 frames={len(frames)} history={len(xyz)}"
                )
                shm = Path("/dev/shm")
                tmp = (
                    shm
                    if shm.is_dir()
                    and os.access(shm, os.W_OK)
                    and shutil.disk_usage(shm).free > sum(img.nbytes for img in rgb) * 2
                    else None
                )
                with tempfile.TemporaryDirectory(
                    dir=tmp, prefix="alpamayo2-edge-"
                ) as d:
                    path = str(Path(d) / "observation.npz")
                    np.savez(
                        path,
                        ids=ids,
                        us=us,
                        xyz=xyz,
                        rot=rotations,
                        **{f"frame_{k}": img for k, img in enumerate(rgb)},
                    )
                    query = dict(
                        request_id=req["request_id"],
                        input=path,
                        scene_id=req["scene_id"],
                        t0_us=anchor // 1000,
                        navigation=nav,
                        candidates=args.candidates,
                        official_sampling=True,
                        seed=(
                            None
                            if args.seed is None
                            else args.seed + req["sequence"] - 1
                        ),
                    )
                    result = self.worker.infer(query, args.inference_timeout_s)
                with self.cv:
                    if (
                        self.closing
                        or self.session != req["session_uuid"]
                        or not rclpy.ok()
                    ):
                        return
                    trajectory, orientation, selected, plan = select_result(
                        result, args.candidates, req, self.last_selected_plan
                    )
                    values = obs.trajectory_values(
                        trajectory, orientation, xyz, rotations
                    )
                    message = step.make_message(
                        req, values, EgoTrajectory, TrajectoryPoint
                    )
                    summary = step.candidate_stats(result)
                    trace = step.record_plan(
                        req,
                        values,
                        nav=nav,
                        nav_source=source,
                        seed=query["seed"],
                        selected=int(selected),
                        checkpoint=args.checkpoint.name,
                        candidate_horizons_s=[0.1, 1, 2, 3, 6.4],
                        candidates=summary,
                        cameras=ids.tolist(),
                        capture_us=us.tolist(),
                        frame_hw=sizes,
                        history_xyz=xyz.tolist(),
                    )
                    if req["sequence"] == 1:
                        self.get_logger().info(f"Edge trace={trace}")
                    self.busy = None
                    self.out.publish(message)
                    self.last_selected_plan = plan
                self.get_logger().info(
                    f"published request={req['sequence']} selected={selected+1}/{args.candidates} "
                    f"yaw3_deg={summary[selected]['yaw_deg'][3]:+.1f} travel3_m={summary[selected]['travel_m'][3]:.2f} "
                    f"all_yaw3_deg={[v['yaw_deg'][3] for v in summary]} "
                    f"points=64 span=6.4s wall_s={time.monotonic()-start:.2f}"
                )
            except Exception as exc:
                self.error(req, exc)
            finally:
                with self.cv:
                    if self.busy == req["request_id"]:
                        self.busy = None
                    self.cv.notify_all()

        def close(self):
            with self.cv:
                self.closing = True
                self.cv.notify_all()
            # Wake a blocking inference before joining its thread.
            if self.worker.process.poll() is None:
                self.worker.process.terminate()
            self.pool.shutdown(wait=True, cancel_futures=True)

    node = worker = None
    try:
        worker = Worker(args.worker_python, args.checkpoint, args.seed is not None)
        node = Planner(worker)
        node.get_logger().info(
            f"EDGE_READY gpu={worker.ready['gpu']} local={worker.ready['checkpoint']} "
            f"candidates={args.candidates} navigation={navigation_source} "
            f"selection={'CLOSEST_LATERAL' if args.candidates > 1 else 'ALWAYS_FIRST'}; waiting for Edge session"
        )
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node:
            node.close()
            node.destroy_node()
        if worker:
            worker.close()
        if rclpy.ok():
            rclpy.shutdown()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, help="Path to the official Edge checkpoint snapshot"
    )
    parser.add_argument(
        "--worker-python", type=Path, help="Python from the Edge SDK environment"
    )
    parser.add_argument(
        "--nav-text", help="Explicit fixed instruction for a diagnostic rollout"
    )
    parser.add_argument(
        "--navigation-source",
        choices=("official", "geometry"),
        help="Use timestamp-matched runtime text or the existing waypoint-based planner input",
    )
    parser.add_argument("--candidates", type=int, choices=(1, 6), default=6)
    parser.add_argument(
        "--seed", type=int, help="Optional base seed for controlled comparisons"
    )
    parser.add_argument("--image-tolerance-ms", type=float, default=100.0)
    parser.add_argument("--image-wait-s", type=float, default=20.0)
    parser.add_argument("--inference-timeout-s", type=float, default=180.0)
    argv = list(sys.argv[1:] if argv is None else argv)
    pos = argv.index("--ros-args") if "--ros-args" in argv else len(argv)
    args = parser.parse_args(argv[:pos])
    checkout = workspace_root().parent
    if args.checkpoint is None:
        state = checkout / ".local/edge-checkpoint.txt"
        if not state.is_file() or not state.read_text().strip():
            parser.error("run setup_edge_host.py --build to select the checkpoint")
        args.checkpoint = Path(state.read_text().strip())
    args.checkpoint = args.checkpoint.expanduser().resolve()
    if args.worker_python is None:
        args.worker_python = checkout / ".local/edge-venv/bin/python"
    args.worker_python = args.worker_python.expanduser().absolute()
    args.navigation_source = args.navigation_source or (
        "geometry" if args.nav_text is not None else "official"
    )
    if args.navigation_source == "official" and args.nav_text is not None:
        parser.error(
            "--navigation-source official takes its text from the runtime; omit --nav-text"
        )
    if not (
        0 <= args.image_tolerance_ms <= 100
        and args.image_wait_s > 0
        and args.inference_timeout_s > 0
    ):
        parser.error("check image tolerance [0,100] ms and positive wall-time timeouts")
    ensure_selection_runtime(argv)
    run(args, argv[pos:])


if __name__ == "__main__":
    main()
