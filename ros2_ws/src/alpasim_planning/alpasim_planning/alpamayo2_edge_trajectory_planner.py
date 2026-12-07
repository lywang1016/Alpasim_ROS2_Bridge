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
    from .workspace_layout import workspace_root
else:
    import edge_observations as obs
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
    def __init__(self, python, checkpoint):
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


def stamp(dst, ns):
    dst.sec, dst.nanosec = divmod(int(ns), 1_000_000_000)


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


def make_message(req, values, Trajectory, Point):
    msg = Trajectory()
    anchor = req["anchor_ns"]
    stamp(msg.reference_stamp, anchor)
    msg.pose_frame_id = msg.dynamics_frame_id = "base_link"
    msg.source = Trajectory.SOURCE_MODEL_PLANNING
    msg.producer = obs.POLICY + "/" + req["request_id"]
    msg.is_model_generated, msg.force_gt_active = True, False
    stamp(msg.actual_duration, 64 * obs.TICK)
    stamp(msg.requested_duration, 64 * obs.TICK)
    for i in range(64):
        pt = Point()
        offset = (i + 1) * obs.TICK
        stamp(pt.time_from_reference, offset)
        stamp(pt.stamp, anchor + offset)
        for vec, key in [
            (pt.pose.position, "xyz"),
            (pt.linear_velocity, "vel"),
            (pt.linear_acceleration, "acc"),
        ]:
            vec.x, vec.y, vec.z = map(float, values[key][i])
        q = pt.pose.orientation
        q.x, q.y, q.z, q.w = map(float, values["quat"][i])
        pt.yaw, pt.speed = float(values["yaw"][i]), float(values["speed"][i])
        pt.yaw_rate, pt.yaw_acceleration = float(values["yaw_rate"][i]), float(
            values["yaw_acc"][i]
        )
        msg.points.append(pt)
    return msg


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
            self.session = self.busy = self.origin = None
            self.last_selected_plan = None
            self.last_seq = 0
            self.closing = False
            reliable = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
            latched = QoSProfile(
                depth=1,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
            )
            self.out = self.create_publisher(
                EgoTrajectory, "/alpasim/planning/ego/trajectory", reliable
            )
            self.errors = self.create_publisher(
                String, "/alpasim/edge/response", reliable
            )
            self.create_subscription(
                String, "/alpasim/edge/session", self.on_session, latched
            )
            self.create_subscription(
                String, "/alpasim/edge/request", self.on_request, reliable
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
            if event.get("protocol") != obs.PROTOCOL:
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
                self.origin = None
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
                if req.get("protocol") != obs.PROTOCOL:
                    return
                with self.cv:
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
                xyz, rotations = obs.ego_history(req["ego_states"], anchor)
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
                            frames = obs.select_images(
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
                    if self.origin is None:
                        self.origin = min(
                            anchor - 20 * obs.TICK,
                            min(f[1] for f in frames),
                            min(s["stamp_ns"] for s in req["ego_states"]),
                        )
                    origin = self.origin
                ids = np.asarray([f[0] for f in frames], np.int64)
                us = np.asarray([(f[1] - origin) // 1000 for f in frames], np.int64)
                rgb = np.stack([obs.rgb_image(m, c) for c, _, m in frames])
                self.get_logger().info(
                    f"request={req['sequence']} t0_ns={anchor} nav[{source}]={nav!r} "
                    f"cameras=6 frames={len(frames)} history={len(xyz)}"
                )
                shm = Path("/dev/shm")
                tmp = (
                    shm
                    if shm.is_dir()
                    and os.access(shm, os.W_OK)
                    and shutil.disk_usage(shm).free > rgb.nbytes * 2
                    else None
                )
                with tempfile.TemporaryDirectory(
                    dir=tmp, prefix="alpamayo2-edge-"
                ) as d:
                    path = str(Path(d) / "observation.npz")
                    np.savez(path, rgb=rgb, ids=ids, us=us, xyz=xyz, rot=rotations)
                    query = dict(
                        request_id=req["request_id"],
                        input=path,
                        scene_id=req["scene_id"],
                        t0_us=(anchor - origin) // 1000,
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
                    message = make_message(req, values, EgoTrajectory, TrajectoryPoint)
                    self.busy = None
                    self.out.publish(message)
                    self.last_selected_plan = plan
                self.get_logger().info(
                    f"published request={req['sequence']} selected={selected+1}/{args.candidates} "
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
        worker = Worker(args.worker_python, args.checkpoint)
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
    parser.add_argument("--image-tolerance-ms", type=float, default=40.0)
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
        0 <= args.image_tolerance_ms < 50
        and args.image_wait_s > 0
        and args.inference_timeout_s > 0
    ):
        parser.error("check image tolerance [0,50) ms and positive wall-time timeouts")
    if args.candidates > 1:
        ensure_selection_runtime(argv)
    run(args, argv[pos:])


if __name__ == "__main__":
    main()
