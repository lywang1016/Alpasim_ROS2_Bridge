# SPDX-License-Identifier: Apache-2.0
"""Request-matched ROS driver for a slow external policy, one rollout at a time.

This module is a separate gRPC entry point. The ordinary external-trajectory
driver, its buffer and its configuration are not imported or changed.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import logging
import math
from pathlib import Path
import threading
import time
import uuid

PROTOCOL = "alpamayo2_edge_request_v1"
POLICY = "alpamayo2_edge"
LOG = logging.getLogger(__name__)


class RequestBroker:
    """Accept one response per request; closed sessions cannot affect a new one."""

    class Pending:
        def __init__(self, request):
            self.request = request
            self.result = None
            self.error = None

    def __init__(self):
        self.condition = threading.Condition()
        self.session = None
        self.pending = None
        self.sequence = 0

    def start(self, session):
        with self.condition:
            if self.session is not None:
                raise ValueError("Only one active rollout is supported")
            self.session = session
            self.sequence = 0

    def close(self, session):
        with self.condition:
            if session != self.session:
                raise ValueError("Unknown rollout session")
            self.session = None
            if self.pending is not None:
                self.pending.error = "Rollout closed"
                self.pending = None
            self.condition.notify_all()

    def begin(self, session, anchor_ns):
        with self.condition:
            if session != self.session:
                raise ValueError("Unknown rollout session")
            if self.pending is not None:
                raise ValueError("Concurrent drive requests are unsupported")
            self.sequence += 1
            request = {
                "protocol": PROTOCOL,
                "session_uuid": session,
                "request_id": uuid.uuid4().hex,
                "sequence": self.sequence,
                "anchor_ns": int(anchor_ns),
            }
            self.pending = self.Pending(request)
            return dict(request)

    def accept(self, token, anchor_ns, points):
        with self.condition:
            pending = self.pending
            if pending is None:
                return False
            p = pending.request
            if (
                self.session != p["session_uuid"]
                or token != f"{POLICY}/{p['request_id']}"
                or anchor_ns != p["anchor_ns"]
                or pending.result is not None
                or pending.error
            ):
                return False
            pending.result = points
            self.condition.notify_all()
            return True

    def reject_trajectory(self, token, anchor_ns, error):
        with self.condition:
            pending = self.pending
            if pending is None:
                return
            req = pending.request
            if token == f"{POLICY}/{req['request_id']}" and anchor_ns == req["anchor_ns"]:
                self.fail({**req, "error": str(error)})

    def fail(self, message):
        with self.condition:
            pending = self.pending
            if pending is None or pending.result is not None:
                return
            p = pending.request
            if (
                message.get("protocol") == PROTOCOL
                and message.get("request_id") == p["request_id"]
                and message.get("session_uuid") == p["session_uuid"]
                and message.get("anchor_ns") == p["anchor_ns"]
            ):
                pending.error = str(message.get("error", "Policy inference failed"))
                self.condition.notify_all()

    def cancel(self, request_id, error):
        with self.condition:
            if (
                self.pending is not None
                and self.pending.request["request_id"] == request_id
            ):
                self.pending.error = str(error)
                self.pending = None
                self.condition.notify_all()

    def wait(self, timeout, active=lambda: True):
        deadline = time.monotonic() + timeout
        with self.condition:
            pending = self.pending
            if pending is None:
                raise RuntimeError("No active request")
            try:
                while pending.result is None and pending.error is None:
                    if not active():
                        raise RuntimeError("Drive RPC cancelled")
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(
                            "No matching fresh policy trajectory before deadline"
                        )
                    self.condition.wait(min(remaining, 0.2))
                if pending.error:
                    raise RuntimeError(pending.error)
                return pending.result
            finally:
                if self.pending is pending:
                    self.pending = None


def vector(value):
    return [float(value.x), float(value.y), float(value.z)]


def ego_observations(request):
    poses = request.trajectory.poses
    if len(poses) != len(request.dynamic_states):
        raise ValueError("Egomotion pose/dynamics lengths differ")
    result = []
    for pose, state in zip(poses, request.dynamic_states, strict=True):
        q = pose.pose.quat
        result.append(
            {
                "stamp_ns": int(pose.timestamp_us) * 1000,
                "position": vector(pose.pose.vec),
                "quaternion": [float(q.x), float(q.y), float(q.z), float(q.w)],
                "linear_velocity": vector(state.linear_velocity),
                "linear_acceleration": vector(state.linear_acceleration),
                "angular_velocity": vector(state.angular_velocity),
            }
        )
    return result


def checked_points(message):
    """Validate the entire 6.4 s base_link prediction before releasing the runtime."""
    anchor = int(message.reference_stamp.sec) * 10**9 + int(message.reference_stamp.nanosec)
    if (message.pose_frame_id != "base_link" or message.dynamics_frame_id != "base_link"
            or not message.is_model_generated or message.force_gt_active or message.source != 2
            or len(message.points) != 64):
        raise ValueError("Expected 64 Edge poses in base_link")
    rows = []
    for i, point in enumerate(message.points, 1):
        offset = point.time_from_reference.sec * 10**9 + point.time_from_reference.nanosec
        stamp = point.stamp.sec * 10**9 + point.stamp.nanosec
        if offset != i * 100_000_000 or stamp != anchor + offset:
            raise ValueError("Invalid 10 Hz Edge trajectory timestamps")
        p, q = point.pose.position, point.pose.orientation
        row = [p.x, p.y, p.z, q.x, q.y, q.z, q.w]
        if not all(math.isfinite(v) for v in row) or abs(sum(v*v for v in row[3:]) - 1) > 0.01:
            raise ValueError("Invalid Edge trajectory pose")
        rows.append(row)
    return anchor, rows


def global_trajectory(common, anchor, time_now_us, points):
    """Compose all Edge SE(3) poses with the observation anchor exactly once."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    q = anchor.pose.quat
    origin_rotation = Rotation.from_quat([q.x, q.y, q.z, q.w])
    rows = np.asarray(points, dtype=np.float64)
    xyz = origin_rotation.apply(rows[:, :3]) + np.asarray(vector(anchor.pose.vec))
    quat = (origin_rotation * Rotation.from_quat(rows[:, 3:])).as_quat()
    traj = common.Trajectory()
    start = traj.poses.add()
    start.CopyFrom(anchor)
    start.timestamp_us = int(time_now_us)
    for i, (p, q) in enumerate(zip(xyz, quat), 1):
        step = traj.poses.add()
        step.timestamp_us = int(time_now_us) + i * 100_000
        step.pose.vec.x, step.pose.vec.y, step.pose.vec.z = map(float, p)
        step.pose.quat.x, step.pose.quat.y, step.pose.quat.z, step.pose.quat.w = map(float, q)
    return traj


def navigation_message(request, message_type):
    message = message_type()
    sec, usec = divmod(request.timestamp_us, 1_000_000)
    message.reference_stamp.sec = sec
    message.reference_stamp.nanosec = usec * 1_000
    message.session_uuid = request.session_uuid
    message.instruction_text = request.instruction_text
    return message


def make_service(config, publish_request, publish_session, broker, publish_navigation=None):
    import grpc
    from alpasim_grpc import API_VERSION_MESSAGE
    from alpasim_grpc.v0 import common_pb2 as common, egodriver_pb2 as ego
    from alpasim_grpc.v0.egodriver_pb2_grpc import EgodriverServiceServicer

    class EdgeDriverService(EgodriverServiceServicer):
        def __init__(self):
            self.lock = threading.Lock()
            self.history = {}
            self.route = None
            self.scene = ""

        def start_session(self, request, context):
            try:
                broker.start(request.session_uuid)
            except ValueError as error:
                context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(error))
            with self.lock:
                self.history.clear()
                self.route = None
                self.scene = request.debug_info.scene_id
            publish_session(
                {
                    "protocol": PROTOCOL,
                    "event": "start",
                    "session_uuid": request.session_uuid,
                    "scene_id": self.scene,
                }
            )
            return common.SessionRequestStatus()

        def close_session(self, request, context):
            try:
                broker.close(request.session_uuid)
            except ValueError as error:
                context.abort(grpc.StatusCode.NOT_FOUND, str(error))
            publish_session(
                {
                    "protocol": PROTOCOL,
                    "event": "close",
                    "session_uuid": request.session_uuid,
                    "scene_id": self.scene,
                }
            )
            with self.lock:
                self.history.clear()
                self.route = None
            return common.Empty()

        def _session(self, request, context):
            if request.session_uuid != broker.session:
                context.abort(grpc.StatusCode.NOT_FOUND, "Unknown rollout session")

        def submit_image_observation(self, request, context):
            self._session(request, context)
            # Runtime already exports all six images to ROS TCP.
            return common.Empty()

        def submit_egomotion_observation(self, request, context):
            self._session(request, context)
            try:
                rows = ego_observations(request)
                with self.lock:
                    for row in rows:
                        self.history[row["stamp_ns"]] = row
                    if self.history:
                        cutoff = max(self.history) - 3_000_000_000
                        self.history = {
                            t: v for t, v in self.history.items() if t >= cutoff
                        }
            except ValueError as error:
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(error))
            return common.Empty()

        def submit_navigation(self, request, context):
            self._session(request, context)
            if publish_navigation is None:
                context.abort(grpc.StatusCode.FAILED_PRECONDITION, "No ROS navigation publisher")
            publish_navigation(request)
            return common.Empty()

        def submit_route(self, request, context):
            self._session(request, context)
            with self.lock:
                self.route = {
                    "stamp_ns": int(request.route.timestamp_us) * 1000,
                    "points": [
                        vector(v)
                        for v in request.route.waypoints
                        if all(math.isfinite(x) for x in vector(v))
                    ],
                }
            return common.Empty()

        def submit_recording_ground_truth(self, request, context):
            self._session(request, context)
            # Deliberately do not retain or forward future recording GT.
            return common.Empty()

        def drive(self, request, context):
            self._session(request, context)
            anchor_ns = int(request.time_now_us) * 1000
            with self.lock:
                history = [v for t, v in sorted(self.history.items()) if t <= anchor_ns]
                route = self.route
            if not history or history[-1]["stamp_ns"] != anchor_ns:
                context.abort(
                    grpc.StatusCode.FAILED_PRECONDITION,
                    "Missing exact anchor egomotion",
                )
            if request.time_query_us - request.time_now_us != 100_000:
                context.abort(
                    grpc.StatusCode.INVALID_ARGUMENT,
                    "Slow profile requires a 100ms control step",
                )
            pending = None
            try:
                pending = broker.begin(request.session_uuid, anchor_ns)
                payload = {
                    **pending,
                    "scene_id": self.scene,
                    "ego_states": history,
                    "route": (
                        route if route and route["stamp_ns"] == anchor_ns else None
                    ),
                    "time_query_us": int(request.time_query_us),
                }
                publish_request(payload)
                start = time.monotonic()
                points = broker.wait(
                    float(config["request_timeout_s"]), context.is_active
                )
                LOG.info(
                    "request=%s sim_us=%d inference_wait=%.3fs",
                    pending["request_id"],
                    request.time_now_us,
                    time.monotonic() - start,
                )
            except TimeoutError as error:
                if pending is not None:
                    broker.cancel(pending["request_id"], error)
                context.abort(grpc.StatusCode.DEADLINE_EXCEEDED, str(error))
            except (ValueError, RuntimeError) as error:
                if pending is not None:
                    broker.cancel(pending["request_id"], error)
                context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(error))
            anchor = common.PoseAtTime(timestamp_us=request.time_now_us)
            state = history[-1]
            anchor.pose.vec.x, anchor.pose.vec.y, anchor.pose.vec.z = state["position"]
            (
                anchor.pose.quat.x,
                anchor.pose.quat.y,
                anchor.pose.quat.z,
                anchor.pose.quat.w,
            ) = state["quaternion"]
            return ego.DriveResponse(
                trajectory=global_trajectory(
                    common, anchor, request.time_now_us, points
                )
            )

        def get_version(self, request, context):
            return common.VersionId(
                version_id="alpamayo2-edge-ros-v1",
                grpc_api_version=API_VERSION_MESSAGE,
            )

    return EdgeDriverService()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    from omegaconf import OmegaConf

    config = OmegaConf.to_container(OmegaConf.load(args.config), resolve=True)
    if float(config["request_timeout_s"]) <= 0:
        raise ValueError("request_timeout_s must be positive")
    import grpc
    import rclpy
    from alpasim_msgs.msg import EgoTrajectory, NavigationInstruction
    from alpasim_grpc.v0 import egodriver_pb2
    from alpasim_grpc.v0.egodriver_pb2_grpc import (
        add_EgodriverServiceServicer_to_server,
    )
    from rclpy.node import Node
    from rclpy.signals import SignalHandlerOptions
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
    from std_msgs.msg import String, Bool

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    node = Node("alpamayo2_edge_driver")
    reliable = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
    latched = QoSProfile(
        depth=1,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
    )
    requests = node.create_publisher(String, config["request_topic"], reliable)
    navigation = node.create_publisher(
        NavigationInstruction, "/alpasim/route/model_navigation_text", reliable
    )
    if "submit_navigation" not in egodriver_pb2.DESCRIPTOR.services_by_name["EgodriverService"].methods_by_name:
        LOG.warning("Installed alpasim_grpc bindings lack submit_navigation. Rebuild src/grpc before using runtime navigation.")
    sessions = node.create_publisher(String, config["session_topic"], latched)
    alive = node.create_publisher(Bool, "/alpasim/simulation/clip_active", latched)
    broker = RequestBroker()

    def publish(pub, payload):
        message = String()
        message.data = json.dumps(payload, allow_nan=False, separators=(",", ":"))
        pub.publish(message)

    def session_event(payload):
        publish(sessions, payload)
        alive.publish(Bool(data=payload["event"] == "start"))

    def trajectory(message):
        if not message.producer.startswith(POLICY + "/"):
            return
        try:
            anchor, points = checked_points(message)
            if not broker.accept(message.producer, anchor, points):
                LOG.debug("Ignored unmatched policy result")
        except ValueError as error:
            anchor = message.reference_stamp.sec * 10**9 + message.reference_stamp.nanosec
            broker.reject_trajectory(message.producer, anchor, error)
            LOG.warning("Rejected trajectory: %s", error)

    def response(message):
        try:
            record = json.loads(message.data)
            if not isinstance(record, dict):
                raise ValueError("Policy response must be a JSON object")
            if record.get("status") == "error":
                broker.fail(record)
        except (ValueError, TypeError) as error:
            LOG.warning("Invalid policy error response: %s", error)

    node.create_subscription(
        EgoTrajectory, config["trajectory_topic"], trajectory, reliable
    )
    node.create_subscription(String, config["response_topic"], response, reliable)
    node.create_timer(0.5, lambda: alive.publish(Bool(data=broker.session is not None)))
    executor = rclpy.executors.SingleThreadedExecutor()
    executor.add_node(node)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    service = make_service(
        config, lambda p: publish(requests, p), session_event, broker,
        lambda request: navigation.publish(navigation_message(request, NavigationInstruction)),
    )
    server = grpc.server(
        ThreadPoolExecutor(max_workers=8),
        options=[
            ("grpc.max_receive_message_length", 64 * 1024 * 1024),
            ("grpc.max_send_message_length", 64 * 1024 * 1024),
        ],
    )
    add_EgodriverServiceServicer_to_server(service, server)
    address = f"{config['host']}:{config['port']}"
    if server.add_insecure_port(address) == 0:
        raise RuntimeError(f"Cannot bind {address}")
    server.start()
    LOG.info(
        "Dedicated slow driver on %s; timeout=%ss; no old-trajectory or GT fallback",
        address,
        config["request_timeout_s"],
    )
    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        pass
    finally:
        alive.publish(Bool(data=False))
        server.stop(0)
        if broker.session is not None:
            broker.close(broker.session)
        executor.shutdown(timeout_sec=2.0)
        thread.join(timeout=2.0)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
