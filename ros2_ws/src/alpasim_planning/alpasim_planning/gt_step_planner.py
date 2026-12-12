# SPDX-License-Identifier: Apache-2.0
"""Replay the current request's recorded path in the runtime's t0 rig."""
import json

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

if __package__:
    from . import ros_step as step
else:
    import ros_step as step


def replay(req, count=64):
    if req["planner"] != "gt" or req["protocol"] != step.PROTOCOL:
        raise ValueError("GT replay requires an explicit replay request")
    data = np.asarray(req["recording_rig_us"], dtype=float)
    if (
        data.ndim != 2
        or data.shape[1] != 8
        or len(data) < 2
        or not np.isfinite(data).all()
    ):
        raise ValueError("Bad GT packet")
    t = data[:, 0]
    if not 1 <= count <= 64 or t[0] > 0 or t[-1] < 100000 or np.any(np.diff(t) <= 0):
        raise ValueError("No usable ordered GT for this step")
    if np.max(np.abs(np.linalg.norm(data[:, 4:], axis=1) - 1)) > 0.01:
        raise ValueError("GT orientation is not normalized")
    target = np.arange(min(count, int(t[-1] // 100000)) + 1) * 100000
    j = np.searchsorted(t, target)
    if any(
        t[b] != u and t[b] - t[b - 1] > 150000 for b, u in zip(j, target, strict=True)
    ):
        raise ValueError("Cannot interpolate across a gap in the recording")
    pos = np.stack([np.interp(target, t, data[:, k]) for k in (1, 2, 3)], axis=1)
    q = Slerp(t, Rotation.from_quat(data[:, 4:]))(target)
    rot = q.as_matrix()
    h = np.unwrap(np.arctan2(rot[:, 1, 0], rot[:, 0, 0]))
    vel = np.diff(pos, axis=0) * 10
    omega = np.diff(h) * 10
    return dict(
        xyz=pos[1:],
        quat=q.as_quat()[1:],
        yaw=np.arctan2(rot[1:, 1, 0], rot[1:, 0, 0]),
        vel=vel,
        acc=np.diff(vel, axis=0, prepend=vel[:1]) * 10,
        speed=np.linalg.norm(vel, axis=1),
        yaw_rate=omega,
        yaw_acc=np.diff(omega, prepend=omega[:1]) * 10,
    )


def main():
    import rclpy
    from alpasim_msgs.msg import EgoTrajectory, TrajectoryPoint
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from std_msgs.msg import String

    class Planner(Node):
        def __init__(self):
            super().__init__("ground_truth_replay_planner")
            span = self.declare_parameter("trajectory_horizon_s", 6.4).value
            self.count = round(span * 10)
            if not 1 <= self.count <= 64 or abs(self.count - span * 10) > 1e-6:
                raise ValueError(
                    "Choose a horizon between 0.1 and 6.4 s on the 10 Hz grid"
                )
            qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
            self.out = self.create_publisher(EgoTrajectory, step.TRAJECTORY, qos)
            self.errors = self.create_publisher(String, step.STEP + "response", qos)
            self.create_subscription(String, step.STEP + "request", self.plan, qos)
            self.get_logger().info(
                "GT_READY 10 Hz, waiting for request-matched recording"
            )

        def plan(self, msg):
            req = {}
            try:
                req = json.loads(msg.data)
                if req.get("protocol") != step.PROTOCOL or req.get("planner") != "gt":
                    return
                values = replay(req, self.count)
                plan = step.make_message(
                    req, values, EgoTrajectory, TrajectoryPoint, self.count
                )
                path = step.record_plan(req, values)
                self.out.publish(plan)
                if req["sequence"] == 1:
                    self.get_logger().info(f"First recorded trajectory, trace={path}")
            except Exception as exc:
                self.get_logger().error(str(exc))
                if isinstance(req, dict) and req.get("planner") == "gt":
                    error = {
                        k: req.get(k)
                        for k in ("protocol", "session_uuid", "request_id", "anchor_ns")
                    }
                    error.update(status="error", error=str(exc))
                    self.errors.publish(String(data=json.dumps(error)))

    rclpy.init()
    node = Planner()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
