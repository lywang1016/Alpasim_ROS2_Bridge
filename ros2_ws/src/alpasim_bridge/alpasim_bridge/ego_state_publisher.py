#!/usr/bin/env python3

from __future__ import annotations

import json
import queue
import socket
import struct
import threading
from io import BytesIO
from typing import Any

import numpy as np
from PIL import Image as PILImage

import rclpy
from rclpy.node import Node
from rclpy.qos import (
    QoSProfile,
    ReliabilityPolicy,
    HistoryPolicy,
    DurabilityPolicy,
)

from alpasim_msgs.msg import EgoState
from sensor_msgs.msg import Image

from std_msgs.msg import String

from geometry_msgs.msg import TransformStamped
from rosgraph_msgs.msg import Clock
from tf2_ros import TransformBroadcaster, StaticTransformBroadcaster


CAMERA_FRAME_IDS = {
    "camera_rear_right_70fov": "camera_rear_right_70fov_optical",
    "camera_cross_left_120fov":
        "camera_cross_left_120fov_optical",

    "camera_front_wide_120fov":
        "camera_front_wide_120fov_optical",

    "camera_front_tele_30fov":
        "camera_front_tele_30fov_optical",

    "camera_cross_right_120fov":
        "camera_cross_right_120fov_optical",

    "camera_rear_left_70fov":
        "camera_rear_left_70fov_optical",
}

CAMERA_TOPICS = {
    "camera_rear_right_70fov": "/alpasim/camera/rear_right/image",
    "camera_cross_left_120fov":
        "/alpasim/camera/cross_left/image",

    "camera_front_wide_120fov":
        "/alpasim/camera/front_wide/image",

    "camera_front_tele_30fov":
        "/alpasim/camera/front_tele/image",

    "camera_cross_right_120fov":
        "/alpasim/camera/cross_right/image",

    "camera_rear_left_70fov":
        "/alpasim/camera/rear/image",
}

CAMERA_CALIBRATION_TOPICS = {
    "camera_rear_right_70fov": "/alpasim/camera/rear_right/calibration",
    "camera_cross_left_120fov":
        "/alpasim/camera/cross_left/calibration",

    "camera_front_wide_120fov":
        "/alpasim/camera/front_wide/calibration",

    "camera_front_tele_30fov":
        "/alpasim/camera/front_tele/calibration",

    "camera_cross_right_120fov":
        "/alpasim/camera/cross_right/calibration",

    "camera_rear_left_70fov":
        "/alpasim/camera/rear/calibration",
}

def first_present(mapping, names):
    for name in names:
        if name in mapping:
            return mapping[name]

    raise KeyError(
        f"None of the keys {names} were found in {mapping.keys()}"
    )

# def detect_image_format(data: bytes) -> str:
#     """Infer common encoded image formats from file magic bytes."""
#     if data.startswith(b"\xff\xd8\xff"):
#         return "jpeg"

#     if data.startswith(b"\x89PNG\r\n\x1a\n"):
#         return "png"

#     if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
#         return "webp"

#     return "unknown"


def read_exact(sock: socket.socket, size: int) -> bytes:
    """Receive exactly size bytes or raise ConnectionError."""
    chunks: list[bytes] = []
    remaining = size

    while remaining > 0:
        chunk = sock.recv(remaining)

        if not chunk:
            raise ConnectionError("Camera TCP connection closed")

        chunks.append(chunk)
        remaining -= len(chunk)

    return b"".join(chunks)


class EgoStatePublisher(Node):
    def __init__(self) -> None:
        super().__init__("alpasim_sensor_publisher")

        self.camera_calibrations: dict[str, dict[str, Any]] = {}

        self.declare_parameter("ego_udp_host", "127.0.0.1")
        self.declare_parameter("ego_udp_port", 15000)

        self.declare_parameter("camera_tcp_host", "127.0.0.1")
        self.declare_parameter("camera_tcp_port", 15001)

        ego_host = str(self.get_parameter("ego_udp_host").value)
        ego_port = int(self.get_parameter("ego_udp_port").value)

        camera_host = str(self.get_parameter("camera_tcp_host").value)
        camera_port = int(self.get_parameter("camera_tcp_port").value)

        self.ego_publisher = self.create_publisher(
            EgoState,
            "/alpasim/ego_state",
            10,
        )

        self.tf_broadcaster = TransformBroadcaster(self)
        self.static_tf_broadcaster = StaticTransformBroadcaster(self)

        self.clock_publisher = self.create_publisher(
            Clock,
            "/clock",
            10,
        )

        camera_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
            durability=DurabilityPolicy.VOLATILE,
        )

        calibration_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self.camera_publishers = {
            logical_id: self.create_publisher(
                Image,
                topic,
                camera_qos,
            )
            for logical_id, topic in CAMERA_TOPICS.items()
        }

        self.calibration_publishers = {
            logical_id: self.create_publisher(
                String,
                topic,
                calibration_qos,
            )
            for logical_id, topic in CAMERA_CALIBRATION_TOPICS.items()
        }

        self.ego_socket = socket.socket(
            socket.AF_INET,
            socket.SOCK_DGRAM,
        )
        self.ego_socket.bind((ego_host, ego_port))
        self.ego_socket.setblocking(False)

        self.camera_queue: queue.Queue[
            tuple[dict[str, Any], bytes]
        ] = queue.Queue(maxsize=32)

        self.camera_server_socket = socket.socket(
            socket.AF_INET,
            socket.SOCK_STREAM,
        )
        self.camera_server_socket.setsockopt(
            socket.SOL_SOCKET,
            socket.SO_REUSEADDR,
            1,
        )
        self.camera_server_socket.bind((camera_host, camera_port))
        self.camera_server_socket.listen(1)

        self.stop_event = threading.Event()

        self.camera_thread = threading.Thread(
            target=self.camera_server_loop,
            name="alpasim-camera-tcp-server",
            daemon=True,
        )
        self.camera_thread.start()

        # Publish only from the ROS executor thread.
        self.timer = self.create_timer(0.001, self.poll_inputs)

        self.ego_count = 0
        self.camera_counts = {
            logical_id: 0
            for logical_id in CAMERA_TOPICS
        }

        self.get_logger().info(
            f"Listening for ego state at udp://{ego_host}:{ego_port}"
        )
        self.get_logger().info(
            f"Listening for camera frames at tcp://{camera_host}:{camera_port}"
        )

        for logical_id, topic in CAMERA_TOPICS.items():
            self.get_logger().info(
                f"{logical_id} -> {topic}"
            )

        # self.publish_camera_static_transforms()

    def publish_camera_static_transform_from_metadata(
        self,
        logical_id: str,
        camera_metadata: dict[str, Any],
    ) -> None:
        """Publish base_link -> camera optical TF from Runtime metadata."""

        available_camera = camera_metadata["available_camera"]
        pose = available_camera["rig_to_camera"]

        # common.Pose is serialized by protobuf JSON as:
        # {
        #   "vec": {...},
        #   "quat": {...}
        # }
        translation = first_present(
            pose,
            ["vec", "translation", "vec3", "position"],
        )

        rotation = first_present(
            pose,
            ["quat", "rotation", "orientation"],
        )

        transform = TransformStamped()

        # Static TF is timeless; the timestamp is not used for interpolation.
        transform.header.stamp = self.get_clock().now().to_msg()
        transform.header.frame_id = "base_link"
        transform.child_frame_id = CAMERA_FRAME_IDS[logical_id]

        transform.transform.translation.x = float(
            first_present(translation, ["x"])
        )
        transform.transform.translation.y = float(
            first_present(translation, ["y"])
        )
        transform.transform.translation.z = float(
            first_present(translation, ["z"])
        )

        transform.transform.rotation.x = float(
            first_present(rotation, ["x"])
        )
        transform.transform.rotation.y = float(
            first_present(rotation, ["y"])
        )
        transform.transform.rotation.z = float(
            first_present(rotation, ["z"])
        )
        transform.transform.rotation.w = float(
            first_present(rotation, ["w"])
        )

        self.static_tf_broadcaster.sendTransform(transform)

        self.get_logger().info(
            "Published camera TF from Runtime metadata: "
            f"base_link -> {transform.child_frame_id}; "
            "translation=("
            f"{transform.transform.translation.x:.6f}, "
            f"{transform.transform.translation.y:.6f}, "
            f"{transform.transform.translation.z:.6f}); "
            "quaternion=("
            f"{transform.transform.rotation.x:.6f}, "
            f"{transform.transform.rotation.y:.6f}, "
            f"{transform.transform.rotation.z:.6f}, "
            f"{transform.transform.rotation.w:.6f})"
        )

    
    # def publish_camera_static_transforms(self) -> None:
    #     """Publish base_link -> camera optical static transforms."""

    #     camera_extrinsics = {
    #         "camera_cross_left_120fov_optical": {
    #             "translation": [1.646354, 0.143369, 1.521469],
    #             "rotation": [0.679354, -0.207915, 0.215233, -0.670018],
    #         },
    #         "camera_front_wide_120fov_optical": {
    #             "translation": [1.670100, -0.025875, 1.522623],
    #             "rotation": [0.509222, -0.503331, 0.495086, -0.492180],
    #         },
    #         "camera_cross_right_120fov_optical": {
    #             "translation": [1.626168, -0.161517, 1.526269],
    #             "rotation": [0.205424, -0.674057, 0.676355, -0.214458],
    #         },
    #         "camera_rear_left_70fov_optical": {
    #             "translation": [-0.486641, -0.000595, 1.486321],
    #             "rotation": [0.503851, 0.497823, -0.499723, -0.498582],
    #         },
    #     }

    #     transforms = []

    #     for child_frame_id, extrinsics in camera_extrinsics.items():
    #         transform = TransformStamped()

    #         transform.header.stamp = self.get_clock().now().to_msg()
    #         transform.header.frame_id = "base_link"
    #         transform.child_frame_id = child_frame_id

    #         translation = extrinsics["translation"]
    #         transform.transform.translation.x = float(translation[0])
    #         transform.transform.translation.y = float(translation[1])
    #         transform.transform.translation.z = float(translation[2])

    #         rotation = extrinsics["rotation"]
    #         transform.transform.rotation.x = float(rotation[0])
    #         transform.transform.rotation.y = float(rotation[1])
    #         transform.transform.rotation.z = float(rotation[2])
    #         transform.transform.rotation.w = float(rotation[3])

    #         transforms.append(transform)

    #     self.static_tf_broadcaster.sendTransform(transforms)

    #     self.get_logger().info(
    #         "Published static camera transforms: "
    #         "base_link -> four camera optical frames"
    #     )

    def camera_server_loop(self) -> None:
        while not self.stop_event.is_set():
            try:
                connection, address = self.camera_server_socket.accept()
            except OSError:
                break

            self.get_logger().info(
                f"Camera Runtime connected from {address}"
            )

            try:
                with connection:
                    while not self.stop_event.is_set():
                        header_length = struct.unpack(
                            "!I",
                            read_exact(connection, 4),
                        )[0]

                        header_bytes = read_exact(
                            connection,
                            header_length,
                        )

                        image_length = struct.unpack(
                            "!Q",
                            read_exact(connection, 8),
                        )[0]

                        image_bytes = read_exact(
                            connection,
                            image_length,
                        )

                        header = json.loads(
                            header_bytes.decode("utf-8")
                        )

                        item = (header, image_bytes)

                        try:
                            self.camera_queue.put_nowait(item)
                        except queue.Full:
                            # Keep the most recent camera data.
                            try:
                                self.camera_queue.get_nowait()
                            except queue.Empty:
                                pass

                            try:
                                self.camera_queue.put_nowait(item)
                            except queue.Full:
                                pass

            except (
                ConnectionError,
                OSError,
                json.JSONDecodeError,
                struct.error,
            ) as exc:
                if not self.stop_event.is_set():
                    self.get_logger().warning(
                        f"Camera connection ended: {exc}"
                    )

    def poll_inputs(self) -> None:
        self.poll_ego_udp()
        self.poll_camera_queue()

    def poll_ego_udp(self) -> None:
        while True:
            try:
                payload, _ = self.ego_socket.recvfrom(65535)
            except BlockingIOError:
                break
            except OSError as exc:
                self.get_logger().error(
                    f"Ego UDP receive error: {exc}"
                )
                break

            try:
                state = json.loads(payload.decode("utf-8"))
                self.publish_ego_state(state)
            except (
                UnicodeDecodeError,
                json.JSONDecodeError,
                KeyError,
                TypeError,
            ) as exc:
                self.get_logger().warning(
                    f"Invalid ego-state packet: {exc}"
                )

    def poll_camera_queue(self) -> None:
        # Limit work per callback so camera traffic cannot starve ego state.
        for _ in range(16):
            try:
                header, image_bytes = self.camera_queue.get_nowait()
            except queue.Empty:
                break

            self.publish_camera_image(header, image_bytes)

    def publish_ego_state(self, state: dict[str, Any]) -> None:
        msg = EgoState()

        timestamp_us = int(state["timestamp_us"])

        stamp_sec = timestamp_us // 1_000_000
        stamp_nanosec = (timestamp_us % 1_000_000) * 1000

        msg.stamp.sec = stamp_sec
        msg.stamp.nanosec = stamp_nanosec

        msg.pose_frame_id = str(
            state.get("pose_frame_id", "map")
        )

        msg.child_frame_id = str(
            state.get("child_frame_id", "base_link")
        )

        msg.dynamics_frame_id = str(
            state.get("dynamics_frame_id", "base_link")
        )

        position = state["position"]
        msg.position.x = float(position["x"])
        msg.position.y = float(position["y"])
        msg.position.z = float(position["z"])

        orientation = state["orientation"]
        msg.orientation.x = float(orientation["x"])
        msg.orientation.y = float(orientation["y"])
        msg.orientation.z = float(orientation["z"])
        msg.orientation.w = float(orientation["w"])

        linear_velocity = state["linear_velocity"]
        msg.linear_velocity.x = float(linear_velocity["x"])
        msg.linear_velocity.y = float(linear_velocity["y"])
        msg.linear_velocity.z = float(linear_velocity["z"])

        angular_velocity = state["angular_velocity"]
        msg.angular_velocity.x = float(angular_velocity["x"])
        msg.angular_velocity.y = float(angular_velocity["y"])
        msg.angular_velocity.z = float(angular_velocity["z"])

        linear_acceleration = state["linear_acceleration"]
        msg.linear_acceleration.x = float(
            linear_acceleration["x"]
        )
        msg.linear_acceleration.y = float(
            linear_acceleration["y"]
        )
        msg.linear_acceleration.z = float(
            linear_acceleration["z"]
        )

        angular_acceleration = state["angular_acceleration"]
        msg.angular_acceleration.x = float(
            angular_acceleration["x"]
        )
        msg.angular_acceleration.y = float(
            angular_acceleration["y"]
        )
        msg.angular_acceleration.z = float(
            angular_acceleration["z"]
        )

        msg.speed = float(state["speed"])

        clock_msg = Clock()
        clock_msg.clock.sec = stamp_sec
        clock_msg.clock.nanosec = stamp_nanosec
        self.clock_publisher.publish(clock_msg)

        transform = TransformStamped()
        transform.header.stamp.sec = stamp_sec
        transform.header.stamp.nanosec = stamp_nanosec
        transform.header.frame_id = msg.pose_frame_id
        transform.child_frame_id = msg.child_frame_id

        transform.transform.translation.x = msg.position.x
        transform.transform.translation.y = msg.position.y
        transform.transform.translation.z = msg.position.z

        transform.transform.rotation.x = msg.orientation.x
        transform.transform.rotation.y = msg.orientation.y
        transform.transform.rotation.z = msg.orientation.z
        transform.transform.rotation.w = msg.orientation.w

        self.tf_broadcaster.sendTransform(transform)

        self.ego_publisher.publish(msg)
        self.ego_count += 1

    def publish_camera_image(
        self,
        header: dict[str, Any],
        image_bytes: bytes,
    ) -> None:
        logical_id = str(header["camera_logical_id"])
        camera_metadata = header.get("camera_metadata")

        # Process calibration exactly once per camera.
        if (
            camera_metadata is not None
            and logical_id not in self.camera_calibrations
        ):
            self.camera_calibrations[logical_id] = camera_metadata

            calibration_json = json.dumps(
                camera_metadata,
                indent=2,
                sort_keys=True,
            )

            calibration_msg = String()
            calibration_msg.data = calibration_json

            calibration_publisher = self.calibration_publishers.get(
                logical_id
            )

            if calibration_publisher is not None:
                calibration_publisher.publish(calibration_msg)

            self.get_logger().info(
                f"Published calibration for {logical_id}"
            )

            try:
                self.publish_camera_static_transform_from_metadata(
                    logical_id,
                    camera_metadata,
                )
            except (KeyError, TypeError, ValueError) as exc:
                self.get_logger().error(
                    f"Could not publish static TF for {logical_id}: {exc}; "
                    f"rig_to_camera="
                    f"{camera_metadata.get('available_camera', {}).get('rig_to_camera')}"
                )

        publisher = self.camera_publishers.get(logical_id)

        if publisher is None:
            self.get_logger().warning(
                f"Unknown camera logical ID: {logical_id}"
            )
            return

        timestamp_us = int(header["end_timestamp_us"])

        try:
            with PILImage.open(
                BytesIO(image_bytes)
            ) as encoded_image:
                image_rgb = np.asarray(
                    encoded_image.convert("RGB"),
                    dtype=np.uint8,
                )
        except Exception as exc:
            self.get_logger().error(
                f"Could not decode {logical_id} image: "
                f"{type(exc).__name__}: {exc}"
            )
            return

        image_rgb = np.ascontiguousarray(image_rgb)

        if (
            image_rgb.ndim != 3
            or image_rgb.shape[2] != 3
        ):
            self.get_logger().error(
                f"Unexpected decoded image shape for "
                f"{logical_id}: {image_rgb.shape}"
            )
            return

        height = int(image_rgb.shape[0])
        width = int(image_rgb.shape[1])

        msg = Image()

        msg.header.stamp.sec = (
            timestamp_us // 1_000_000
        )
        msg.header.stamp.nanosec = (
            timestamp_us % 1_000_000
        ) * 1000

        msg.header.frame_id = (
            CAMERA_FRAME_IDS[logical_id]
        )

        msg.height = height
        msg.width = width
        msg.encoding = "rgb8"
        msg.is_bigendian = False
        msg.step = width * 3
        msg.data = image_rgb.tobytes()

        publisher.publish(msg)

        self.camera_counts[logical_id] += 1
        count = self.camera_counts[logical_id]

        if count == 1:
            self.get_logger().info(
                f"First raw {logical_id} frame: "
                f"encoding={msg.encoding}, "
                f"resolution={width}x{height}, "
                f"step={msg.step}, "
                f"bytes={len(msg.data)}, "
                f"t={timestamp_us / 1e6:.6f}s"
            )

    def destroy_node(self) -> None:
        self.stop_event.set()

        try:
            self.ego_socket.close()
        except OSError:
            pass

        try:
            self.camera_server_socket.close()
        except OSError:
            pass

        super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = EgoStatePublisher()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
