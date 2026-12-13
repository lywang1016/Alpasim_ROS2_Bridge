#!/usr/bin/env python3
"""Batch AlpaSim dataset recorder controlled by clip_active edges.

Lifecycle:
- Node stays alive while batch simulation is running.
- false -> true on /alpasim/simulation/clip_active starts a new clip.
- true -> false finalizes the current clip.
- The smallest unused test_clip_NNN number is allocated.
- Failed clips retain their .tmp directory for diagnosis.
"""

from __future__ import annotations

import hashlib
import json
import os
import queue
import re
import sys
import threading
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

import numpy as np
import rclpy
from alpasim_msgs.msg import (
    ActorStateArray,
    ActorTrajectoryArray,
    EgoState,
    EgoTrajectory,
    Route,
)
from alpasim_msgs.srv import (
    GetGroundTruthEgoTrajectory,
    GetStaticOccupancy,
    GetVectorMap,
)
from ament_index_python.packages import get_package_share_directory
from builtin_interfaces.msg import Duration, Time
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from rosidl_runtime_py.convert import message_to_ordereddict
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, String

from .capture_identity import (
    FORMAT,
    ExclusiveLease,
    atomic_json,
    control_dir,
    read_active_identity,
    scan_complete_clips,
    source_fields,
    write_receipt,
    write_scene_index,
)

try:
    import cv2
except ModuleNotFoundError:
    cv2 = None

CAMERA_NAMES = (
    "front_wide",
    "front_tele",
    "cross_left",
    "cross_right",
)

DYNAMIC_TOPIC_SPECS = (
    ("/alpasim/ego_state", EgoState, "ego/ego_state.jsonl"),
    (
        "/alpasim/ground_truth/ego/future_trajectory",
        EgoTrajectory,
        "ego/ground_truth_future.jsonl",
    ),
    (
        "/alpasim/planning/ego/trajectory",
        EgoTrajectory,
        "ego/planner_output.jsonl",
    ),
    ("/alpasim/actors/current", ActorStateArray, "actors/current.jsonl"),
    (
        "/alpasim/actors/history",
        ActorTrajectoryArray,
        "actors/history.jsonl",
    ),
    (
        "/alpasim/ground_truth/actors/future",
        ActorTrajectoryArray,
        "actors/future.jsonl",
    ),
    ("/alpasim/route/map", Route, "route/map_route.jsonl"),
    (
        "/alpasim/route/model_input",
        Route,
        "route/navigation_route_local.jsonl",
    ),
)


def stamp_to_ns(stamp: Any) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def ns_to_time(value_ns: int) -> Time:
    result = Time()
    result.sec = int(value_ns // 1_000_000_000)
    result.nanosec = int(value_ns % 1_000_000_000)
    return result


def ros_message_to_dict(message: Any) -> dict[str, Any]:
    return dict(message_to_ordereddict(message))


def write_json_atomic(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    temporary.replace(path)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_static_occupancy_atomic(directory: Path, message: Any) -> None:
    arrays = {
        "grid_i": np.asarray(message.grid_i, dtype=np.int32),
        "grid_j": np.asarray(message.grid_j, dtype=np.int32),
        "min_z": np.asarray(message.min_z, dtype=np.float32),
        "max_z": np.asarray(message.max_z, dtype=np.float32),
        "point_count": np.asarray(message.point_count, dtype=np.uint32),
        "flags": np.asarray(message.flags, dtype=np.uint16),
    }
    lengths = {name: len(value) for name, value in arrays.items()}
    if len(set(lengths.values())) != 1 or lengths["grid_i"] <= 0:
        raise ValueError(f"Invalid static occupancy array lengths: {lengths}")
    if float(message.grid_size_xy_m) <= 0.0:
        raise ValueError("Static occupancy grid size must be positive")
    if not np.all(np.isfinite(arrays["min_z"])):
        raise ValueError("Static occupancy min_z contains non-finite values")
    if not np.all(np.isfinite(arrays["max_z"])):
        raise ValueError("Static occupancy max_z contains non-finite values")
    if np.any(arrays["max_z"] < arrays["min_z"]):
        raise ValueError("Static occupancy contains inverted Z intervals")
    if not str(message.scene_id) or not str(message.frame_id):
        raise ValueError("Static occupancy scene_id or frame_id is empty")
    if not str(message.representation).endswith("_road_filtered"):
        raise ValueError(
            "Expected road-filtered static occupancy, got "
            f"{message.representation!r}"
        )
    directory.mkdir(parents=True, exist_ok=True)
    final_npz = directory / "columns.npz"
    temporary_npz = directory / "columns.npz.tmp"
    with temporary_npz.open("wb") as file:
        np.savez_compressed(file, **arrays)
        file.flush()
        os.fsync(file.fileno())
    temporary_npz.replace(final_npz)
    write_json_atomic(
        directory / "metadata.json",
        {
            "schema_version": str(message.schema_version),
            "scene_id": str(message.scene_id),
            "scene_uuid": str(message.scene_uuid),
            "frame_id": str(message.frame_id),
            "representation": str(message.representation),
            "semantic_labels": bool(message.semantic_labels),
            "grid_size_xy_m": float(message.grid_size_xy_m),
            "revision": int(message.revision),
            "column_count": lengths["grid_i"],
            "array_dtypes": {name: str(value.dtype) for name, value in arrays.items()},
            "content_sha256": str(message.payload_sha256),
            "npz_file_sha256": file_sha256(final_npz),
            "storage": "npz_compressed",
            "source_service": "/alpasim/static_occupancy/get",
        },
    )


class JsonlWriter:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._file: TextIO = path.open("a", encoding="utf-8")
        self._lock = threading.Lock()
        self.count = 0

    def append(self, payload: dict[str, Any]) -> None:
        line = json.dumps(payload, separators=(",", ":"))
        with self._lock:
            self._file.write(line + "\n")
            self.count += 1

    def close(self) -> None:
        with self._lock:
            if not self._file.closed:
                self._file.flush()
                os.fsync(self._file.fileno())
                self._file.close()


@dataclass
class ImageTask:
    frame_index: int
    stamp_ns: int
    frame_id: str
    width: int
    height: int
    encoding: str
    step: int
    data: bytes


class CameraWriter:
    def __init__(
        self,
        camera_name: str,
        output_directory: Path,
        jpeg_quality: int,
        queue_size: int,
    ) -> None:
        self.camera_name = camera_name
        self.output_directory = output_directory
        self.output_directory.mkdir(parents=True, exist_ok=True)
        self.jpeg_quality = int(jpeg_quality)
        self.queue: queue.Queue[ImageTask | None] = queue.Queue(maxsize=int(queue_size))
        self.timestamps_writer = JsonlWriter(output_directory / "timestamps.jsonl")
        self.received_count = 0
        self.saved_count = 0
        self.dropped_queue_full = 0
        self.encode_failures = 0
        self._counter_lock = threading.Lock()
        self._thread = threading.Thread(
            target=self._run,
            name=f"jpeg-writer-{camera_name}",
            daemon=True,
        )
        self._thread.start()

    def submit(self, task: ImageTask) -> bool:
        with self._counter_lock:
            self.received_count += 1
        try:
            self.queue.put_nowait(task)
            return True
        except queue.Full:
            with self._counter_lock:
                self.dropped_queue_full += 1
            return False

    @staticmethod
    def _decode_image(task: ImageTask) -> np.ndarray:
        raw = np.frombuffer(task.data, dtype=np.uint8)
        if task.encoding in ("rgb8", "bgr8"):
            channels = 3
        elif task.encoding in ("rgba8", "bgra8"):
            channels = 4
        elif task.encoding in ("mono8", "8UC1"):
            channels = 1
        else:
            raise ValueError(f"Unsupported image encoding: {task.encoding}")

        required_bytes = task.step * task.height
        if raw.size < required_bytes:
            raise ValueError(f"Image buffer too small: {raw.size} < {required_bytes}")
        rows = raw[:required_bytes].reshape(task.height, task.step)
        pixels = rows[:, : task.width * channels]
        if channels == 1:
            image = pixels.reshape(task.height, task.width)
        else:
            image = pixels.reshape(task.height, task.width, channels)

        if task.encoding == "rgb8":
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        elif task.encoding == "rgba8":
            image = cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
        elif task.encoding == "bgra8":
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        return image

    def _jpeg(self, task: ImageTask) -> bytes:
        if cv2 is None:
            # The bridge already uses Pillow. Keep support for an unmodified
            # Jazzy installation without python3-opencv.
            from io import BytesIO

            from PIL import Image as PillowImage

            modes = {
                "rgb8": ("RGB", "RGB"),
                "bgr8": ("RGB", "BGR"),
                "rgba8": ("RGBA", "RGBA"),
                "bgra8": ("RGBA", "BGRA"),
                "mono8": ("L", "L"),
                "8UC1": ("L", "L"),
            }
            mode, raw = modes[task.encoding]
            image = PillowImage.frombytes(
                mode, (task.width, task.height), task.data, "raw", raw, task.step, 1
            )
            if mode == "RGBA":
                image = image.convert("RGB")
            stream = BytesIO()
            image.save(stream, format="JPEG", quality=self.jpeg_quality)
            return stream.getvalue()
        params = [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]
        success, encoded = cv2.imencode(".jpg", self._decode_image(task), params)
        if not success:
            raise RuntimeError("cv2.imencode returned false")
        return encoded.tobytes()

    def _run(self) -> None:
        while True:
            task = self.queue.get()
            try:
                if task is None:
                    return
                encoded = self._jpeg(task)
                file_name = f"{task.frame_index:06d}.jpg"
                (self.output_directory / file_name).write_bytes(encoded)
                self.timestamps_writer.append(
                    {
                        "frame_index": task.frame_index,
                        "stamp_ns": task.stamp_ns,
                        "frame_id": task.frame_id,
                        "width": task.width,
                        "height": task.height,
                        "encoding": task.encoding,
                        "step": task.step,
                        "image_path": file_name,
                        "jpeg_bytes": len(encoded),
                    }
                )
                with self._counter_lock:
                    self.saved_count += 1
            except Exception as exc:
                with self._counter_lock:
                    if self.encode_failures == 0:
                        print(
                            f"First image write failure on {self.camera_name}: {exc}",
                            file=sys.stderr,
                            flush=True,
                        )
                    self.encode_failures += 1
            finally:
                self.queue.task_done()

    def close(self) -> None:
        self.queue.join()
        self.queue.put(None)
        self._thread.join(timeout=30.0)
        self.timestamps_writer.close()

    def statistics(self) -> dict[str, int]:
        with self._counter_lock:
            return {
                "received_count": self.received_count,
                "saved_count": self.saved_count,
                "dropped_queue_full": self.dropped_queue_full,
                "encode_failures": self.encode_failures,
            }


class RecordingSession:
    def __init__(
        self,
        clip_number: int,
        clip_name: str,
        temporary_directory: Path,
        final_directory: Path,
        jpeg_quality: int,
        image_queue_size: int,
        scene_identity: dict[str, Any] | None = None,
        camera_names: tuple[str, ...] = CAMERA_NAMES,
        version: str = "0.5-batch-scene-identity",
    ) -> None:
        self.scene_identity = dict(scene_identity) if scene_identity else None
        self.interrupted = False
        self.clip_number = clip_number
        self.clip_name = clip_name
        self.temporary_directory = temporary_directory
        self.final_directory = final_directory
        self.started_wall_time = time.time()
        self.closed_wall_time: float | None = None
        self.accepting_messages = True

        for relative in (
            "calibration",
            "cameras",
            "ego",
            "actors",
            "route",
            "map",
        ):
            (temporary_directory / relative).mkdir(parents=True, exist_ok=True)

        self.topic_counts: dict[str, int] = defaultdict(int)
        self.calibrations_saved: set[str] = set()
        self.first_sim_time_ns: int | None = None
        self.last_sim_time_ns: int | None = None
        self.last_executed_stamp_ns: int | None = None
        self.last_executed_message: dict[str, Any] | None = None
        self.camera_frame_indices = {camera_name: 0 for camera_name in camera_names}
        self.jsonl_writers = {
            topic: JsonlWriter(temporary_directory / relative_path)
            for topic, _, relative_path in DYNAMIC_TOPIC_SPECS
        }
        self.executed_writer = JsonlWriter(
            temporary_directory / "ego" / "executed_path_points.jsonl"
        )
        self.camera_writers = {
            camera_name: CameraWriter(
                camera_name,
                temporary_directory / "cameras" / camera_name,
                jpeg_quality,
                image_queue_size,
            )
            for camera_name in camera_names
        }

        self.map_request_started = False
        self.map_request_completed = False
        self.map_request_error: str | None = None
        self.gt_request_started = False
        self.gt_request_completed = False
        self.gt_request_error: str | None = None
        self.map_scene_id: str | None = None
        self.static_occupancy_request_started = False
        self.static_occupancy_request_completed = False
        self.static_occupancy_request_error: str | None = None
        self.static_occupancy_scene_id: str | None = None

        write_json_atomic(
            temporary_directory / "metadata.json",
            {
                "dataset_format_version": version,
                **source_fields(self.scene_identity),
                "identity_file": "scene_identity.json" if self.scene_identity else None,
                "clip_number": clip_number,
                "clip_name": clip_name,
                "status": "recording",
                "image_storage": "JPEG_PER_FRAME",
                "jpeg_quality": jpeg_quality,
                "save_all_received_frames": True,
                "camera_names": list(camera_names),
                "created_wall_time_unix": self.started_wall_time,
            },
        )

        if self.scene_identity is not None:
            atomic_json(
                temporary_directory / "scene_identity.json",
                {
                    **self.scene_identity,
                    "state": "recording",
                    "clip_id": clip_name,
                    "scene_verified": False,
                },
            )

    def camera_statistics(self) -> dict[str, dict[str, int]]:
        return {
            name: writer.statistics() for name, writer in self.camera_writers.items()
        }

    def close_writers(self) -> None:
        self.accepting_messages = False
        for writer in self.camera_writers.values():
            writer.close()
        for writer in self.jsonl_writers.values():
            writer.close()
        self.executed_writer.close()


class DatasetBatchRecorder(Node):
    camera_names = CAMERA_NAMES
    version = "0.5-batch-scene-identity"
    request_filtered_static = True
    calibration_key = "all_four_calibrations"
    images_key = "all_four_cameras_saved_images"

    def __init__(self) -> None:
        super().__init__("alpasim_data_batch_recorder")

        self.declare_parameter("output_root", "")
        self.declare_parameter("require_scene_identity", True)
        self.declare_parameter("clip_prefix", "test_clip_")
        self.declare_parameter("jpeg_quality", 90)
        self.declare_parameter("image_queue_size", 64)
        self.declare_parameter("report_period_sec", 5.0)
        self.declare_parameter("gt_service_duration_sec", 3600)
        self.declare_parameter(
            "static_occupancy_service",
            "/alpasim/static_occupancy/get",
        )

        configured_output_root = str(self.get_parameter("output_root").value).strip()
        if not configured_output_root:
            raise ValueError(
                "output_root is empty. Pass --ros-args -p output_root:=/absolute/output/path"
            )
        self.output_root = Path(configured_output_root).expanduser()
        if not self.output_root.is_absolute():
            raise ValueError("output_root must be an absolute path")
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.clip_prefix = str(self.get_parameter("clip_prefix").value)
        self.jpeg_quality = int(self.get_parameter("jpeg_quality").value)
        self.image_queue_size = int(self.get_parameter("image_queue_size").value)
        self.report_period_sec = float(self.get_parameter("report_period_sec").value)
        self.gt_service_duration_sec = int(
            self.get_parameter("gt_service_duration_sec").value
        )
        self.static_occupancy_service = str(
            self.get_parameter("static_occupancy_service").value
        )

        self.require_scene_identity = bool(
            self.get_parameter("require_scene_identity").value
        )
        self.output_root = self.output_root.resolve()
        self._recorder_lease = ExclusiveLease(
            control_dir(self.output_root) / "recorder.lock"
        ).acquire()
        self._recorder_instance = str(uuid.uuid4())
        self._completed_clips = scan_complete_clips(
            self.output_root,
            clip_prefix=self.clip_prefix,
            require_identity=self.require_scene_identity,
        )
        self._completed_by_scene = {
            row["scene_id"]: row for row in self._completed_clips
        }
        write_scene_index(self.output_root, self._completed_clips)
        self._finalizing_recording = None
        self._heartbeat_stop = threading.Event()
        self._lifecycle_lock = threading.RLock()
        self._subscription_handles: list[Any] = []
        self._session: RecordingSession | None = None
        self._last_clip_active = False
        self._calibration_cache: dict[str, dict[str, Any]] = {}

        self.sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        self.reliable_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=20,
        )
        self.transient_local_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self._camera_groups = {
            camera_name: MutuallyExclusiveCallbackGroup()
            for camera_name in self.camera_names
        }
        self._create_subscriptions()

        self.map_client = self.create_client(
            GetVectorMap, "/alpasim/map/get_vector_map"
        )
        self.gt_client = self.create_client(
            GetGroundTruthEgoTrajectory,
            "/alpasim/navigation/get_ground_truth_ego_trajectory",
        )
        self.static_occupancy_client = self.create_client(
            GetStaticOccupancy,
            self.static_occupancy_service,
        )
        self.service_timer = self.create_timer(0.5, self._try_service_requests)
        self.report_timer = self.create_timer(
            self.report_period_sec, self._log_progress
        )

        self.get_logger().info(
            "Batch recorder ready; waiting for false -> true on "
            "/alpasim/simulation/clip_active"
        )

        self._write_ready_file()
        self._heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop,
            name="capture-recorder-heartbeat",
            daemon=True,
        )
        self._heartbeat_thread.start()

    def _write_ready_file(self, closed=False):
        session = self._session
        active = session.scene_identity if session else None
        atomic_json(
            control_dir(self.output_root) / "recorder_ready.json",
            {
                "identity_format": FORMAT,
                "recorder_version": self.version,
                "output_root": str(self.output_root),
                "recorder_instance": self._recorder_instance,
                "status": (
                    "closed"
                    if closed
                    else (
                        "finalizing"
                        if self._finalizing_recording
                        else "recording" if session else "ready"
                    )
                ),
                "active_recording_uuid": (
                    active["recording_uuid"] if active else self._finalizing_recording
                ),
                "heartbeat_unix": time.time(),
                "require_scene_identity": self.require_scene_identity,
            },
        )

    def _heartbeat_loop(self):
        # Independent of /clock: the batch checks readiness before simulation.
        while not self._heartbeat_stop.wait(1.0):
            try:
                self._write_ready_file()
            except OSError as exc:
                self.get_logger().error(f"Recorder heartbeat write failed: {exc}")

    def close_capture_protocol(self):
        self._heartbeat_stop.set()
        self._heartbeat_thread.join(timeout=3.0)
        try:
            self._write_ready_file(closed=True)
        finally:
            self._recorder_lease.close()

    def _stream_qos(self, topic):
        return self.reliable_qos

    def _create_subscriptions(self) -> None:
        self._subscription_handles.append(
            self.create_subscription(
                Bool,
                "/alpasim/simulation/clip_active",
                self._clip_active_callback,
                self.reliable_qos,
            )
        )
        self._subscription_handles.append(
            self.create_subscription(
                Clock, "/clock", self._clock_callback, self._stream_qos("/clock")
            )
        )
        self._subscription_handles.append(
            self.create_subscription(
                EgoTrajectory,
                "/alpasim/ego/executed_path",
                self._executed_path_callback,
                self.reliable_qos,
            )
        )

        for camera_name in self.camera_names:
            image_topic = f"/alpasim/camera/{camera_name}/image"
            calibration_topic = f"/alpasim/camera/{camera_name}/calibration"
            self._subscription_handles.append(
                self.create_subscription(
                    Image,
                    image_topic,
                    lambda msg, name=camera_name, topic=image_topic: (
                        self._image_callback(msg, name, topic)
                    ),
                    self.sensor_qos,
                    callback_group=self._camera_groups[camera_name],
                )
            )
            self._subscription_handles.append(
                self.create_subscription(
                    String,
                    calibration_topic,
                    lambda msg, name=camera_name, topic=calibration_topic: (
                        self._calibration_callback(msg, name, topic)
                    ),
                    self.transient_local_qos,
                )
            )

        for topic, message_type, _ in DYNAMIC_TOPIC_SPECS:
            self._subscription_handles.append(
                self.create_subscription(
                    message_type,
                    topic,
                    lambda msg, topic_name=topic: (
                        self._dynamic_message_callback(msg, topic_name)
                    ),
                    self._stream_qos(topic),
                )
            )

    def _allocate_clip_directory(
        self,
    ) -> tuple[int, str, Path, Path]:
        pattern = re.compile(rf"^{re.escape(self.clip_prefix)}(\d+)(?:\.tmp)?$")
        used_numbers: set[int] = set()
        for path in self.output_root.iterdir():
            if not path.is_dir():
                continue
            match = pattern.fullmatch(path.name)
            if match:
                used_numbers.add(int(match.group(1)))

        number = 1
        while number in used_numbers:
            number += 1

        while True:
            name = f"{self.clip_prefix}{number:03d}"
            temporary = self.output_root / f"{name}.tmp"
            final = self.output_root / name
            try:
                temporary.mkdir(exist_ok=False)
            except FileExistsError:
                number += 1
                continue
            if final.exists():
                temporary.rmdir()
                number += 1
                continue
            return number, name, temporary, final

    def _clip_active_callback(self, msg: Bool) -> None:
        new_state = bool(msg.data)
        with self._lifecycle_lock:
            previous_state = self._last_clip_active
            self._last_clip_active = new_state

        if not previous_state and new_state:
            self._start_session()
        elif previous_state and not new_state:
            self._stop_session()

    def _start_session(self) -> None:
        with self._lifecycle_lock:
            if self._session is not None:
                self.get_logger().warning(
                    "Start edge ignored because a session is already active"
                )
                return
            identity = None
            if self.require_scene_identity:
                try:
                    identity = read_active_identity(
                        self.output_root, self._recorder_instance
                    )
                except (OSError, ValueError, RuntimeError) as exc:
                    self.get_logger().error(f"Recording rejected: {exc}")
                    return
                existing = self._completed_by_scene.get(identity["scene_id"])
                if existing is not None:
                    write_receipt(
                        self.output_root,
                        identity,
                        "duplicate",
                        clip_id=existing["clip_id"],
                        error="Logical scene already has a completed clip",
                    )
                    self.get_logger().warning(
                        f"Duplicate scene skipped: {identity['scene_id']} "
                        f"already recorded as {existing['clip_id']}"
                    )
                    return
            number, name, temporary, final = self._allocate_clip_directory()
            self._session = RecordingSession(
                number,
                name,
                temporary,
                final,
                self.jpeg_quality,
                self.image_queue_size,
                scene_identity=identity,
                camera_names=self.camera_names,
                version=self.version,
            )

            for camera_name, calibration in self._calibration_cache.items():
                write_json_atomic(
                    self._session.temporary_directory
                    / "calibration"
                    / f"{camera_name}.json",
                    calibration,
                )
                self._session.calibrations_saved.add(camera_name)

            self.get_logger().info(
                f"Started recording {name}: {temporary}; "
                f"scene_id={identity['scene_id'] if identity else 'unmanaged'}; "
                f"artifact_uuid={identity['artifact_uuid'] if identity else 'unknown'}"
            )

    def _stop_session(self) -> None:
        with self._lifecycle_lock:
            session = self._session
            if session is None:
                return
            session.accepting_messages = False
            self._session = None

        self.get_logger().info(f"Stopping {session.clip_name}; flushing writers...")
        self._finalizing_recording = (
            session.scene_identity["recording_uuid"]
            if session.scene_identity
            else "unmanaged"
        )
        try:
            self._finalize_session(session)
        finally:
            self._finalizing_recording = None

    def _clock_callback(self, msg: Clock) -> None:
        with self._lifecycle_lock:
            session = self._session
            if session is None or not session.accepting_messages:
                return
            stamp_ns = stamp_to_ns(msg.clock)
            session.topic_counts["/clock"] += 1
            if session.first_sim_time_ns is None:
                session.first_sim_time_ns = stamp_ns
            session.last_sim_time_ns = stamp_ns

    def _calibration_callback(
        self,
        msg: String,
        camera_name: str,
        topic: str,
    ) -> None:
        try:
            calibration = json.loads(msg.data)
        except json.JSONDecodeError as exc:
            self.get_logger().error(
                f"Invalid calibration JSON for {camera_name}: {exc}"
            )
            return

        with self._lifecycle_lock:
            # Calibration belongs to the recorder, not only one session.
            self._calibration_cache[camera_name] = calibration

            session = self._session
            if session is None or not session.accepting_messages:
                return

            session.topic_counts[topic] += 1

            if camera_name in session.calibrations_saved:
                return

            write_json_atomic(
                session.temporary_directory / "calibration" / f"{camera_name}.json",
                calibration,
            )
            session.calibrations_saved.add(camera_name)

    def _image_callback(
        self,
        msg: Image,
        camera_name: str,
        topic: str,
    ) -> None:
        with self._lifecycle_lock:
            session = self._session
            if session is None or not session.accepting_messages:
                return
            frame_index = session.camera_frame_indices[camera_name]
            session.camera_frame_indices[camera_name] += 1
            session.topic_counts[topic] += 1
            task = ImageTask(
                frame_index=frame_index,
                stamp_ns=stamp_to_ns(msg.header.stamp),
                frame_id=msg.header.frame_id,
                width=int(msg.width),
                height=int(msg.height),
                encoding=msg.encoding,
                step=int(msg.step),
                data=bytes(msg.data),
            )
            accepted = session.camera_writers[camera_name].submit(task)
        if not accepted:
            self.get_logger().warning(
                f"Image queue full for {camera_name}; frame dropped"
            )

    def _dynamic_message_callback(
        self,
        msg: Any,
        topic: str,
    ) -> None:
        payload = {
            "topic": topic,
            "message": ros_message_to_dict(msg),
        }
        with self._lifecycle_lock:
            session = self._session
            if session is None or not session.accepting_messages:
                return
            session.topic_counts[topic] += 1
            session.jsonl_writers[topic].append(payload)

    def _executed_path_callback(self, msg: EgoTrajectory) -> None:
        message_dict = ros_message_to_dict(msg)
        with self._lifecycle_lock:
            session = self._session
            if session is None or not session.accepting_messages:
                return
            topic = "/alpasim/ego/executed_path"
            session.topic_counts[topic] += 1
            for point, point_dict in zip(msg.points, message_dict["points"]):
                point_stamp_ns = stamp_to_ns(point.stamp)
                if (
                    session.last_executed_stamp_ns is None
                    or point_stamp_ns > session.last_executed_stamp_ns
                ):
                    session.executed_writer.append(point_dict)
                    session.last_executed_stamp_ns = point_stamp_ns
            session.last_executed_message = message_dict

    def _try_service_requests(self) -> None:
        with self._lifecycle_lock:
            session = self._session
            if session is None or not session.accepting_messages:
                return

            if not session.map_request_started and self.map_client.service_is_ready():
                session.map_request_started = True
                request = GetVectorMap.Request()
                request.requested_scene_id = (
                    session.scene_identity["scene_id"] if session.scene_identity else ""
                )
                request.known_revision = 0
                future = self.map_client.call_async(request)
                future.add_done_callback(
                    lambda result, target=session: (
                        self._handle_map_response(result, target)
                    )
                )

            if (
                session.map_request_completed
                and self.request_filtered_static
                and not session.static_occupancy_request_started
                and self.static_occupancy_client.service_is_ready()
            ):
                session.static_occupancy_request_started = True
                request = GetStaticOccupancy.Request()
                request.requested_scene_id = session.map_scene_id or ""
                request.known_revision = 0
                future = self.static_occupancy_client.call_async(request)
                future.add_done_callback(
                    lambda result, target=session: (
                        self._handle_static_occupancy_response(result, target)
                    )
                )
            if (
                session.first_sim_time_ns is not None
                and session.map_request_completed
                and not session.gt_request_started
                and self.gt_client.service_is_ready()
            ):
                session.gt_request_started = True
                request = GetGroundTruthEgoTrajectory.Request()
                request.reference_stamp = ns_to_time(session.first_sim_time_ns)
                request.future_duration = Duration(
                    sec=self.gt_service_duration_sec, nanosec=0
                )
                request.sampling_interval = Duration(sec=0, nanosec=0)
                request.max_points = 0
                request.known_revision = 0
                future = self.gt_client.call_async(request)
                future.add_done_callback(
                    lambda result, target=session: (
                        self._handle_gt_response(result, target)
                    )
                )

    def _handle_map_response(
        self,
        future: Any,
        session: RecordingSession,
    ) -> None:
        with self._lifecycle_lock:
            if self._session is not session or not session.accepting_messages:
                return
            try:
                response = future.result()
                if not response.success:
                    raise RuntimeError(response.message)
                if response.not_modified:
                    raise RuntimeError(
                        "Map service returned not_modified without local cache"
                    )
                actual_scene = str(response.vector_map.scene_id)
                if (
                    session.scene_identity is not None
                    and actual_scene != session.scene_identity["scene_id"]
                ):
                    raise ValueError(
                        f"Map belongs to {actual_scene}, expected "
                        f"{session.scene_identity['scene_id']}; waiting for the current map"
                    )
                write_json_atomic(
                    session.temporary_directory / "map" / "vector_map.json",
                    ros_message_to_dict(response.vector_map),
                )
                session.map_scene_id = str(response.vector_map.scene_id)
                session.map_request_completed = True
                session.map_request_error = None
            except Exception as exc:
                if session.map_request_error != str(exc):
                    self.get_logger().warning(
                        f"Vector map not ready for {session.clip_name}: {exc}"
                    )
                session.map_request_error = str(exc)
                session.map_request_started = False

    def _handle_static_occupancy_response(
        self,
        future: Any,
        session: RecordingSession,
    ) -> None:
        with self._lifecycle_lock:
            if self._session is not session or not session.accepting_messages:
                return
            try:
                response = future.result()
                if not response.success:
                    raise RuntimeError(response.message)
                if response.not_modified:
                    raise RuntimeError(
                        "Static occupancy service returned not_modified "
                        "without local cache"
                    )
                message = response.static_occupancy
                if session.scene_identity is not None:
                    if str(message.scene_id) != session.scene_identity["scene_id"]:
                        raise ValueError("Static occupancy belongs to another scene")
                    if (
                        str(message.scene_uuid)
                        != session.scene_identity["artifact_uuid"]
                    ):
                        raise ValueError(
                            "Static occupancy artifact UUID differs from selected catalog artifact"
                        )
                save_static_occupancy_atomic(
                    session.temporary_directory / "static_occupancy",
                    message,
                )
                session.static_occupancy_scene_id = str(message.scene_id)
                session.static_occupancy_request_completed = True
                session.static_occupancy_request_error = None
                self.get_logger().info(
                    "Saved filtered static occupancy for "
                    f"{session.clip_name}: scene={message.scene_id}, "
                    f"columns={len(message.grid_i)}"
                )
            except Exception as exc:
                with self._lifecycle_lock:
                    if self._session is session and session.accepting_messages:
                        session.static_occupancy_request_started = False
                session.static_occupancy_request_error = str(exc)
                self.get_logger().warning(
                    "Filtered static occupancy is not ready for "
                    f"{session.clip_name}; will retry: {exc}"
                )

    def _handle_gt_response(
        self,
        future: Any,
        session: RecordingSession,
    ) -> None:
        with self._lifecycle_lock:
            if self._session is not session or not session.accepting_messages:
                return
            try:
                response = future.result()
                if not response.success:
                    raise RuntimeError(response.message)
                if response.not_modified:
                    raise RuntimeError(
                        "GT service returned not_modified without local cache"
                    )
                write_json_atomic(
                    session.temporary_directory
                    / "ego"
                    / "complete_recording_ground_truth.json",
                    {
                        "revision": int(response.revision),
                        "recording_start_stamp": ros_message_to_dict(
                            response.recording_start_stamp
                        ),
                        "recording_end_stamp": ros_message_to_dict(
                            response.recording_end_stamp
                        ),
                        "trajectory": ros_message_to_dict(response.trajectory),
                    },
                )
                session.gt_request_completed = True
                session.gt_request_error = None
            except Exception as exc:
                if session.gt_request_error != str(exc):
                    self.get_logger().warning(
                        f"GT not ready for {session.clip_name}: {exc}"
                    )
                session.gt_request_error = str(exc)
                session.gt_request_started = False

    def _build_validation(
        self,
        session: RecordingSession,
    ) -> dict[str, Any]:
        camera_stats = session.camera_statistics()
        checks = {
            self.calibration_key: (
                set(session.calibrations_saved) == set(self.camera_names)
            ),
            self.images_key: all(
                stats["saved_count"] > 0 for stats in camera_stats.values()
            ),
            "no_camera_queue_drops": all(
                stats["dropped_queue_full"] == 0 for stats in camera_stats.values()
            ),
            "no_camera_encode_failures": all(
                stats["encode_failures"] == 0 for stats in camera_stats.values()
            ),
            "has_clock": session.topic_counts.get("/clock", 0) > 0,
            "has_ego_state": session.topic_counts.get("/alpasim/ego_state", 0) > 0,
            "has_executed_path": session.topic_counts.get(
                "/alpasim/ego/executed_path", 0
            )
            > 0,
            "has_actor_current": session.topic_counts.get("/alpasim/actors/current", 0)
            > 0,
            "has_navigation_route": session.topic_counts.get(
                "/alpasim/route/model_input", 0
            )
            > 0,
            "has_vector_map": session.map_request_completed,
            "has_filtered_static_occupancy": (
                session.static_occupancy_request_completed
            ),
            "static_occupancy_scene_matches_map": (
                session.static_occupancy_request_completed
                and session.map_request_completed
                and session.static_occupancy_scene_id == session.map_scene_id
            ),
            "has_complete_gt_service": session.gt_request_completed,
        }
        checks.update(
            {
                "recording_finished_normally": not session.interrupted,
                "has_source_scene_identity": session.scene_identity is not None,
                "source_scene_matches_map": (
                    session.scene_identity is not None
                    and session.map_request_completed
                    and session.map_scene_id == session.scene_identity["scene_id"]
                ),
                "unique_source_scene": (
                    session.scene_identity is not None
                    and session.scene_identity["scene_id"]
                    not in self._completed_by_scene
                ),
            }
        )
        required = (
            self.calibration_key,
            self.images_key,
            "no_camera_queue_drops",
            "no_camera_encode_failures",
            "has_clock",
            "has_ego_state",
            "has_executed_path",
            "has_actor_current",
            "has_navigation_route",
            "has_vector_map",
            "recording_finished_normally",
        )
        if self.require_scene_identity:
            required += (
                "has_source_scene_identity",
                "source_scene_matches_map",
                "unique_source_scene",
            )
        return {
            "valid": all(checks[name] for name in required),
            "checks": checks,
            "required_checks": list(required),
            "camera_statistics": camera_stats,
            "topic_counts": dict(session.topic_counts),
            "calibrations_saved": sorted(session.calibrations_saved),
            "first_sim_time_ns": session.first_sim_time_ns,
            "last_sim_time_ns": session.last_sim_time_ns,
            "sim_duration_sec": (
                (session.last_sim_time_ns - session.first_sim_time_ns) / 1e9
                if session.first_sim_time_ns is not None
                and session.last_sim_time_ns is not None
                else None
            ),
            "map_service_error": session.map_request_error,
            "static_occupancy_service_error": (session.static_occupancy_request_error),
            "static_occupancy_scene_id": session.static_occupancy_scene_id,
            "map_scene_id": session.map_scene_id,
            **source_fields(session.scene_identity),
            "gt_service_error": session.gt_request_error,
        }

    def _finalize_session(self, session: RecordingSession) -> None:
        session.close_writers()
        if session.last_executed_message is not None:
            write_json_atomic(
                session.temporary_directory / "ego" / "executed_path_final.json",
                session.last_executed_message,
            )

        session.closed_wall_time = time.time()
        validation = self._build_validation(session)
        write_json_atomic(
            session.temporary_directory / "validation.json",
            validation,
        )
        write_json_atomic(
            session.temporary_directory / "metadata.json",
            {
                "dataset_format_version": self.version,
                **source_fields(session.scene_identity),
                "identity_file": (
                    "scene_identity.json" if session.scene_identity else None
                ),
                "clip_number": session.clip_number,
                "clip_name": session.clip_name,
                "status": ("complete" if validation["valid"] else "invalid"),
                "image_storage": "JPEG_PER_FRAME",
                "jpeg_quality": self.jpeg_quality,
                "save_all_received_frames": True,
                "camera_names": list(self.camera_names),
                "created_wall_time_unix": session.started_wall_time,
                "closed_wall_time_unix": session.closed_wall_time,
                "validation_file": "validation.json",
            },
        )

        identity = session.scene_identity
        if identity is not None:
            atomic_json(
                session.temporary_directory / "scene_identity.json",
                {
                    **identity,
                    "state": "complete" if validation["valid"] else "invalid",
                    "clip_id": session.clip_name,
                    "scene_verified": bool(
                        validation["checks"]["source_scene_matches_map"]
                    ),
                    "map_scene_id": session.map_scene_id,
                    "first_sim_time_ns": session.first_sim_time_ns,
                    "last_sim_time_ns": session.last_sim_time_ns,
                },
            )
        if validation["valid"]:
            session.temporary_directory.replace(session.final_directory)
            if identity is not None:
                row = {
                    "clip_id": session.clip_name,
                    **source_fields(identity),
                    "first_sim_time_ns": session.first_sim_time_ns,
                    "last_sim_time_ns": session.last_sim_time_ns,
                }
                self._completed_clips.append(row)
                self._completed_by_scene[identity["scene_id"]] = row
                write_scene_index(self.output_root, self._completed_clips)
                write_receipt(
                    self.output_root,
                    identity,
                    "complete",
                    clip_id=session.clip_name,
                    first_sim_time_ns=session.first_sim_time_ns,
                    last_sim_time_ns=session.last_sim_time_ns,
                )
            self.get_logger().info(
                f"Finalized {session.clip_name}: {session.final_directory}"
            )
        else:
            if identity is not None:
                write_receipt(
                    self.output_root,
                    identity,
                    "invalid",
                    clip_id=session.clip_name,
                    failed_checks=[
                        key
                        for key in validation["required_checks"]
                        if not validation["checks"][key]
                    ],
                )
            self.get_logger().warning(
                f"Validation failed for {session.clip_name}; retained "
                f"temporary data: {session.temporary_directory}"
            )

    def _log_progress(self) -> None:
        with self._lifecycle_lock:
            session = self._session
            if session is None:
                return
            stats = session.camera_statistics()
            self.get_logger().info(
                f"Recording {session.clip_name}: cameras={stats}, "
                f"map={session.map_request_completed}, "
                f"static_occupancy="
                f"{session.static_occupancy_request_completed}, "
                f"complete_gt={session.gt_request_completed}"
            )

    def shutdown_active_session(self) -> None:
        with self._lifecycle_lock:
            session = self._session
            if session is None:
                return
            session.accepting_messages = False
            self._session = None
        self.get_logger().warning(
            f"Node shutdown while {session.clip_name} was active; "
            "finalizing received data."
        )
        session.interrupted = True
        self._finalize_session(session)


def default_config_path() -> Path:
    return (
        Path(get_package_share_directory("alpasim_dataset_tools"))
        / "config"
        / "data_batch_recorder.yaml"
    )


def recorder_ros_arguments(command_line: list[str]) -> list[str]:
    """Insert defaults into one ROS argument group; later CLI values win."""
    result = list(command_line)
    if any(
        value == "--params-file" or value.startswith("--params-file=")
        for value in result
    ):
        return result
    config_path = default_config_path()
    if not config_path.is_file():
        raise FileNotFoundError(
            f"Default recorder configuration not found: {config_path}"
        )
    defaults = ["--params-file", str(config_path)]
    if "--ros-args" in result:
        index = result.index("--ros-args") + 1
        result[index:index] = defaults
    else:
        result.extend(["--ros-args", *defaults])
    return result


def main(args: list[str] | None = None, *, recorder_class=DatasetBatchRecorder) -> None:
    if args is None:
        args = recorder_ros_arguments(list(sys.argv[1:]))
    rclpy.init(args=args)

    node = recorder_class()

    executor = MultiThreadedExecutor(num_threads=len(node.camera_names) + 6)
    executor.add_node(node)

    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown_active_session()
        node.close_capture_protocol()

        executor.remove_node(node)

        executor.shutdown(timeout_sec=10.0)

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
