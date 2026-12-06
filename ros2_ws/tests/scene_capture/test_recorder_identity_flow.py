"""Exercise the actual recorder callbacks/writers with ROS message/node shells."""

import importlib
import json
from pathlib import Path
import sys
import types
from types import SimpleNamespace as NS
import uuid

import pytest
from conftest import ci, make_identity, SCENE_A, SCENE_B, ART_A


def install_ros(monkeypatch, params):
    logs = []

    class Message:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class Future:
        def __init__(self, value):
            self.value = value

        def result(self):
            return self.value

        def add_done_callback(self, callback):
            callback(self)

    class Client:
        def __init__(self, name):
            self.name = name
            self.replies = []
            self.requests = []

        def service_is_ready(self):
            return bool(self.replies)

        def call_async(self, request):
            self.requests.append(request)
            return Future(self.replies.pop(0))

    class Node:
        def __init__(self, name):
            self.params = dict(params)
            self.clients = {}

        def declare_parameter(self, name, value):
            self.params.setdefault(name, value)

        def get_parameter(self, name):
            return NS(value=self.params[name])

        def get_logger(self):
            return NS(
                **{
                    key: (lambda message, key=key: logs.append((key, message)))
                    for key in ("info", "warning", "error")
                }
            )

        def create_subscription(self, *args, **kwargs):
            return object()

        def create_timer(self, *args, **kwargs):
            return object()

        def create_client(self, kind, name):
            client = Client(name)
            self.clients[name] = client
            return client

    def convert(value):
        if isinstance(value, dict):
            return {k: convert(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [convert(v) for v in value]
        if hasattr(value, "__dict__"):
            return {k: convert(v) for k, v in vars(value).items()}
        return value

    specs = {
        "rclpy": {},
        "rclpy.node": {"Node": Node},
        "rclpy.callback_groups": {"MutuallyExclusiveCallbackGroup": Message},
        "rclpy.executors": {"MultiThreadedExecutor": Message},
        "rclpy.qos": {
            "QoSProfile": Message,
            "ReliabilityPolicy": NS(RELIABLE=1, BEST_EFFORT=2),
            "DurabilityPolicy": NS(VOLATILE=1, TRANSIENT_LOCAL=2),
            "HistoryPolicy": NS(KEEP_LAST=1),
        },
        "ament_index_python": {},
        "ament_index_python.packages": {
            "get_package_share_directory": lambda name: "/not-used"
        },
        "rosidl_runtime_py": {},
        "rosidl_runtime_py.convert": {"message_to_ordereddict": convert},
        "alpasim_msgs": {},
        "alpasim_msgs.msg": {
            key: Message
            for key in (
                "ActorStateArray",
                "ActorTrajectoryArray",
                "EgoState",
                "EgoTrajectory",
                "Route",
            )
        },
        "alpasim_msgs.srv": {
            key: NS(Request=Message)
            for key in (
                "GetGroundTruthEgoTrajectory",
                "GetStaticOccupancy",
                "GetVectorMap",
            )
        },
        "builtin_interfaces": {},
        "builtin_interfaces.msg": {"Duration": Message, "Time": Message},
        "rosgraph_msgs": {},
        "rosgraph_msgs.msg": {"Clock": Message},
        "sensor_msgs": {},
        "sensor_msgs.msg": {"Image": Message},
        "std_msgs": {},
        "std_msgs.msg": {"Bool": Message, "String": Message},
    }
    for name, fields in specs.items():
        module = types.ModuleType(name)
        for key, value in fields.items():
            setattr(module, key, value)
        monkeypatch.setitem(sys.modules, name, module)
    name = "alpasim_dataset_tools.data_batch_recorder"
    monkeypatch.delitem(sys.modules, name, raising=False)
    module = importlib.import_module(name)
    return module, logs, Future


@pytest.fixture
def node_setup(tmp_path, monkeypatch):
    root = tmp_path / "collection"
    module, logs, future = install_ros(monkeypatch, dict(output_root=str(root)))
    node = module.DatasetBatchRecorder()
    lease = ci.ExclusiveLease(ci.control_dir(root) / "batch.lock").acquire()
    identity = make_identity(instance=node._recorder_instance)
    ci.atomic_json(ci.active_path(root), identity)
    yield node, module, identity, logs, future
    node.shutdown_active_session()
    node.close_capture_protocol()
    lease.close()


def feed_complete_clip(node, module):
    for camera in module.CAMERA_NAMES:
        node._calibration_callback(
            NS(data=json.dumps({"camera": camera})), camera, "calibration"
        )
    node._clip_active_callback(NS(data=True))
    assert node._session is not None
    for second in (1, 2):
        stamp = NS(sec=second, nanosec=0)
        node._clock_callback(NS(clock=stamp))
    for topic in (
        "/alpasim/ego_state",
        "/alpasim/actors/current",
        "/alpasim/route/model_input",
    ):
        node._dynamic_message_callback(NS(data="observed"), topic)
    point = NS(stamp=NS(sec=1, nanosec=0), position=NS(x=0.0, y=0.0, z=0.0))
    node._executed_path_callback(NS(points=[point]))
    for camera in module.CAMERA_NAMES:
        image = NS(
            header=NS(stamp=NS(sec=1, nanosec=0), frame_id="camera"),
            height=8,
            width=8,
            encoding="rgb8",
            step=24,
            data=bytes([255, 0, 0]) * 64,
        )
        node._image_callback(image, camera, "image")


def accept_current_map(node, scene=SCENE_A):
    client = node.map_client
    client.replies.append(
        NS(success=True, not_modified=False, vector_map=NS(scene_id=scene))
    )
    node._try_service_requests()


def test_actual_clip_writers_persist_identity_index_and_receipt(node_setup):
    node, module, identity, logs, future = node_setup
    feed_complete_clip(node, module)
    initial = ci.read_json(node.output_root / "test_clip_001.tmp/scene_identity.json")
    assert initial["scene_id"] == SCENE_A and initial["artifact_uuid"] == ART_A
    assert initial["state"] == "recording" and initial["scene_verified"] is False
    accept_current_map(node)
    assert node.map_client.requests[0].requested_scene_id == SCENE_A
    node._clip_active_callback(NS(data=False))
    root = node.output_root
    assert not (root / "test_clip_001.tmp").exists()
    assert len(list((root / "test_clip_001/cameras").rglob("*.jpg"))) == 4
    metadata = ci.read_json(root / "test_clip_001/metadata.json")
    assert metadata["scene_id"] == SCENE_A and metadata["artifact_uuid"] == ART_A
    assert ci.read_json(root / "test_clip_001/validation.json")["valid"] is True
    receipt = ci.read_json(ci.receipt_path(root, identity["recording_uuid"]))
    assert receipt["status"] == "complete" and receipt["clip_id"] == "test_clip_001"
    assert (root / "scene_index.csv").is_file()
    assert ci.scan_complete_clips(root)[0]["scene_id"] == SCENE_A
    assert any(SCENE_A in message for _, message in logs)
    # A delayed response cannot recreate the old temporary directory.
    old_session = NS(accepting_messages=False)
    node._handle_map_response(
        future(NS(success=True, not_modified=False, vector_map=NS(scene_id=SCENE_B))),
        old_session,
    )
    assert not (root / "test_clip_001.tmp").exists()


def test_stale_map_is_retried_and_never_written_into_clip(node_setup):
    node, module, identity, logs, future = node_setup
    feed_complete_clip(node, module)
    accept_current_map(node, SCENE_B)
    assert not node._session.map_request_completed
    assert node._session.map_request_started is False
    assert not (node.output_root / "test_clip_001.tmp/map/vector_map.json").exists()
    accept_current_map(node, SCENE_A)
    assert node._session.map_request_completed
    assert node._session.map_request_error is None
    node._clip_active_callback(NS(data=False))
    assert (
        ci.read_json(node.output_root / "test_clip_001/map/vector_map.json")["scene_id"]
        == SCENE_A
    )


def test_missing_current_map_keeps_invalid_tmp_and_reports_failure(node_setup):
    node, module, identity, logs, future = node_setup
    feed_complete_clip(node, module)
    accept_current_map(node, SCENE_B)
    node._clip_active_callback(NS(data=False))
    assert not (node.output_root / "test_clip_001").exists()
    assert (node.output_root / "test_clip_001.tmp").is_dir()
    receipt = ci.read_json(
        ci.receipt_path(node.output_root, identity["recording_uuid"])
    )
    assert receipt["status"] == "invalid"
    assert "source_scene_matches_map" in receipt["failed_checks"]


def test_duplicate_scene_is_not_allocated_a_second_clip(node_setup):
    node, module, identity, logs, future = node_setup
    feed_complete_clip(node, module)
    accept_current_map(node)
    node._clip_active_callback(NS(data=False))
    second = make_identity(instance=node._recorder_instance)
    ci.atomic_json(ci.active_path(node.output_root), second)
    node._clip_active_callback(NS(data=True))
    assert node._session is None
    assert not (node.output_root / "test_clip_002.tmp").exists()
    assert (
        ci.read_json(ci.receipt_path(node.output_root, second["recording_uuid"]))[
            "status"
        ]
        == "duplicate"
    )
    node._clip_active_callback(NS(data=False))


def test_interrupted_recording_is_not_accepted_as_complete(node_setup):
    node, module, identity, logs, future = node_setup
    feed_complete_clip(node, module)
    accept_current_map(node)
    node.shutdown_active_session()
    assert not (node.output_root / "test_clip_001").exists()
    validation = ci.read_json(node.output_root / "test_clip_001.tmp/validation.json")
    assert validation["checks"]["recording_finished_normally"] is False
    assert (
        ci.read_json(ci.receipt_path(node.output_root, identity["recording_uuid"]))[
            "status"
        ]
        == "invalid"
    )


def test_explicit_output_root_works_with_no_path_environment(tmp_path, monkeypatch):
    monkeypatch.delenv("NUREC_DATA_ROOT", raising=False)
    monkeypatch.delenv("ALPASIM_ROOT", raising=False)
    module, _, _ = install_ros(
        monkeypatch, dict(output_root=str(tmp_path / "explicit"))
    )
    node = module.DatasetBatchRecorder()
    assert node.output_root == tmp_path / "explicit"
    assert ci.recorder_ready(node.output_root)["status"] == "ready"
    node.close_capture_protocol()
    monkeypatch.setenv("NUREC_DATA_ROOT", str(tmp_path / "legacy"))
    module, _, _ = install_ros(monkeypatch, {})
    with pytest.raises(ValueError, match="output_root is empty"):
        module.DatasetBatchRecorder()
    assert not (tmp_path / "legacy").exists()


def test_map_callback_and_clip_close_cannot_race_to_recreate_tmp(
    node_setup, monkeypatch
):
    import threading

    node, module, identity, logs, future = node_setup
    feed_complete_clip(node, module)
    entered, release = threading.Event(), threading.Event()
    original = module.ros_message_to_dict

    def paused_conversion(value):
        if hasattr(value, "scene_id"):
            entered.set()
            assert release.wait(2)
        return original(value)

    monkeypatch.setattr(module, "ros_message_to_dict", paused_conversion)
    session = node._session
    response = future(
        NS(success=True, not_modified=False, vector_map=NS(scene_id=SCENE_A))
    )
    writer = threading.Thread(
        target=node._handle_map_response, args=(response, session)
    )
    writer.start()
    assert entered.wait(2)
    closer = threading.Thread(target=node._clip_active_callback, args=(NS(data=False),))
    closer.start()
    assert node._session is session
    release.set()
    writer.join(2)
    closer.join(2)
    assert not writer.is_alive() and not closer.is_alive()
    assert (node.output_root / "test_clip_001/map/vector_map.json").is_file()
    assert not (node.output_root / "test_clip_001.tmp").exists()


def test_new_raw_clip_remains_readable_by_existing_annotation_reader(
    node_setup, request, monkeypatch
):
    node, module, identity, logs, future = node_setup
    feed_complete_clip(node, module)
    accept_current_map(node)
    node._clip_active_callback(NS(data=False))
    source = Path(request.config.getoption("--annotation-tools-root")).resolve()
    assert (source / "step2/clip_reader.py").is_file()
    monkeypatch.syspath_prepend(str(source))
    from step2.clip_reader import DrivingClipReader

    reader = DrivingClipReader(node.output_root / "test_clip_001")
    assert reader.metadata["scene_id"] == SCENE_A
    assert reader.metadata["artifact_uuid"] == ART_A
    assert set(reader.camera_indexes) == set(module.CAMERA_NAMES)
    assert reader.start_ns == 1_000_000_000 and reader.end_ns == 2_000_000_000


def test_cli_output_root_uses_one_ros_argument_group(tmp_path, monkeypatch):
    module, _, _ = install_ros(monkeypatch, {})
    config = tmp_path / "defaults.yaml"
    config.write_text("configuration")
    monkeypatch.setattr(module, "default_config_path", lambda: config)
    cli = ["--ros-args", "-p", f"output_root:={tmp_path}/explicit"]
    merged = module.recorder_ros_arguments(cli)
    assert merged == ["--ros-args", "--params-file", str(config), *cli[1:]]
    assert merged.count("--ros-args") == 1
    assert module.recorder_ros_arguments([]) == [
        "--ros-args",
        "--params-file",
        str(config),
    ]


def test_explicit_params_file_is_preserved_without_loading_default(monkeypatch):
    module, _, _ = install_ros(monkeypatch, {})

    def should_not_load():
        raise AssertionError("Explicit params file must be respected")

    monkeypatch.setattr(module, "default_config_path", should_not_load)
    cli = [
        "--ros-args",
        "--params-file",
        "/custom/config.yaml",
        "-p",
        "output_root:=/explicit",
    ]
    assert module.recorder_ros_arguments(cli) == cli
