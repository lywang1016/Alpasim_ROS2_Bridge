"""Offline installation check using the host's real generated ROS, protobuf and geometry types."""

import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from alpasim_grpc.v0 import egodriver_pb2, logging_pb2
from alpasim_msgs.msg import NavigationInstruction
from alpasim_runtime.nav_route import (
    NavRouteLibrary,
    RouteInstruction,
    RouteNavigator,
    SessionRouteIndex,
)
from alpasim_utils.geometry import Trajectory
from alpasim_utils.nav_route import find_route_indices
from rclpy.serialization import deserialize_message, serialize_message


def verify_switch():
    from edge_external_driver import RequestBroker
    from ros_planner_registry import current, register

    with TemporaryDirectory() as directory:
        broker = RequestBroker("auto", resolver=lambda: current(directory))
        for planner in ("gt", "edge"):
            fds = register(directory, planner)
            try:
                broker.start("verify")
                assert broker.planner == planner
                broker.close("verify")
            finally:
                for fd in fds:
                    os.close(fd)
            try:
                current(directory)
            except ValueError:
                continue
            raise RuntimeError("A stopped planner was still selected")
    print(
        "Verified one driver switching GT to Edge and ignoring inactive planner locks."
    )


def main(sim, ws, scene):
    grpc_source = sim / "src/grpc"
    for module in (egodriver_pb2, logging_pb2):
        if not Path(module.__file__).resolve().is_relative_to(grpc_source):
            raise RuntimeError(
                f"Using protobuf bindings from outside this checkout: {module.__file__}"
            )
    sys.path.insert(0, str(sim / "src/driver/src/alpasim_driver"))
    sys.path.insert(0, str(ws / "src/alpasim_planning/alpasim_planning"))
    from alpamayo2_edge_trajectory_planner import (
        NavigationInbox,
        model_history,
        select_result,
    )
    from alpasim_msgs.msg import EgoTrajectory, TrajectoryPoint
    from edge_external_driver import PROTOCOL, checked_points, navigation_message
    from gt_step_planner import replay
    from ros_step import PROTOCOL as STEP_PROTOCOL
    from ros_step import make_message

    verify_switch()

    assert (
        "submit_navigation"
        in egodriver_pb2.DESCRIPTOR.services_by_name["EgodriverService"].methods_by_name
    )
    assert (
        logging_pb2.LogEntry.DESCRIPTOR.fields_by_name["navigation_instruction"].number
        == 33
    )
    times = np.array([1_000_000, 2_000_000, 3_000_000], dtype=np.uint64)
    coords = np.array(
        [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0]], dtype=np.float32
    )
    quats = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (3, 1))
    gt = Trajectory(times, coords, quats)
    index = SessionRouteIndex(
        times,
        coords[:, 0],
        [RouteInstruction(10.0, "TURN_RIGHT", "Turn right onto Street")],
    )
    navigator = RouteNavigator(index, gt)
    text = navigator.lookup(np.array([6.0, 0.0, 0.0])).instruction_text
    assert text == "Turn right onto Street in 4m", text
    rpc = egodriver_pb2.NavigationInstruction(
        session_uuid="install-check", timestamp_us=1_000_001, instruction_text=text
    )
    msg = deserialize_message(
        serialize_message(navigation_message(rpc, NavigationInstruction)),
        NavigationInstruction,
    )
    inbox = NavigationInbox()
    inbox.add(msg)
    assert inbox.text_at("install-check", 1_000_001_000) == text

    xyz = np.zeros((6, 64, 3), np.float32)
    xyz[:, :, 0] = np.arange(1, 65)
    rotations = np.tile(np.eye(3, dtype=np.float32), (6, 64, 1, 1))
    output = dict(candidate_xyz=xyz, candidate_rot=rotations, candidates=6)

    def request(t, x):
        return dict(
            anchor_ns=t,
            ego_states=[dict(stamp_ns=t, position=[x, 0, 0], quaternion=[0, 0, 0, 1])],
        )

    _, _, first, previous = select_result(output, 6, request(1_000_000_000, 0), None)
    assert first == 0
    xyz[:, :, 1] = 9.0
    xyz[4, :, 1] = 0.0
    _, _, second, _ = select_result(output, 6, request(1_100_000_000, 1), previous)
    assert second == 4

    assert PROTOCOL == STEP_PROTOCOL
    anchor = 3_000_000_000
    history = [
        dict(
            stamp_ns=anchor + (i - 19) * 100_000_000,
            position=[float(i), 0, 0],
            quaternion=[0.0, 0.0, 0.0, 1.0],
        )
        for i in range(20)
    ]
    hist_xyz, hist_rot = model_history(history, anchor)
    np.testing.assert_allclose(hist_xyz[-1], [0, 0, 0], atol=1e-4)
    np.testing.assert_allclose(hist_xyz[0], [-19, 0, 0], atol=1e-4)
    np.testing.assert_allclose(hist_rot[-1], np.eye(3), atol=1e-4)
    packet = dict(
        planner="gt",
        anchor_ns=anchor,
        request_id="test",
        protocol=PROTOCOL,
        recording_rig_us=[[100000 * i, float(i), 0, 0, 0, 0, 0, 1] for i in range(65)],
    )
    values = replay(packet)
    packet.pop("recording_rig_us")
    for name in ("gt", "edge"):
        message = make_message(
            {**packet, "planner": name}, values, EgoTrajectory, TrajectoryPoint
        )
        received = deserialize_message(serialize_message(message), EgoTrajectory)
        at, rows = checked_points(received, name)
        assert at == anchor and len(rows) == 64
        np.testing.assert_allclose(rows[-1], [64, 0, 0, 0, 0, 0, 1], atol=1e-5)
    print("Verified history and both 64-point ROS message round trips.")
    root = sim / "src/runtime/edge_nav_data/v5_anonymized"
    paths = find_route_indices(root, {scene})
    if scene in paths:
        data = NavRouteLibrary(paths).route_index_for_clip(scene)
        print(
            f"V5 index for {scene}: {len(data.timestamps)} anchors, {len(data.instructions)} maneuvers"
        )
    else:
        raise SystemExit(
            f"No V5 index for {scene} in this local copy. Hydrate the official data/nav files."
        )
    print(
        "Verified ROS serialization, native navigation lookup and two consecutive six-candidate selections."
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), sys.argv[3])
