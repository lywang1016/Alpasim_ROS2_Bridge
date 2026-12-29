"""Only static geometry, timestamps and already published actors cross into Session."""

from dataclasses import asdict

import numpy as np
from alpasim_utils.geometry import pose_from_grpc, pose_to_grpc
from common import channel
from step_B.cv_b01.cv import Box, Frame
from step_B.cv_b01.planner import Planner
from step_C.online_c02.clock import Clock, DT_US, ProtocolError
from step_C.online_c02.navigation import polylines
from .session import Session


def require(test, message):
    if not test:
        raise ProtocolError(str(message))


def pose(p):
    return np.r_[p.vec3, p.quat]


def to_wire_pose(p):
    return pose(pose_from_grpc(pose_to_grpc(p)))


def dimensions(aabb):
    return [aabb.size_x, aabb.size_y, aabb.size_z]


def manifest(clock):
    return asdict(clock) | dict(
        last=clock.last, nodes=clock.nodes, intervals=clock.intervals, tail=clock.tail, dt=DT_US
    )


def clock_for(render, first_policy, source_end, forced, step, steps):
    require(step == DT_US and render == first_policy and forced % DT_US == 0, "native timing")
    end = int(first_policy) + int(steps) * DT_US
    require(end <= source_end, "source ends too early")
    return Clock(int(render) + int(forced), end - DT_US, end)


def new_session(scope, clock, mode, vm, size, offset):
    edge, split = polylines([v.polyline for v in vm.road_edges])
    lane, _ = polylines([v.center for v in vm.lanes])
    return Session(
        Planner.from_map(
            scope,
            clock,
            edge=edge,
            split=split,
            lane=lane,
            extent=vm.extent,
            vehicle_size=size,
            rig_to_box=offset,
        ),
        mode,
    )


def box(actor, size, label):
    return Box(actor.actor_id, pose(pose_from_grpc(actor.actor_pose)), size, channel(label))


def arrays(frame):
    return dict(
        keys=np.asarray([o.key for o in frame.boxes], dtype=str),
        poses=np.asarray([o.pose for o in frame.boxes], float).reshape(-1, 7),
        sizes=np.asarray([o.size for o in frame.boxes], float).reshape(-1, 3),
        channels=np.asarray([o.channel for o in frame.boxes], np.int32),
    )


def observation(scope, t, boxes):
    return Frame(scope, int(t), tuple(boxes))
