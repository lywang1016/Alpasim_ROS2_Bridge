"""Live AlpaSim observations and trajectory geometry. Times at this boundary are nanoseconds."""
from bisect import bisect_left
import math

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

TICK = 100_000_000
# (official camera id, ROS topic component, bridge optical frame)
CAMERAS = {
    0: ("cross_left", "camera_cross_left_120fov_optical"),
    1: ("front_wide", "camera_front_wide_120fov_optical"),
    2: ("cross_right", "camera_cross_right_120fov_optical"),
    3: ("rear", "camera_rear_left_70fov_optical"),
    5: ("rear_right", "camera_rear_right_70fov_optical"),
    6: ("front_tele", "camera_front_tele_30fov_optical"),
}
PROTOCOL = "alpamayo2_edge_request_v1"
POLICY = "alpamayo2_edge"

class ObservationPending(ValueError):
    """The bridge may still deliver the required camera exposure."""


def select_images(buffers, anchor, tolerance):
    """Nearest actual exposure to each requested slot; never use post-anchor frames."""
    if not 0 <= tolerance < TICK // 2:
        raise ValueError("Camera tolerance must be in [0,50) ms")
    result = []
    for camera, (topic, _) in CAMERAS.items():
        stamps = sorted(t for t in buffers[camera] if t <= anchor)
        ticks = (-20, -10, -5, -1, 0) if camera in (1, 6) else (-10, -1, 0)
        for tick in ticks:
            target = anchor + tick * TICK
            i = bisect_left(stamps, target)
            candidates = stamps[max(0, i-1):i+1]
            if not candidates:
                raise ObservationPending(f"No exposure for {topic} at t0{tick/10:+.1f}s")
            stamp = min(candidates, key=lambda value: (abs(value-target), value))
            if abs(stamp-target) > tolerance:
                raise ObservationPending(f"{topic} t0{tick/10:+.1f}s: nearest exposure offset {(stamp-target)/1e6:.1f} ms")
            result.append((camera, stamp, buffers[camera][stamp]))
    return result


def rgb_image(msg, camera):
    if msg.header.frame_id != CAMERAS[camera][1]:
        raise ValueError(f"Camera {camera} frame {msg.header.frame_id!r}, expected {CAMERAS[camera][1]!r}")
    channels = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4}.get(msg.encoding)
    if channels is None or msg.height < 1 or msg.width < 1 or msg.step < msg.width * channels:
        raise ValueError(f"Invalid RGB image layout or encoding: {msg.encoding}")
    raw = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
    rgb = raw[:, :msg.width*channels].reshape(msg.height, msg.width, channels)[:, :, :3]
    if msg.encoding.startswith("bgr"):
        rgb = rgb[:, :, ::-1]
    return rgb


def ego_history(states, anchor):
    """Sample 20 historical world poses and express them in the current ego frame."""
    by_stamp = {int(s["stamp_ns"]): s for s in states if int(s["stamp_ns"]) <= anchor}
    stamps = sorted(by_stamp)
    target = [anchor + i*TICK for i in range(-19, 1)]
    if not stamps or stamps[0] > target[0] or stamps[-1] != anchor:
        raise ValueError("Need 1.9 s of past ego poses and the exact drive anchor")
    for t in target:
        i = bisect_left(stamps, t)
        if stamps[i] != t and stamps[i] - stamps[i-1] > 150_000_000:
            raise ValueError(f"Uncovered ego history at {t}")
    p = np.asarray([by_stamp[t]["position"] for t in stamps], dtype=np.float64)
    q = np.asarray([by_stamp[t]["quaternion"] for t in stamps], dtype=np.float64)
    if p.shape != (len(stamps),3) or q.shape != (len(stamps),4) or not np.isfinite(p).all() or not np.isfinite(q).all():
        raise ValueError("Invalid historical pose")
    times = np.array([t-anchor for t in stamps], dtype=float) / 1e9
    targets = np.array([t-anchor for t in target], dtype=float) / 1e9
    xyz = np.column_stack([np.interp(targets, times, column) for column in p.T])
    rotations = Slerp(times, Rotation.from_quat(q))(targets)
    inv = rotations[-1].inv()
    return inv.apply(xyz-xyz[-1]).astype(np.float32), (inv*rotations).as_matrix().astype(np.float32)


def navigation(route, anchor, override=None):
    if override is not None:
        if not override.strip():
            raise ValueError("Empty navigation override")
        return override.strip(), "manual"
    if not route or route.get("stamp_ns") != anchor:
        return "Follow the road", "no_current_route"
    pts = np.asarray(route["points"], dtype=float)
    if pts.size == 0 or len(pts) < 2:
        return "Follow the road", "insufficient_route"
    if pts.ndim != 2 or pts.shape[1] < 2 or not np.isfinite(pts).all():
        raise ValueError("Current base_link route requires at least two finite points")
    pts = pts[:, :2]
    seg = np.diff(pts, axis=0)
    length = np.linalg.norm(seg, axis=1)
    along = np.r_[0., np.cumsum(length)]
    # Estimate segment headings across several metres to avoid duplicate/noisy waypoints.
    for start in range(len(seg)):
        if along[start] > 75:
            break
        end = int(np.searchsorted(along, along[start] + 5.))
        if end >= len(pts):
            break
        dx, dy = pts[end] - pts[start]
        if math.hypot(dx, dy) < 3.0:
            continue
        angle = math.degrees(math.atan2(dy, dx))
        if abs(angle) >= 35:
            direction = "left" if angle > 0 else "right"
            distance = 5 * round(along[start] / 5)
            instruction = f"Turn {direction} in {int(distance)}m" if distance >= 5 else f"Turn {direction} now"
            return instruction, "runtime_route_geometry"
    if along[-1] < 5:
        return "Follow the road", "insufficient_route"
    return "Continue straight", "runtime_route_geometry"


def trajectory_values(xyz, matrices, history_xyz, history_rot):
    xyz, matrices = np.asarray(xyz, dtype=float), np.asarray(matrices, dtype=float)
    if xyz.shape != (64,3) or matrices.shape != (64,3,3) or not np.isfinite(xyz).all() or not np.isfinite(matrices).all():
        raise ValueError("Expected 64 finite Edge positions and rotations")
    # BF16 rotations can have small roundoff. Reject affine/singular/reflection outputs.
    if np.max(np.abs(matrices @ matrices.transpose(0,2,1) - np.eye(3))) > 0.08 or (np.linalg.det(matrices) <= 0).any():
        raise ValueError("Invalid predicted rotations")
    q = Rotation.from_matrix(matrices).as_quat()
    full_rot = np.concatenate([history_rot[-2:], matrices])
    heading = np.unwrap(np.arctan2(full_rot[:,1,0], full_rot[:,0,0]))
    full_xyz = np.concatenate([history_xyz[-2:], xyz])
    vel = np.diff(full_xyz, axis=0) / .1
    yaw_rate = np.diff(heading) / .1
    return dict(xyz=xyz, quat=q, yaw=np.arctan2(matrices[:,1,0], matrices[:,0,0]),
                vel=vel[1:], acc=np.diff(vel, axis=0)/.1, speed=np.linalg.norm(vel[1:], axis=1),
                yaw_rate=yaw_rate[1:], yaw_acc=np.diff(yaw_rate)/.1)
