"""Constant world-XY velocity from observed instance BEV, shared by all plans.

World box centre poses use xyz (metres) followed by xyzw unit quaternions.
Only single observed frames enter this module. No track catalogue, birth/death
dates, future callbacks, instantaneous speeds, candidate plans or ego plan.
"""
from collections import deque
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from scipy.spatial.transform import Rotation

from step_C.online_c02.clock import Clock, DT_US, N, ProtocolError, us
from step_C.online_c02.world import (
    CHANNELS, RearAxle, Scope, Snapshot, immutable, pose7, positive_size,
)

HISTORY = 20  # preceding 0.1 s steps, plus the current observation
SEC = DT_US / 1_000_000


@dataclass(frozen=True)
class Box:
    key: str
    pose: tuple
    size: tuple
    channel: int

    def __post_init__(self):
        if (not isinstance(self.key, str) or not self.key.strip()
                or self.key.strip().upper() == "EGO" or self.key.strip() != self.key):
            raise ProtocolError("need a stable non-ego ID")
        if (not isinstance(self.channel, Integral) or isinstance(self.channel, bool)
                or not 0 <= self.channel < len(CHANNELS)):
            raise ProtocolError("invalid semantic channel")
        object.__setattr__(self, "pose", tuple(pose7(self.pose)))
        object.__setattr__(self, "size", tuple(positive_size(self.size)))
        object.__setattr__(self, "channel", int(self.channel))


@dataclass(frozen=True)
class Frame:
    """Complete observation at one timestamp, in world coordinates.

    An empty tuple means confirmed empty. Never encode a failed read as ().
    No cropping by current BEV bounds before prediction.
    """
    scope: Scope
    t_us: int
    boxes: tuple

    def __post_init__(self):
        if not isinstance(self.scope, Scope) or self.boxes is None:
            raise ProtocolError("missing scope or frame")
        boxes = tuple(self.boxes)
        if not all(isinstance(b, Box) for b in boxes):
            raise ProtocolError("expected Box instances")
        if len({b.key for b in boxes}) != len(boxes):
            raise ProtocolError("duplicate instance in one observation")
        object.__setattr__(self, "t_us", us(self.t_us))
        object.__setattr__(self, "boxes", tuple(sorted(boxes, key=lambda b: b.key)))

    @classmethod
    def from_rig(cls, axle, boxes):
        """Convert a local instance frame with THAT frame's measured ego pose."""
        if not isinstance(axle, RearAxle) or boxes is None:
            raise ProtocolError("need synchronous rig and observations")
        rig = axle.pose_w_rig
        rot = Rotation.from_quat(rig[3:].copy())
        world = []
        for b in boxes:
            if not isinstance(b, Box):
                raise ProtocolError("expected local Box")
            xyz = rot.apply(b.pose[:3]) + rig[:3]
            q = (rot * Rotation.from_quat(b.pose[3:])).as_quat()
            world.append(Box(b.key, np.r_[xyz, q], b.size, b.channel))
        return cls(axle.scope, axle.t_us, world)


@dataclass(frozen=True)
class Forecast:
    snapshot: Snapshot         # C02 geometry, world poses [64,A,7]
    velocity_xy: np.ndarray    # m/s, aligned to snapshot.keys
    observations: np.ndarray   # contiguous suffix, 1..21 per present object
    frames_available: int      # counts complete frames, including any empty ones
    issue_control: bool        # terminal output is diagnostic only


class History:
    """One instance per session. Advance one full 10 Hz observation at a time."""

    def __init__(self, scope: Scope, clock: Clock):
        if not isinstance(scope, Scope) or not isinstance(clock, Clock):
            raise ProtocolError("scope and common clock are required")
        self.scope, self.clock = scope, clock
        self._buffer = deque(maxlen=HISTORY + 1)
        self._last = None

    def observe(self, frame: Frame):
        if not isinstance(frame, Frame) or frame.scope != self.scope:
            raise ProtocolError("wrong session or missing observation")
        t = frame.t_us
        if (t - self.clock.first) % DT_US:
            raise ProtocolError("observation off grid")
        if t >= self.clock.first:
            self.clock.index(t)
        if self._last is None and t > self.clock.first:
            raise ProtocolError("missed the first decision")
        if self._last is not None and t != self._last + DT_US:
            raise ProtocolError("duplicate, reordered or missing observation")
        self._buffer.append({b.key: b for b in frame.boxes})
        self._last = t

    def forecast(self, current: RearAxle) -> Forecast:
        if not isinstance(current, RearAxle) or current.scope != self.scope:
            raise ProtocolError("invalid current rig or session")
        t = current.t_us
        ticks = immutable(list(self.clock.ticks(t)), (N,), np.int64)
        if self._last != t:
            raise ProtocolError("latest complete observation must equal the decision timestamp")
        now = self._buffer[-1]
        keys = tuple(now)
        n = len(keys)
        pose = np.asarray([b.pose for b in now.values()], float).reshape(n, 7)
        size = np.asarray([b.size for b in now.values()], float).reshape(n, 3)
        channel = [b.channel for b in now.values()]
        count = np.ones(n, np.int32)
        vel = np.zeros((n, 2))
        for j, key in enumerate(keys):
            first = now[key]
            for age in range(1, len(self._buffer)):
                old = self._buffer[-(age + 1)].get(key)
                if old is None or old.channel != channel[j]:
                    break
                first = old
                count[j] += 1
            # Exactly the mean of consecutive velocity estimates on the uniform grid.
            if count[j] > 1:
                vel[j] = (pose[j, :2] - first.pose[:2]) / ((count[j] - 1) * SEC)
        future = np.broadcast_to(pose, (N, n, 7)).copy()
        dt = (ticks - t).astype(float) / 1_000_000
        future[:, :, :2] += dt[:, None, None] * vel[None, :, :]
        # z, quaternion, footprint and category stay fixed. Apply padding only in S.
        shot = Snapshot(current, ticks, keys, immutable(future), immutable(size),
                        immutable(channel, (n,), np.int32))
        return Forecast(shot, immutable(vel), immutable(count, (n,), np.int32),
                        len(self._buffer), self.clock.issue_control(t))
