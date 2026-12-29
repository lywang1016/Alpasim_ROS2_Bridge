"""Recorded traffic in the simulator world. No dependency on future ego or A logs.

The live adapter must bind the already processed replay sampler. Rotations
are local-to-world. Poses are [x,y,z,qx,qy,qz,qw], distances in m.
"""
from dataclasses import dataclass
from numbers import Integral
from collections.abc import Mapping
import numpy as np
from scipy.spatial.transform import Rotation
from .clock import Clock, DT_US, N, ProtocolError, us

LOW = np.array([-80., -80.])
HIGH = np.array([240., 80.])
RES = .25
MARGIN = .5
CHANNELS = ("motor", "pedestrian", "rider", "static_obstacle", "other")


def immutable(x, shape=None, dtype=float):
    a = np.array(x, dtype=dtype, copy=True)
    if shape is not None and a.shape != shape:
        raise ProtocolError(f"expected shape {shape}, found {a.shape}")
    if not np.isfinite(a).all():
        raise ProtocolError("nonfinite geometry or calibration")
    a.flags.writeable = False
    return a


def pose7(x):
    p = immutable(x, (7,))
    if abs(np.linalg.norm(p[3:]) - 1) > 1e-4:
        raise ProtocolError("invalid xyzw quaternion")
    return p


def positive_size(x):
    s = immutable(x, (3,))
    if (s <= 0).any():
        raise ProtocolError("invalid lwh")
    return s


@dataclass(frozen=True)
class Scope:
    scene: str
    session: str
    source_revision: str  # processed recording, map and calibration identity

    def __post_init__(self):
        for s in (self.scene, self.session, self.source_revision):
            if not isinstance(s, str) or not s.strip():
                raise ProtocolError("missing scene/session/source identity")


@dataclass(frozen=True)
class Actor:
    key: str
    size: tuple
    channel: int
    first: int
    last: int

    def __post_init__(self):
        if not isinstance(self.key, str) or not self.key.strip() or self.key.upper() == "EGO":
            raise ProtocolError("only named non-ego objects are allowed")
        if isinstance(self.channel, bool) or not isinstance(self.channel, Integral) or self.channel not in range(5):
            raise ProtocolError("unknown channel index")
        if us(self.last) < us(self.first):
            raise ProtocolError("invalid actor lifetime")
        object.__setattr__(self, "size", tuple(positive_size(self.size)))


@dataclass(frozen=True)
class RearAxle:
    scope: Scope
    t_us: int
    pose_w_rig: np.ndarray

    def __post_init__(self):
        object.__setattr__(self, 't_us', us(self.t_us))
        object.__setattr__(self, 'pose_w_rig', pose7(self.pose_w_rig))


@dataclass(frozen=True)
class Snapshot:
    """One world slice for all six plans. No actor is clipped at t0."""
    current: RearAxle
    times: np.ndarray
    keys: tuple
    poses: np.ndarray  # [64, A, 7], world box centres. NaN only outside lifetime.
    sizes: np.ndarray
    channels: np.ndarray

    @property
    def R(self):
        return Rotation.from_quat(self.current.pose_w_rig[3:].copy()).as_matrix()

    def local(self, xyz_w):
        # Row-vector form of R_WB.T @ (p_W - o_W).
        return (np.asarray(xyz_w, float) - self.current.pose_w_rig[:3]) @ self.R

    def world(self, xyz_b):
        return np.asarray(xyz_b, float) @ self.R.T + self.current.pose_w_rig[:3]

    def projected_boxes(self):
        """Independent projection probe. Keep all object slots and world heights.
        The C01 grid backend takes world inputs and applies this transform itself.
        """
        k, j = np.nonzero(np.isfinite(self.poses[..., 0]))
        a = self.poses[k,j]
        centre = self.local(a[:, :3])
        if len(a):
            heading = self.R.T @ Rotation.from_quat(a[:, 3:]).as_matrix()
            yaw = np.arctan2(heading[:, 1, 0], heading[:, 0, 0])
        else:
            yaw = np.empty(0, dtype=float)
        wh = self.sizes[j, None, :2] * .5
        corners = wh * np.array([[-1,-1], [1,-1], [1,1], [-1,1]], dtype=float)
        x, y = corners[..., 0], corners[..., 1]
        c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
        xy = centre[:, None, :2] + np.stack([x*c-y*s, x*s+y*c], axis=-1)
        return dict(tick=k+1, actor=j, channel=self.channels[j], center=centre,
                    z_world=a[:, 2], height=self.sizes[j, 2], yaw=yaw, corners=xy)


class RecordedWorld:
    """Build once per session, using the simulator's recorded traffic state.

    sample_at_us is a non-ego-only replay accessor for *this* source, called
    during setup. It must never step the simulator or read an ego rollout.
    Each response must be (actual_timestamp_us, {actor_id: world_box_pose7}).
    An empty known frame is (t, {}), missing data is never an empty frame.
    """
    def __init__(self, scope: Scope, clock: Clock, actors, sample_at_us, *, ego_id="EGO"):
        if not isinstance(scope, Scope) or not isinstance(clock, Clock):
            raise ProtocolError("session and common clock required")
        self.scope, self.clock = scope, clock
        specs = tuple(sorted(actors, key=lambda a:a.key))
        keys = self.keys = tuple(a.key for a in specs)
        if len(set(keys)) != len(keys) or ego_id in keys:
            raise ProtocolError("duplicate ID or leaked ego")
        self.sizes = immutable(np.asarray([a.size for a in specs]).reshape(-1,3))
        self.channels = immutable([a.channel for a in specs], dtype=np.int32)
        series = np.full((clock.intervals+N, len(specs), 7), np.nan)
        for n in range(len(series)):
            t = clock.first + (n+1)*DT_US
            frame = sample_at_us(t)
            if not isinstance(frame, tuple) or len(frame) != 2 or us(frame[0]) != t:
                raise ProtocolError(f"missing or mistimed source frame {t}")
            row = frame[1]
            active = {a.key for a in specs if a.first <= t <= a.last}
            if not isinstance(row, Mapping) or set(row) != active:
                raise ProtocolError(f"unverified presence at {t}, check lifetime or missing data")
            for j, a in enumerate(specs):
                if a.key in row:
                    series[n,j] = pose7(row[a.key])
        series.flags.writeable = False
        self._series = series

    def snapshot(self, now: RearAxle):
        if not isinstance(now, RearAxle) or now.scope != self.scope:
            raise ProtocolError("wrong scene, session or source")
        i = self.clock.index(now.t_us)
        times = immutable(self.clock.ticks(now.t_us), (N,), dtype=np.int64)
        return Snapshot(now, times, self.keys, self._series[i:i+N], self.sizes, self.channels)
