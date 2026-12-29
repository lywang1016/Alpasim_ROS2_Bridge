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


