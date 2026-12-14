# SPDX-License-Identifier: Apache-2.0
"""Offline 3D projection for the two forward cameras in a JEPA recording.

Coordinates are metres. Poses describe child axes in the parent. The inverse
rotation on row vectors is a right multiplication by the pose rotation.
"""

from __future__ import annotations

import numpy as np

# Columns are the optical axes (right, down, forward) expressed in FLU.
OPTICAL_IN_FLU = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
SHUTTERS = (
    "UNKNOWN",
    "ROLLING_TOP_TO_BOTTOM",
    "ROLLING_LEFT_TO_RIGHT",
    "ROLLING_BOTTOM_TO_TOP",
    "ROLLING_RIGHT_TO_LEFT",
    "GLOBAL",
)


def values(obj, keys, *, omit_zero=False):
    a = np.array([float(obj.get(k, 0) if omit_zero else obj[k]) for k in keys])
    if not np.isfinite(a).all():
        raise ValueError(f"Invalid component in {keys}")
    return a


def unit(q):
    n = np.linalg.norm(q)
    if not 0.98 < n * n < 1.02:
        raise ValueError("Expected a unit quaternion in xyzw order")
    return q / n


def rotation(q):
    x, y, z, w = unit(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def ego_pose(msg):
    if msg["pose_frame_id"] != "map" or msg["child_frame_id"] != "base_link":
        raise ValueError("Expected the pose of base_link in map")
    return values(msg["position"], "xyz"), unit(values(msg["orientation"], "xyzw"))


def _rig_at(points, now, prev=None, fraction=None):
    t, q = now
    if prev is None:
        return (points - t) @ rotation(q)
    # Approximate shutter readout from the *previous* and current poses.
    # Never consult a later frame. Use shortest-path quaternion interpolation.
    a, b = prev
    f = fraction[:, None]
    if q @ b < 0:
        b = -b
    angle = np.arccos(np.clip(q @ b, -1, 1))
    if angle < 1e-6:
        qt = q + f * (b - q)
    else:
        qt = np.sin((1 - f) * angle) * q + np.sin(f * angle) * b
    qt /= np.linalg.norm(qt, axis=1, keepdims=True)
    vec = points - t - f * (a - t)
    inv = -qt[:, :3]
    v = 2 * np.cross(inv, vec)
    return vec + qt[:, 3:] * v + np.cross(inv, v)


def _coeff(spec, name, n):
    a = np.array(spec.get(name, []), float)
    if a.ndim != 1 or len(a) > n or not np.isfinite(a).all():
        raise ValueError(f"Invalid {name}")
    return np.pad(a, (0, n - len(a)))


class Camera:
    """Use the final simulator CameraSpec, not a FOV inferred from a topic name."""

    def __init__(self, doc, logical_id, size, axes="auto"):
        av = doc["available_camera"]
        intr = av["intrinsics"]
        if doc["logical_id"] != logical_id or any(
            str(item["logical_id"]).replace(":", "_") != logical_id
            for item in (av, intr)
            if item.get("logical_id")
        ):
            raise ValueError("Camera identity mismatch")
        extr = av["rig_to_camera"]
        self.t = values(extr["vec"], "xyz", omit_zero=True)
        self.r = rotation(values(extr["quat"], "xyzw", omit_zero=True))
        self.notes = []
        # The two front views have a unique forward-facing axis. Some older
        # exports store forward-left-up sensor axes instead of optical ones.
        if axes == "auto":
            if self.r[0, 2] > 0.8:
                axes = "optical"
            elif self.r[0, 0] > 0.8:
                axes = "flu"
            else:
                raise ValueError(
                    "Inconclusive front camera axes. Inspect rig_to_camera before overriding --axes."
                )
        if axes == "flu":
            self.r = self.r @ OPTICAL_IN_FLU
            self.notes.append("Converted FLU camera axes to optical axes.")
        if axes not in ("flu", "optical") or self.r[0, 2] <= 0:
            raise ValueError("The selected camera is not forward-facing")
        self.axes = axes
        self.size = np.array(size, int)
        self.native = np.array([int(intr["resolution_w"]), int(intr["resolution_h"])])
        if np.min(self.native) <= 0 or np.min(self.size) <= 0:
            raise ValueError("Missing or invalid camera resolution")
        self.scale = self.size / self.native
        if abs(self.scale[0] / self.scale[1] - 1) > 0.005:
            self.notes.append(
                "Aspect ratio changed. Full-frame resizing is assumed. Check for cropping."
            )
        if intr.get("bivariate_windshield_model_param"):
            self.notes.append(
                "Windshield distortion is not modeled. Lens-only estimate."
            )
        self.shutter = intr.get("shutter_type", "UNKNOWN")
        if isinstance(self.shutter, int) and 0 <= self.shutter < len(SHUTTERS):
            self.shutter = SHUTTERS[self.shutter]
        if self.shutter not in SHUTTERS[1:]:
            self.notes.append("Unknown shutter type. Using the shutter-close pose.")
        keys = [
            k
            for k in ("ftheta_param", "opencv_pinhole_param", "opencv_fisheye_param")
            if k in intr
        ]
        if len(keys) != 1:
            raise ValueError(
                "Expected one F-theta, OpenCV pinhole or OpenCV fisheye model"
            )
        self.model = keys[0]
        p = intr[self.model]
        self.center = values(
            p, ("principal_point_x", "principal_point_y"), omit_zero=True
        )
        self.limit = float(p.get("max_angle", 0)) or np.pi / 2
        if not 0 < self.limit <= np.pi:
            raise ValueError("Invalid maximum field angle")
        if self.model == "ftheta_param":
            cde = p.get("linear_cde", {})
            self.cde = np.array(
                [
                    [float(cde.get("linear_c", 1)), float(cde.get("linear_d", 0))],
                    [float(cde.get("linear_e", 0)), 1.0],
                ]
            )
            if not np.isfinite(self.cde).all() or np.linalg.det(self.cde) <= 0:
                raise ValueError("Invalid F-theta linear transform")
            self.poly = np.asarray(p.get("angle_to_pixeldist_poly", []), float)
            if self.poly.ndim != 1 or not np.isfinite(self.poly).all():
                raise ValueError("Invalid F-theta coefficients")
            if not np.any(self.poly[1:]):
                # Inverse-only catalog. Use the monotone branch out to the farthest corner.
                inv = np.asarray(p.get("pixeldist_to_angle_poly", []), float)
                if inv.ndim != 1 or not np.isfinite(inv).all() or not np.any(inv[1:]):
                    raise ValueError("No usable F-theta polynomial")
                corners = np.array([[0, 0], [0, 1], [1, 0], [1, 1]]) * self.native
                radius = np.linalg.norm(
                    (corners - self.center) @ np.linalg.inv(self.cde).T, axis=1
                ).max()
                r = np.linspace(0, radius, 16385)
                theta = np.polynomial.polynomial.polyval(r, inv)
                stop = np.flatnonzero(np.diff(theta) <= 0)
                if len(stop):
                    n = stop[0] + 1
                    if n < 2 or theta[n - 1] < self.limit:
                        raise ValueError("Non-monotone inverse F-theta model")
                    theta, r = theta[:n], r[:n]
                self.lut = (theta, r)
                self.limit = min(self.limit, float(theta[-1]))
                self.notes.append("Inverted the pixel-to-angle polynomial numerically.")
        else:
            self.focal = values(p, ("focal_length_x", "focal_length_y"))
            if min(self.focal) <= 0:
                raise ValueError("Invalid focal length")
            self.k = _coeff(
                p, "radial_coeffs", 4 if self.model == "opencv_fisheye_param" else 6
            )
            self.p = _coeff(p, "tangential_coeffs", 2)
            self.s = _coeff(p, "thin_prism_coeffs", 4)

    def info(self):
        return dict(
            model=self.model,
            axes=self.axes,
            native_wh=self.native.tolist(),
            image_wh=self.size.tolist(),
            shutter=self.shutter,
            notes=self.notes,
        )

    def lens(self, xyz):
        x, y, z = xyz.T
        rho = np.hypot(x, y)
        theta = np.arctan2(rho, z)
        valid = (z > 0.001) & (theta <= self.limit) & np.isfinite(xyz).all(axis=1)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            if self.model == "opencv_pinhole_param":
                u, v = x / z, y / z
                r = u * u + v * v
                k1, k2, k3, k4, k5, k6 = self.k
                p1, p2 = self.p
                s1, s2, s3, s4 = self.s
                f = (1 + r * (k1 + r * (k2 + r * k3))) / (
                    1 + r * (k4 + r * (k5 + r * k6))
                )
                offsets = (
                    np.column_stack(
                        (
                            u * f
                            + 2 * p1 * u * v
                            + p2 * (r + 2 * u * u)
                            + s1 * r
                            + s2 * r * r,
                            v * f
                            + 2 * p2 * u * v
                            + p1 * (r + 2 * v * v)
                            + s3 * r
                            + s4 * r * r,
                        )
                    )
                    * self.focal
                )
            else:
                if self.model == "ftheta_param":
                    radius = (
                        np.interp(theta, *self.lut)
                        if hasattr(self, "lut")
                        else np.polynomial.polynomial.polyval(theta, self.poly)
                    )
                else:
                    radius = theta * np.polynomial.polynomial.polyval(
                        theta**2, [1, *self.k]
                    )
                valid &= (radius >= 0) | (rho < 1e-10)
                factor = np.divide(
                    radius, rho, out=np.zeros_like(rho), where=rho > 1e-10
                )
                offsets = xyz[:, :2] * factor[:, None]
                offsets = (
                    offsets @ self.cde.T
                    if self.model == "ftheta_param"
                    else offsets * self.focal
                )
            uv = (offsets + self.center) * self.scale
        return uv, valid & np.isfinite(uv).all(axis=1)

    def project(self, points, now, prev=None, readout=0.0):
        """Return actual JPEG coordinates and a front, lens and image bounds mask.

        readout is the shutter interval divided by one state interval.
        """
        xyz = np.asarray(points, float).reshape(-1, 3)
        uv, ok = self.lens((_rig_at(xyz, now) - self.t) @ self.r)
        if prev is not None and self.shutter in SHUTTERS[1:5] and 0 < readout <= 1:
            axis = 1 if self.shutter in (SHUTTERS[1], SHUTTERS[3]) else 0
            for _ in range(3):
                a = np.clip(np.nan_to_num(uv[:, axis] / self.size[axis], nan=1.0), 0, 1)
                back = (1 - a if self.shutter in SHUTTERS[1:3] else a) * readout
                rig = _rig_at(xyz, now, prev, back)
                uv, ok = self.lens((rig - self.t) @ self.r)
        return uv, ok & ((uv >= 0) & (uv < self.size)).all(axis=1)
