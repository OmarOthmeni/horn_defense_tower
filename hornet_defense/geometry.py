"""Camera / laser geometry.

Frames
------
Camera frame C : x right, y down (image rows), z along the optical axis (pointing at the ground).
Laser frame  L : origin at the galvo pivot, z = beam direction at zero command.
                 A point P_c in camera frame maps to P_l = R^T (P_c - t), i.e. (R, t) is the
                 pose of the laser expressed in the camera frame.

Beam direction for angles (pan, tilt):
    d = [sin(pan) cos(tilt), sin(tilt), cos(pan) cos(tilt)]
Inverse: tilt = asin(d_y), pan = atan2(d_x, d_z).
A real 2-mirror galvo deviates from this ideal gimbal; the per-axis gain/offset fitted by
`calibration.fit_laser_rig` absorbs the first-order part of that.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class PinholeCamera:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])

    def ray(self, u: float, v: float) -> np.ndarray:
        """Unit-norm viewing ray for pixel (u, v)."""
        r = np.array([(u - self.cx) / self.fx, (v - self.cy) / self.fy, 1.0])
        return r / np.linalg.norm(r)

    def backproject(self, u: float, v: float, z: float) -> np.ndarray:
        """3D point (camera frame) at depth z (along the optical axis, not along the ray)."""
        return np.array([(u - self.cx) / self.fx * z, (v - self.cy) / self.fy * z, z])

    def project(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=float)
        return np.array([self.fx * p[0] / p[2] + self.cx, self.fy * p[1] / p[2] + self.cy])

    @classmethod
    def from_fov(cls, width: int, height: int, hfov_deg: float) -> "PinholeCamera":
        f = (width / 2) / np.tan(np.radians(hfov_deg) / 2)
        return cls(f, f, width / 2, height / 2, width, height)


def rotvec_to_matrix(rv: np.ndarray) -> np.ndarray:
    """Rodrigues formula (kept local so the core has no OpenCV/scipy dependency)."""
    rv = np.asarray(rv, dtype=float)
    th = np.linalg.norm(rv)
    if th < 1e-12:
        return np.eye(3)
    k = rv / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


@dataclass
class LaserRig:
    """Pose of the galvo in the camera frame + linear command model per axis.

    command = gain * angle_rad + offset   (units of command are driver-specific: DAC codes,
    servo degrees, ...). Defaults give command == angle in radians.
    """

    t: np.ndarray = field(default_factory=lambda: np.zeros(3))
    rotvec: np.ndarray = field(default_factory=lambda: np.zeros(3))
    gain: np.ndarray = field(default_factory=lambda: np.ones(2))
    offset: np.ndarray = field(default_factory=lambda: np.zeros(2))
    max_angle_rad: float = np.radians(25)  # mechanical / safety envelope around laser z axis

    def __post_init__(self):
        self.t = np.asarray(self.t, dtype=float)
        self.rotvec = np.asarray(self.rotvec, dtype=float)
        self.gain = np.asarray(self.gain, dtype=float)
        self.offset = np.asarray(self.offset, dtype=float)

    @property
    def R(self) -> np.ndarray:
        return rotvec_to_matrix(self.rotvec)

    def to_laser(self, p_cam: np.ndarray) -> np.ndarray:
        return self.R.T @ (np.asarray(p_cam, dtype=float) - self.t)

    def angles_for(self, p_cam: np.ndarray) -> np.ndarray:
        d = self.to_laser(p_cam)
        d = d / np.linalg.norm(d)
        return np.array([np.arctan2(d[0], d[2]), np.arcsin(np.clip(d[1], -1, 1))])

    def command_for(self, p_cam: np.ndarray) -> np.ndarray:
        return self.gain * self.angles_for(p_cam) + self.offset

    def angles_from_command(self, cmd: np.ndarray) -> np.ndarray:
        return (np.asarray(cmd, dtype=float) - self.offset) / self.gain

    def beam(self, angles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(origin, unit direction) of the beam in camera frame for given angles."""
        pan, tilt = angles
        d_l = np.array([np.sin(pan) * np.cos(tilt), np.sin(tilt), np.cos(pan) * np.cos(tilt)])
        return self.t.copy(), self.R @ d_l

    def within_envelope(self, angles: np.ndarray) -> bool:
        _, d = self.beam(angles)
        d_l = self.R.T @ d
        return float(np.arccos(np.clip(d_l[2], -1, 1))) <= self.max_angle_rad


def point_ray_distance(p: np.ndarray, origin: np.ndarray, direction: np.ndarray) -> float:
    """Distance from p to the half-line origin + s*direction, s >= 0."""
    v = np.asarray(p, dtype=float) - origin
    s = max(0.0, float(v @ direction))
    return float(np.linalg.norm(v - s * direction))


def ray_plane_z(origin: np.ndarray, direction: np.ndarray, z_plane: float) -> np.ndarray | None:
    """Where a ray hits the plane z = z_plane (camera frame). None if it never does."""
    if abs(direction[2]) < 1e-9:
        return None
    s = (z_plane - origin[2]) / direction[2]
    return None if s <= 0 else origin + s * direction


def parallax_miss(baseline_perp_m: float, z_true: float, z_est: float) -> float:
    """Lateral miss at the target when the laser is offset `baseline_perp_m` from the camera
    and the target depth is estimated as z_est instead of z_true (small-angle form).

    miss = b * |z_true - z_est| / z_est
    With b -> 0 (coaxial laser) depth error does not matter at all.
    """
    return baseline_perp_m * abs(z_true - z_est) / z_est


# ---------------------------------------------------------------- depth estimators
@dataclass
class SizeDepth:
    """Monocular depth from apparent size: Z = f * L / l_px.

    `body_length_m` should be *calibrated on your own footage* (median box length vs a known
    depth), since the bounding box includes wings / motion blur. V. velutina workers are
    ~20-25 mm long, queens ~30 mm.
    """

    body_length_m: float = 0.024
    rel_sigma: float = 0.2  # 1-sigma relative depth error, used by the tracker

    def depth(self, cam: PinholeCamera, box_len_px: float) -> float:
        return cam.fx * self.body_length_m / max(box_len_px, 1.0)

    def sigma(self, z: float) -> float:
        return self.rel_sigma * z


@dataclass
class StereoDepth:
    """Depth from disparity on a rectified pair: Z = f * B / d."""

    baseline_m: float = 0.06
    disparity_sigma_px: float = 0.5

    def depth(self, cam: PinholeCamera, disparity_px: float) -> float:
        return cam.fx * self.baseline_m / max(disparity_px, 1e-3)

    def sigma(self, cam: PinholeCamera, z: float) -> float:
        # dZ = Z^2 / (f B) * dd
        return z * z / (cam.fx * self.baseline_m) * self.disparity_sigma_px
