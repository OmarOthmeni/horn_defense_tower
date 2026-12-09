"""Camera <-> laser calibration.

Procedure (scripts/calibrate_laser.py automates it):
  1. Put a matte flat board under the camera at a known depth Z1 (or measure it by stereo).
  2. Sweep a grid of galvo commands at LOW power (alignment mode / separate class-1/2 diode
     on the same mirrors); for each, grab a laser-off and a laser-on frame, find the spot.
  3. Repeat at a second (better: third) depth Z2. Two depths are REQUIRED: from a single
     plane the laser position along the viewing direction is unobservable.
  4. Fit (t, R, gain, offset) by non-linear least squares in angle space.
"""
from __future__ import annotations

import numpy as np

from .geometry import LaserRig


def detect_spot(off: np.ndarray, on: np.ndarray, min_delta: int = 40):
    """Sub-pixel centroid of the laser spot from an off/on frame pair, or None."""
    a = on.astype(np.int16) - off.astype(np.int16)
    if a.ndim == 3:
        a = a.max(axis=2)
    a = np.clip(a, 0, None)
    peak = a.max()
    if peak < min_delta:
        return None
    mask = a > 0.5 * peak
    ys, xs = np.nonzero(mask)
    w = a[ys, xs].astype(float)
    return float((xs * w).sum() / w.sum()), float((ys * w).sum() / w.sum())


def fit_laser_rig(commands: np.ndarray, points_cam: np.ndarray, init: LaserRig) -> tuple[LaserRig, float]:
    """Returns (fitted rig, rms angular residual in degrees)."""
    from scipy.optimize import least_squares

    commands = np.asarray(commands, float)
    points_cam = np.asarray(points_cam, float)
    depths = np.unique(np.round(points_cam[:, 2], 2))
    if len(depths) < 2:
        raise ValueError("calibration needs points on at least two different depths")

    def unpack(x):
        return LaserRig(t=x[:3], rotvec=x[3:6], gain=x[6:8], offset=x[8:10],
                        max_angle_rad=init.max_angle_rad)

    def resid(x):
        rig = unpack(x)
        pred = np.array([rig.angles_for(p) for p in points_cam])
        meas = np.array([rig.angles_from_command(c) for c in commands])
        return (pred - meas).ravel()

    x0 = np.r_[init.t, init.rotvec, init.gain, init.offset]
    sol = least_squares(resid, x0, method="lm")
    rms = np.degrees(np.sqrt(np.mean(sol.fun**2)))
    return unpack(sol.x), float(rms)


def save_rig(path: str, rig: LaserRig):
    np.savez(path, t=rig.t, rotvec=rig.rotvec, gain=rig.gain, offset=rig.offset,
             max_angle_rad=rig.max_angle_rad)


def load_rig(path: str) -> LaserRig:
    c = np.load(path)
    return LaserRig(c["t"], c["rotvec"], c["gain"], c["offset"], float(c["max_angle_rad"]))
