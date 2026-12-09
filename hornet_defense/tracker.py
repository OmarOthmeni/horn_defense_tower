"""Multi-target 3D tracker: constant-velocity Kalman filter per track, greedy Mahalanobis
association. State is in the camera frame (metres): [x, y, z, vx, vy, vz].

The measurement covariance is anisotropic: tight across the viewing ray (pixel noise),
loose along it (depth noise). This matters a lot for mono depth, where sigma_z ~ 20 %.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import count

import numpy as np

CHI2_3DOF_99 = 11.34


@dataclass
class Measurement:
    p: np.ndarray            # 3D point, camera frame
    cov: np.ndarray          # 3x3 covariance
    class_probs: np.ndarray  # per-class score vector (len = n_classes)
    box: tuple               # (x1, y1, x2, y2) pixels, for logging / drawing
    t: float                 # capture timestamp (s)


def measurement_cov(ray: np.ndarray, z: float, f: float, pix_sigma: float, z_sigma: float) -> np.ndarray:
    """Covariance with sigma_perp = pix_sigma * z / f across the ray and z_sigma along it."""
    r = ray / np.linalg.norm(ray)
    a = np.cross(r, [1.0, 0, 0])
    if np.linalg.norm(a) < 1e-6:
        a = np.cross(r, [0, 1.0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(r, a)
    U = np.column_stack([a, b, r])
    s_perp = pix_sigma * z / f
    return U @ np.diag([s_perp**2, s_perp**2, z_sigma**2]) @ U.T


@dataclass
class Track:
    id: int
    x: np.ndarray
    P: np.ndarray
    t: float
    class_probs: np.ndarray
    hits: int = 1
    misses: int = 0
    box: tuple = ()
    history: list = field(default_factory=list)

    @property
    def pos(self) -> np.ndarray:
        return self.x[:3]

    @property
    def vel(self) -> np.ndarray:
        return self.x[3:]

    @property
    def pos_sigma(self) -> float:
        """Largest 1-sigma position std (m)."""
        return float(np.sqrt(np.max(np.linalg.eigvalsh(self.P[:3, :3]))))

    def predict_pos(self, t: float) -> np.ndarray:
        return self.pos + self.vel * (t - self.t)

    def class_id(self) -> int:
        return int(np.argmax(self.class_probs))


class Tracker:
    def __init__(self, n_classes: int, accel_sigma: float = 3.0, n_init: int = 3,
                 max_misses: int = 5, class_alpha: float = 0.3, init_vel_sigma: float = 1.0):
        self.n_classes = n_classes
        self.q = accel_sigma          # white-acceleration noise (m/s^2); insects are jerky
        self.n_init = n_init
        self.max_misses = max_misses
        self.alpha = class_alpha      # EMA weight of a new class observation
        self.init_vel_sigma = init_vel_sigma
        self.tracks: list[Track] = []
        self._ids = count(1)

    # ------------------------------------------------------------------ kalman
    def _F_Q(self, dt: float):
        F = np.eye(6)
        F[:3, 3:] = dt * np.eye(3)
        q = self.q**2
        Q = np.zeros((6, 6))
        Q[:3, :3] = dt**4 / 4 * q * np.eye(3)
        Q[:3, 3:] = Q[3:, :3] = dt**3 / 2 * q * np.eye(3)
        Q[3:, 3:] = dt**2 * q * np.eye(3)
        return F, Q

    def _predict(self, tr: Track, t: float):
        dt = max(t - tr.t, 0.0)
        F, Q = self._F_Q(dt)
        tr.x = F @ tr.x
        tr.P = F @ tr.P @ F.T + Q
        tr.t = t

    @staticmethod
    def _innov(tr: Track, m: Measurement):
        H = np.hstack([np.eye(3), np.zeros((3, 3))])
        y = m.p - H @ tr.x
        S = H @ tr.P @ H.T + m.cov
        return H, y, S

    def _update(self, tr: Track, m: Measurement):
        H, y, S = self._innov(tr, m)
        K = tr.P @ H.T @ np.linalg.inv(S)
        tr.x = tr.x + K @ y
        tr.P = (np.eye(6) - K @ H) @ tr.P
        tr.class_probs = (1 - self.alpha) * tr.class_probs + self.alpha * m.class_probs
        tr.hits += 1
        tr.misses = 0
        tr.box = m.box
        tr.history.append((m.t, tr.pos.copy()))
        del tr.history[:-60]

    # ------------------------------------------------------------------ public
    def update(self, t: float, measurements: list[Measurement]) -> list[Track]:
        for tr in self.tracks:
            self._predict(tr, t)

        # greedy association on Mahalanobis distance (fine for a handful of insects)
        pairs = []
        for i, tr in enumerate(self.tracks):
            for j, m in enumerate(measurements):
                _, y, S = self._innov(tr, m)
                d2 = float(y @ np.linalg.solve(S, y))
                if d2 < CHI2_3DOF_99:
                    pairs.append((d2, i, j))
        pairs.sort()
        used_t, used_m = set(), set()
        for _, i, j in pairs:
            if i in used_t or j in used_m:
                continue
            self._update(self.tracks[i], measurements[j])
            used_t.add(i)
            used_m.add(j)

        for i, tr in enumerate(self.tracks):
            if i not in used_t:
                tr.misses += 1
        self.tracks = [tr for tr in self.tracks if tr.misses <= self.max_misses]

        for j, m in enumerate(measurements):
            if j in used_m:
                continue
            P = np.zeros((6, 6))
            P[:3, :3] = m.cov
            P[3:, 3:] = self.init_vel_sigma**2 * np.eye(3)
            self.tracks.append(Track(next(self._ids), np.r_[m.p, 0, 0, 0], P, t,
                                     m.class_probs.copy(), box=m.box,
                                     history=[(m.t, m.p.copy())]))
        return self.confirmed()

    def confirmed(self) -> list[Track]:
        return [tr for tr in self.tracks if tr.hits >= self.n_init and tr.misses == 0]
