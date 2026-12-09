"""Stereo: rectification maps + per-detection disparity by template matching.

We do NOT compute a dense disparity map (too slow, and useless on a moving 25 mm insect).
The detector runs on the rectified LEFT image only; for each box we search the same rows
of the rectified RIGHT image (epipolar line) with normalized cross-correlation.
Cost: ~1 ms per detection on a Pi 5.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import PinholeCamera


@dataclass
class StereoRectifier:
    map_l: tuple
    map_r: tuple
    cam: PinholeCamera   # intrinsics of the rectified left image (P1)
    baseline_m: float

    @classmethod
    def from_calibration(cls, path: str) -> "StereoRectifier":
        """`path`: .npz written by scripts/calibrate_stereo.py (K1, D1, K2, D2, R, T, size)."""
        import cv2

        c = np.load(path)
        size = tuple(int(x) for x in c["size"])
        R1, R2, P1, P2, *_ = cv2.stereoRectify(c["K1"], c["D1"], c["K2"], c["D2"], size,
                                               c["R"], c["T"], alpha=0)
        ml = cv2.initUndistortRectifyMap(c["K1"], c["D1"], R1, P1, size, cv2.CV_16SC2)
        mr = cv2.initUndistortRectifyMap(c["K2"], c["D2"], R2, P2, size, cv2.CV_16SC2)
        cam = PinholeCamera(P1[0, 0], P1[1, 1], P1[0, 2], P1[1, 2], size[0], size[1])
        return cls(ml, mr, cam, float(np.linalg.norm(c["T"])))

    def rectify(self, left: np.ndarray, right: np.ndarray):
        import cv2

        return (cv2.remap(left, *self.map_l, cv2.INTER_LINEAR),
                cv2.remap(right, *self.map_r, cv2.INTER_LINEAR))


def match_disparity(left_gray: np.ndarray, right_gray: np.ndarray, box, d_min: float,
                    d_max: float, min_score: float = 0.6, pad: int = 6) -> float | None:
    """Sub-pixel disparity of the object in `box` (left image coords), or None.

    For the right camera to the right of the left one, the object appears shifted LEFT in
    the right image: x_right = x_left - d.
    """
    import cv2

    h, w = left_gray.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, y1 = max(x1 - pad, 0), max(y1 - pad, 0)
    x2, y2 = min(x2 + pad, w), min(y2 + pad, h)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    tpl = left_gray[y1:y2, x1:x2]
    sx1 = max(int(x1 - d_max), 0)
    sx2 = min(int(x2 - d_min) + 1, w)
    if sx2 - sx1 < tpl.shape[1] + 2:
        return None
    strip = right_gray[y1:y2, sx1:sx2]
    res = cv2.matchTemplate(strip, tpl, cv2.TM_CCOEFF_NORMED)[0]
    i = int(np.argmax(res))
    if res[i] < min_score:
        return None
    # parabolic sub-pixel refinement
    off = 0.0
    if 0 < i < len(res) - 1:
        a, b, c = res[i - 1], res[i], res[i + 1]
        den = a - 2 * b + c
        if abs(den) > 1e-9:
            off = 0.5 * (a - c) / den
    return float(x1 - (sx1 + i + off))
