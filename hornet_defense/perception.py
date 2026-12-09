"""Detections (2D) -> 3D measurements for the tracker, in mono or stereo mode."""
from __future__ import annotations

import numpy as np

from .detector import Detection
from .geometry import PinholeCamera, SizeDepth, StereoDepth
from .tracker import Measurement, measurement_cov

# Apparent body length in the box, per class (m). Calibrate on your footage!
BODY_LENGTH_M = {0: 0.024, 1: 0.013, 2: 0.030, 3: 0.015}


def to_measurements(dets: list[Detection], cam: PinholeCamera, t: float, mode: str,
                    size_depth: SizeDepth | None = None, stereo: StereoDepth | None = None,
                    disparities: list[float | None] | None = None,
                    pix_sigma: float = 1.5) -> list[Measurement]:
    size_depth = size_depth or SizeDepth()
    out = []
    for i, d in enumerate(dets):
        u, v = d.center
        if mode == "stereo":
            disp = disparities[i] if disparities else None
            if disp is None or disp <= 0:
                continue  # no reliable match in the right image -> drop
            z = stereo.depth(cam, disp)
            zs = stereo.sigma(cam, z)
        elif mode == "mono":
            L = BODY_LENGTH_M.get(d.class_id, size_depth.body_length_m)
            z = cam.fx * L / max(d.length_px, 1.0)
            zs = size_depth.rel_sigma * z
        else:
            raise ValueError(f"unknown depth mode {mode!r}")
        p = cam.backproject(u, v, z)
        cov = measurement_cov(cam.ray(u, v), z, cam.fx, pix_sigma, zs)
        out.append(Measurement(p, cov, d.class_probs(), d.box, t))
    return out
