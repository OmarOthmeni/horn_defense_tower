#!/usr/bin/env python3
"""Field data collection on the Pi: saves frames only when something moves.

    python scripts/collect_data.py --out data/raw --fps 30 [--stereo] [--every 300]

- Background subtraction (MOG2) on a downscaled frame triggers saving.
- Saves JPEGs at full resolution + a metadata CSV (timestamp, motion area, exposure, lux).
- `--every N` also saves one frame every N frames regardless (negatives: empty scenes,
  shadows, rain, leaves - the detector must learn to ignore them).
- `--stereo` saves left/right pairs (needed later to measure true depth for calibrating
  the mono size->depth model, and for stereo mode).

Collect across: times of day, weather, seasons (hornet pressure peaks Aug-Oct in France),
several hives / backgrounds. Thousands of hornet instances seen from YOUR viewpoint matter
more than any public dataset.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hornet_defense.camera import PiCamera, StereoPiCamera  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--fps", type=float, default=30)
    ap.add_argument("--size", type=int, nargs=2, default=[1536, 864])
    ap.add_argument("--exposure-us", type=int, default=1500)
    ap.add_argument("--min-area", type=int, default=40, help="motion blob area (px, at 1/4 scale)")
    ap.add_argument("--every", type=int, default=0)
    ap.add_argument("--stereo", action="store_true")
    ap.add_argument("--max-hours", type=float, default=12)
    a = ap.parse_args()

    out = Path(a.out) / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    kw = dict(size=tuple(a.size), fps=a.fps, exposure_us=a.exposure_us)
    src = StereoPiCamera(**kw) if a.stereo else PiCamera(0, **kw)
    bg = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=25, detectShadows=False)
    meta = csv.writer(open(out / "meta.csv", "w", newline=""))
    meta.writerow(["file", "t", "motion_area", "triggered"])
    t_end = time.time() + a.max_hours * 3600
    k = saved = 0
    try:
        while time.time() < t_end:
            if a.stereo:
                fl, fr, t = src.read()
            else:
                (fl, t), fr = src.read(), None
            k += 1
            small = cv2.resize(fl, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
            m = bg.apply(small)
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
            area = int(cv2.countNonZero(m))
            trig = area >= a.min_area
            if trig or (a.every and k % a.every == 0):
                name = f"{t:.3f}"
                cv2.imwrite(str(out / f"{name}_L.jpg"), fl, [cv2.IMWRITE_JPEG_QUALITY, 92])
                if fr is not None:
                    cv2.imwrite(str(out / f"{name}_R.jpg"), fr, [cv2.IMWRITE_JPEG_QUALITY, 92])
                meta.writerow([name, f"{t:.4f}", area, int(trig)])
                saved += 1
                if saved % 100 == 0:
                    print(f"{saved} frames saved ({k} seen)")
    except KeyboardInterrupt:
        pass
    finally:
        src.close()


if __name__ == "__main__":
    main()
