#!/usr/bin/env python3
"""Intrinsic / stereo calibration from chessboard pairs (standard OpenCV).

    # 1. capture ~30 pairs of a printed chessboard at many poses (stereo) or single images
    python scripts/collect_data.py --stereo --every 15 --out data/calib   # move the board around
    # 2. calibrate
    python scripts/calibrate_stereo.py data/calib/<run> --board 9 6 --square 0.025
    python scripts/calibrate_stereo.py data/calib/<run> --board 9 6 --square 0.025 --mono
"""
import argparse
from pathlib import Path

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--board", type=int, nargs=2, default=[9, 6], help="inner corners")
    ap.add_argument("--square", type=float, default=0.025, help="square size (m)")
    ap.add_argument("--mono", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    cols, rows = a.board
    objp = np.zeros((cols * rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * a.square
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)

    obj, pl, pr, size = [], [], [], None
    for fl in sorted(Path(a.folder).glob("*_L.jpg")):
        gl = cv2.imread(str(fl), cv2.IMREAD_GRAYSCALE)
        size = gl.shape[::-1]
        okl, cl = cv2.findChessboardCorners(gl, (cols, rows))
        if not okl:
            continue
        cl = cv2.cornerSubPix(gl, cl, (5, 5), (-1, -1), crit)
        if a.mono:
            obj.append(objp)
            pl.append(cl)
            continue
        gr = cv2.imread(str(fl).replace("_L.jpg", "_R.jpg"), cv2.IMREAD_GRAYSCALE)
        okr, cr = cv2.findChessboardCorners(gr, (cols, rows)) if gr is not None else (False, None)
        if okr:
            obj.append(objp)
            pl.append(cl)
            pr.append(cv2.cornerSubPix(gr, cr, (5, 5), (-1, -1), crit))
    print(f"{len(obj)} usable views")

    rms1, K1, D1, *_ = cv2.calibrateCamera(obj, pl, size, None, None)
    print(f"left/mono reprojection rms {rms1:.3f} px")
    if a.mono:
        out = a.out or "calib/mono.npz"
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, K=K1, D=D1, size=size)
        print(f"written {out}")
        return
    rms2, K2, D2, *_ = cv2.calibrateCamera(obj, pr, size, None, None)
    rms, K1, D1, K2, D2, R, T, *_ = cv2.stereoCalibrate(
        obj, pl, pr, K1, D1, K2, D2, size, flags=cv2.CALIB_FIX_INTRINSIC, criteria=crit)
    print(f"right rms {rms2:.3f} px, stereo rms {rms:.3f} px, baseline {np.linalg.norm(T)*100:.2f} cm")
    out = a.out or "calib/stereo.npz"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, K1=K1, D1=D1, K2=K2, D2=D2, R=R, T=T, size=size)
    print(f"written {out}")


if __name__ == "__main__":
    main()
