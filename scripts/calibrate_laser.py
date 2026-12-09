#!/usr/bin/env python3
"""Laser turret <-> camera calibration. Run with the ALIGNMENT laser (class 2), goggles on.

Stereo (recommended - no measuring needed, any matte surface works):
    python scripts/calibrate_laser.py --out calib/s1.npz       # board low
    python scripts/calibrate_laser.py --out calib/s2.npz       # board ~15 cm higher (or tilted)
    python scripts/calibrate_laser.py --fit calib/s1.npz calib/s2.npz

Mono: same, but pass --depth <metres along the optical axis> for each board position.

The turret sweeps a grid of servo commands; for each one we grab laser-off / laser-on
frames, find the spot (in both rectified images for stereo), and record its 3D position.
Then (t, R, gain, offset) are fitted. Two different depths are REQUIRED.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hornet_defense.calibration import detect_spot, fit_laser_rig, save_rig  # noqa: E402
from hornet_defense.geometry import LaserRig, PinholeCamera  # noqa: E402


def mono_camera(cfg) -> PinholeCamera:
    cc = cfg["camera"]
    if cc.get("mono_intrinsics"):
        K = np.load(cc["mono_intrinsics"])["K"]
        return PinholeCamera(K[0, 0], K[1, 1], K[0, 2], K[1, 2], *cc["size"])
    return PinholeCamera.from_fov(*cc["size"], cc["hfov_deg"])


def sweep(a, cfg):
    from gpiozero import DigitalOutputDevice

    from hornet_defense import actuators as A

    cc, lc = cfg["camera"], cfg["laser"]
    stereo = cfg["depth_mode"] == "stereo"
    kw = dict(size=tuple(cc["size"]), fps=30, exposure_us=a.exposure_us)
    if stereo:
        from hornet_defense.camera import StereoPiCamera
        from hornet_defense.stereo import StereoRectifier
        src = StereoPiCamera(**kw)
        rect = StereoRectifier.from_calibration(cfg["stereo"]["calibration"])
        cam = rect.cam
    else:
        if a.depth is None:
            sys.exit("mono mode needs --depth")
        from hornet_defense.camera import PiCamera
        src, rect, cam = PiCamera(0, **kw), None, mono_camera(cfg)

    if lc["steering"] == "pi_pwm":
        steer = A.PiServoPanTilt(freq_hz=lc["servo"]["freq_hz"], limits_us=lc["servo"]["limits_us"])
    else:
        steer = A.GalvoMCP4922()
    # Alignment diode (class 2) on its own GPIO, no 555: it must stay on while we grab frames.
    las = DigitalOutputDevice(lc["align_pin"])

    def grab():
        for _ in range(2):  # drop a stale frame
            fr = src.read()
        if stereo:
            return rect.rectify(fr[0], fr[1])
        return fr[0], None

    (lo1, hi1), (lo2, hi2) = a.range_pan, a.range_tilt
    grid = [(p, q) for p in np.linspace(lo1, hi1, a.n) for q in np.linspace(lo2, hi2, a.n)]
    cmds, pts = [], []
    try:
        for c in grid:
            steer.set_command(np.array(c))
            time.sleep(a.settle)
            off_l, off_r = grab()
            las.on()
            time.sleep(0.01)
            on_l, on_r = grab()
            las.off()
            sl = detect_spot(off_l, on_l)
            if sl is None:
                continue
            if stereo:
                sr = detect_spot(off_r, on_r)
                if sr is None or abs(sr[1] - sl[1]) > 2.0:  # must lie on the same rectified row
                    continue
                z = cam.fx * rect.baseline_m / (sl[0] - sr[0])
            else:
                z = a.depth
            p = cam.backproject(sl[0], sl[1], z)
            cmds.append(c)
            pts.append(p)
            print(f"cmd {np.round(c, 1)} -> px ({sl[0]:.1f}, {sl[1]:.1f})  z = {z * 100:.1f} cm")
    finally:
        las.off()
        steer.close()
        src.close()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, commands=np.array(cmds), points=np.array(pts))
    print(f"saved {len(cmds)}/{len(grid)} samples to {a.out}")


def fit(a, cfg):
    cmds = np.vstack([np.load(f)["commands"] for f in a.fit])
    pts = np.vstack([np.load(f)["points"] for f in a.fit])
    init = LaserRig(t=np.array(a.init_t), gain=np.array(a.init_gain), offset=np.array(a.init_offset))
    rig, rms = fit_laser_rig(cmds, pts, init)
    print(f"t = {rig.t.round(4)} m   rotvec = {rig.rotvec.round(4)}")
    print(f"gain = {rig.gain.round(1)} cmd/rad   offset = {rig.offset.round(1)}")
    print(f"rms = {rms:.3f} deg  (= {np.radians(rms) * 400:.1f} mm at 40 cm)")
    if rms > 0.3:
        print("WARNING: rms > 0.3 deg - check backlash, loose horn screws, spot detection")
    Path(cfg["laser"]["rig"]).parent.mkdir(parents=True, exist_ok=True)
    save_rig(cfg["laser"]["rig"], rig)
    print(f"written {cfg['laser']['rig']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--depth", type=float, help="board depth (m), mono mode only")
    ap.add_argument("--out", default="calib/samples.npz")
    ap.add_argument("--n", type=int, default=7, help="grid is n x n")
    ap.add_argument("--range-pan", type=float, nargs=2, default=[1300, 1700], help="command range (us)")
    ap.add_argument("--range-tilt", type=float, nargs=2, default=[1300, 1700])
    ap.add_argument("--settle", type=float, default=0.4, help="s; servos need time + backlash settling")
    ap.add_argument("--exposure-us", type=int, default=500)
    ap.add_argument("--fit", nargs="+")
    ap.add_argument("--init-t", type=float, nargs=3, default=[0.03, 0, 0], help="turret pivot in camera frame (m)")
    ap.add_argument("--init-gain", type=float, nargs=2, default=[637, 637],
                    help="cmd per rad: ~637 us/rad for a 180-deg servo (2000 us span); flip sign if mirrored")
    ap.add_argument("--init-offset", type=float, nargs=2, default=[1500, 1500])
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    fit(a, cfg) if a.fit else sweep(a, cfg)


if __name__ == "__main__":
    main()
