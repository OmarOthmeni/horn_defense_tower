"""Main loop: capture -> detect -> 3D -> track -> decide -> steer/fire.

    python -m hornet_defense.app --config config/default.yaml            # dry run (log only)
    python -m hornet_defense.app --source clip.mp4 --show                 # replay footage
    python -m hornet_defense.app --arm                                    # live; hardware key still required

The turret follows the best target continuously with the laser OFF, so firing only costs
the laser rise time.
"""
from __future__ import annotations

import argparse
import csv
import time
from dataclasses import fields
from pathlib import Path

import numpy as np
import yaml

from .detector import CLASSES
from .fire_control import FireConfig, FireControl
from .geometry import LaserRig, PinholeCamera, SizeDepth, StereoDepth
from .perception import to_measurements
from .tracker import Tracker


def build(cfg: dict, source: str | None):
    cc = cfg["camera"]
    stereo = rect = None
    if cfg["depth_mode"] == "stereo":
        from .camera import StereoPiCamera
        from .stereo import StereoRectifier

        rect = StereoRectifier.from_calibration(cfg["stereo"]["calibration"])
        cam = rect.cam
        stereo = StereoDepth(rect.baseline_m)
        src = StereoPiCamera(size=tuple(cc["size"]), fps=cc["fps"], exposure_us=cc["exposure_us"])
    else:
        if cc.get("mono_intrinsics"):
            K = np.load(cc["mono_intrinsics"])["K"]
            cam = PinholeCamera(K[0, 0], K[1, 1], K[0, 2], K[1, 2], *cc["size"])
        else:
            cam = PinholeCamera.from_fov(*cc["size"], cc["hfov_deg"])
        if source:
            from .camera import VideoSource
            src = VideoSource(source)
        else:
            from .camera import PiCamera
            src = PiCamera(0, size=tuple(cc["size"]), fps=cc["fps"], exposure_us=cc["exposure_us"])

    dc = cfg["detector"]
    if dc["backend"] == "hailo":
        from .detector import HailoDetector
        det = HailoDetector(dc["hef"], dc["conf"])
    else:
        from .detector import UltralyticsDetector
        det = UltralyticsDetector(dc["weights"], dc["conf"])

    lc = cfg["laser"]
    if Path(lc["rig"]).exists():
        from .calibration import load_rig
        rig = load_rig(lc["rig"])
    else:
        print(f"WARNING: {lc['rig']} missing - using an uncalibrated rig (dry run only)")
        rig = LaserRig()
    from . import actuators as A
    if lc["steering"] == "pi_pwm":
        sc = lc["servo"]
        steer = A.PiServoPanTilt(freq_hz=sc["freq_hz"], limits_us=sc["limits_us"])
    else:
        steer = {"galvo": A.GalvoMCP4922, "log": A.LogSteering}[lc["steering"]]()
    laser = A.GpioLaser(lc["gpio_pin"], lc["max_pulse_s"]) if lc["laser"] == "gpio" else A.LogLaser()
    return cam, src, rect, stereo, det, rig, steer, laser


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--source", help="video file to replay instead of the camera (mono only)")
    ap.add_argument("--arm", action="store_true", help="allow firing (default: never fire)")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))

    cam, src, rect, stereo, det, rig, steer, laser = build(cfg, a.source)
    names = {f.name for f in fields(FireConfig)}
    servo_model = None
    if cfg["laser"]["steering"] in ("pi_pwm", "log"):
        from .actuators import ServoModel
        sc = cfg["laser"]["servo"]
        servo_model = ServoModel(np.radians(sc["rate_deg_s"]), sc["tau_s"])
    fc = FireControl(FireConfig(**{k: v for k, v in cfg["fire"].items() if k in names}), rig, cam,
                     servo_model)
    fc.armed = a.arm
    tracker = Tracker(len(CLASSES), **cfg["tracker"])

    log_dir = Path(cfg["log_dir"]) / time.strftime("%Y%m%d-%H%M%S")
    log_dir.mkdir(parents=True, exist_ok=True)
    log = csv.writer(open(log_dir / "events.csv", "w", newline=""))
    log.writerow(["t", "reason", "track", "x", "y", "z", "pan", "tilt", "proc_ms"])

    import cv2
    try:
        while True:
            if rect is not None:
                fl, fr, t = src.read()
                fl, fr = rect.rectify(fl, fr)
            else:
                fl, t = src.read()
            t0 = time.monotonic()
            dets = det(fl)

            disps = None
            if rect is not None:
                from .stereo import match_disparity
                gl, gr = cv2.cvtColor(fl, cv2.COLOR_BGR2GRAY), cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
                sc = cfg["stereo"]
                disps = [match_disparity(gl, gr, d.box, sc["d_min"], sc["d_max"]) for d in dets]

            meas = to_measurements(dets, cam, t, cfg["depth_mode"], SizeDepth(), stereo, disps)
            confirmed = tracker.update(t, meas)
            dec = fc.decide(t, confirmed, tracker.tracks)

            if dec.steer_angles is not None and rig.within_envelope(dec.steer_angles):
                steer.set_command(rig.gain * dec.steer_angles + rig.offset)
            if dec.fire:
                laser.pulse(fc.cfg.pulse_s)
                cv2.imwrite(str(log_dir / f"shot_{t:.3f}.jpg"), fl)

            proc_ms = (time.monotonic() - t0) * 1000
            if dec.track_id is not None:
                log.writerow([f"{t:.4f}", dec.reason.value, dec.track_id, *np.round(dec.aim_point, 4),
                              *np.round(np.degrees(dec.angles), 3), f"{proc_ms:.1f}"])

            if a.show:
                vis = fl.copy()
                for d in dets:
                    x1, y1, x2, y2 = map(int, d.box)
                    col = (0, 0, 255) if d.class_id == 0 else (0, 255, 0)
                    cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
                    cv2.putText(vis, f"{CLASSES[d.class_id]} {d.score:.2f}", (x1, y1 - 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
                for tr in tracker.confirmed():
                    u, v = cam.project(tr.pos)
                    cv2.putText(vis, f"#{tr.id} z={tr.pos[2]*100:.0f}cm", (int(u), int(v) + 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
                cv2.putText(vis, f"{dec.reason.value}  {proc_ms:.0f} ms", (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.imshow("hornet_defense", vis)
                if cv2.waitKey(1) == 27:
                    break
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        laser.off()
        laser.close()
        steer.close()
        src.close()
        det.close()


if __name__ == "__main__":
    main()
