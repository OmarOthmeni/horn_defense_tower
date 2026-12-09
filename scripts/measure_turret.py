#!/usr/bin/env python3
"""Measure the timing numbers the fire control needs. Alignment laser only, goggles on.

    python scripts/measure_turret.py --axis 0 --step 60

Point the turret at a matte board in view. The script:
  1. measures FRAME AGE  = time from exposure to the frame reaching Python,
  2. steps one servo by `--step` microseconds back and forth, follows the laser spot at
     120 fps and estimates the COMMAND DELAY (PWM write -> spot starts moving), the
     SLEW RATE and the settling time constant.
It then prints suggested `fire.latency_s`, `fire.steer_lead_s`, `laser.servo.rate_deg_s`
and `laser.servo.tau_s`. Add your measured detection+tracking time (proc_ms in the app's
events.csv) where indicated.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hornet_defense import actuators as A  # noqa: E402
from hornet_defense.camera import PiCamera  # noqa: E402


def boottime():
    return time.clock_gettime(time.CLOCK_BOOTTIME)


def spot(frame):
    g = frame.max(axis=2).astype(np.float32)
    m = g.max()
    if m < 80:
        return None
    ys, xs = np.nonzero(g > 0.7 * m)
    return xs.mean(), ys.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--axis", type=int, default=0, help="0 = pan, 1 = tilt")
    ap.add_argument("--step", type=float, default=60, help="step size (us)")
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--us-per-deg", type=float, default=11.1, help="servo scale (2000 us / 180 deg)")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    lc = cfg["laser"]

    from gpiozero import DigitalOutputDevice
    cam = PiCamera(0, size=(1536, 864), fps=120, exposure_us=300)
    steer = A.PiServoPanTilt(freq_hz=lc["servo"]["freq_hz"], limits_us=lc["servo"]["limits_us"])
    las = DigitalOutputDevice(lc["align_pin"])
    las.on()
    ages, delays, rates, taus = [], [], [], []
    try:
        for _ in range(30):
            f, ts = cam.read()
            ages.append(boottime() - ts)
        c0 = np.array([1500.0, 1500.0])
        for rep in range(a.reps):
            for sign in (1, -1):
                cmd = c0.copy()
                cmd[a.axis] += sign * a.step / 2
                steer.set_command(c0 - (cmd - c0))
                time.sleep(0.5)
                trace = []
                t_cmd = boottime()
                steer.set_command(cmd)
                while boottime() - t_cmd < 0.35:
                    f, ts = cam.read()
                    s = spot(f)
                    if s is not None:
                        trace.append((ts - t_cmd, s[0] if a.axis == 0 else s[1]))
                if len(trace) < 10:
                    print("spot not found - check alignment laser / exposure")
                    continue
                t, x = np.array(trace).T
                x0, x1 = np.median(x[t < 0.0]) if (t < 0).any() else x[0], np.median(x[-8:])
                frac = (x - x0) / (x1 - x0)
                t10 = t[np.argmax(frac > 0.1)]
                t90 = t[np.argmax(frac > 0.9)]
                delays.append(t[np.argmax(frac > 0.03)])
                rates.append(0.8 * a.step / a.us_per_deg / max(t90 - t10, 1e-3))
                taus.append(t[np.argmax(frac > 0.98)] - t90)
    finally:
        las.off()
        steer.close()
        cam.close()

    age, delay = np.median(ages), np.median(delays)
    rate, tau = np.median(rates), max(np.median(taus) / 2.0, 0.005)
    print(f"frame age (exposure -> python): {age * 1000:.1f} ms   [sanity: should be 5-60 ms]")
    print(f"command -> motion delay:        {delay * 1000:.1f} ms")
    print(f"slew rate:                      {rate:.0f} deg/s")
    print(f"settling tau (approx):          {tau * 1000:.1f} ms")
    proc = 0.012
    print("\nSuggested config (replace 0.012 by your real detection+tracking time from events.csv):")
    print(f"  fire.latency_s:      {age + proc:.3f}")
    print(f"  fire.steer_lead_s:   {age + proc + delay + tau + 1 / 240:.3f}")
    print(f"  laser.servo.rate_deg_s: {rate:.0f}\n  laser.servo.tau_s:      {tau:.3f}")


if __name__ == "__main__":
    main()
