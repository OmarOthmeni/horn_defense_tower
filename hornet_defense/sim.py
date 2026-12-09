"""Closed-loop simulation: a hawking hornet + passing bees under a downward camera.

Uses the *real* perception -> tracker -> fire-control code; only the camera/detector and
the world are synthetic. Use it to size the laser offset, the depth mode, the latency
budget and the safety margins before touching hardware.

    python -m hornet_defense.sim            # compares depth modes / laser offsets
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .detector import Detection
from .actuators import ServoModel
from .fire_control import FireConfig, FireControl
from .geometry import LaserRig, PinholeCamera, SizeDepth, StereoDepth, point_ray_distance
from .perception import BODY_LENGTH_M, to_measurements
from .tracker import Tracker


@dataclass
class SimConfig:
    mode: str = "mono"               # "mono" | "stereo"
    laser_offset_m: float = 0.05      # camera -> galvo distance (perpendicular to the view)
    stereo_baseline_m: float = 0.06
    fps: float = 60.0
    duration_s: float = 60.0
    latency_s: float = 0.04
    latency_jitter_s: float = 0.005
    pix_sigma: float = 1.5
    size_rel_sigma: float = 0.2       # apparent-size noise (orientation, wings, blur)
    disparity_sigma: float = 0.5
    p_detect: float = 0.95
    bee_rate_hz: float = 3.0
    hit_radius_m: float = 0.006       # ~ thorax half-width + wings
    max_sigma_across_m: float = 0.004 # fire-control gate; set huge to see what an ungated system does
    actuator: str = "ideal"           # "ideal" (instant, exact) | "servo" (hobby digital servos)
    servo_rate_deg_s: float = 500     # true servo behaviour (the fire control only knows nominal)
    servo_tau_s: float = 0.015
    servo_deadband_deg: float = 0.25  # e.g. 3 us dead-band at ~11 us/deg
    servo_backlash_deg: float = 0.3   # gear play: direction-dependent error, not calibratable
    cmd_delay_s: float = 0.025        # capture -> PWM updated (detection + tracking time)
    seed: int = 0


class TrueServo:
    """What the real turret does: delayed command, dead-band, rate limit, lag, backlash."""

    def __init__(self, cfg: SimConfig, rng):
        k = rng.uniform(0.85, 1.15)
        self.model = ServoModel(np.radians(cfg.servo_rate_deg_s) * k, cfg.servo_tau_s / k)
        self.db = np.radians(cfg.servo_deadband_deg)
        self.bl = np.radians(cfg.servo_backlash_deg)
        self.target = np.zeros(2)
        self.dir = np.zeros(2)
        self.queue: list = []
        self.t = 0.0

    def command(self, t_apply, cmd):
        self.queue.append((t_apply, np.asarray(cmd, float)))

    def advance_to(self, t1, max_step=0.002):
        if t1 <= self.t:
            return
        n = max(1, int(np.ceil((t1 - self.t) / max_step)))
        t0, h = self.t, (t1 - self.t) / n
        self.t = t1
        for i in range(n):
            t = t0 + (i + 1) * h
            while self.queue and self.queue[0][0] <= t:
                cmd = self.queue.pop(0)[1]
                big = np.abs(cmd - self.target) > self.db
                self.target = np.where(big, cmd, self.target)
            before = self.model.pos.copy()
            self.model.step(self.target, h)
            mv = self.model.pos - before
            self.dir = np.where(np.abs(mv) > 1e-6, np.sign(mv), self.dir)

    @property
    def angles(self):
        return self.model.pos - self.dir * self.bl / 2


def hornet_pos(t: float, rng_state: dict) -> np.ndarray:
    """Hawking: slow figure-of-eight around a point ~40 cm below the camera."""
    ou = rng_state["ou"]
    return np.array([0.0, 0.08, 0.40]) + np.array([
        0.05 * np.sin(2 * np.pi * 0.35 * t),
        0.03 * np.sin(2 * np.pi * 0.6 * t + 1.0),
        0.04 * np.sin(2 * np.pi * 0.25 * t),
    ]) + ou


def run(cfg: SimConfig) -> dict:
    rng = np.random.default_rng(cfg.seed)
    cam = PinholeCamera.from_fov(1536, 864, 66.0)        # Camera Module 3 @ 1536x864 (120 fps mode)
    rig = LaserRig(t=np.array([cfg.laser_offset_m, 0, 0]))
    stereo = StereoDepth(cfg.stereo_baseline_m, cfg.disparity_sigma)
    size_depth = SizeDepth(rel_sigma=cfg.size_rel_sigma)
    tracker = Tracker(n_classes=4)
    servo = cfg.actuator == "servo"
    fcfg = FireConfig(latency_s=cfg.latency_s, ground_z_m=None, max_pos_sigma_m=cfg.max_sigma_across_m,
                      steer_lead_s=(cfg.cmd_delay_s + cfg.servo_tau_s + 0.5 / cfg.fps) if servo else None)
    # the fire control's servo model starts cmd_delay late and uses nominal parameters
    fc = FireControl(fcfg, rig, cam, ServoModel(np.radians(cfg.servo_rate_deg_s), cfg.servo_tau_s)
                     if servo else None)
    fc.armed = True
    turret = TrueServo(cfg, rng) if servo else None
    pending = []  # (t_fire, ideal_angles)

    state = {"ou": np.zeros(3), "v": np.zeros(3)}
    bees: list[list[np.ndarray]] = []  # [pos, vel]
    dt = 1 / cfg.fps
    stats = Counter()
    misses_mm = []

    for k in range(int(cfg.duration_s * cfg.fps)):
        t = k * dt
        # ---- world
        # smooth random manoeuvres: Ornstein-Uhlenbeck velocity (tau 0.3 s, ~0.1 m/s rms)
        state["v"] += -state["v"] / 0.3 * dt + 0.26 * np.sqrt(dt) * rng.standard_normal(3)
        state["ou"] += (state["v"] - 2.0 * state["ou"]) * dt
        if rng.random() < cfg.bee_rate_hz * dt:
            start = np.array([rng.uniform(-0.3, 0.3), -0.25, rng.uniform(0.2, 0.55)])
            vel = np.array([rng.uniform(-0.3, 0.3), rng.uniform(0.6, 1.2), rng.uniform(-0.1, 0.1)])
            bees.append([start, vel])
        for b in bees:
            b[0] = b[0] + b[1] * dt
        bees = [b for b in bees if abs(b[0][1]) < 0.35]
        h = hornet_pos(t, state)

        # ---- synthetic detector
        insects = [(h, 0)] + [(b[0], 1) for b in bees]
        dets, disps = [], []
        for p, cls in insects:
            if rng.random() > cfg.p_detect:
                continue
            u, v = cam.project(p) + cfg.pix_sigma * rng.standard_normal(2)
            if not (0 <= u < cam.width and 0 <= v < cam.height):
                continue
            L = cam.fx * BODY_LENGTH_M[cls] / p[2] * np.exp(cfg.size_rel_sigma * rng.standard_normal())
            score = float(np.clip(rng.normal(0.92, 0.04), 0.5, 0.999))
            dets.append(Detection((u - L / 2, v - L / 4, u + L / 2, v + L / 4), score, cls))
            disps.append(cam.fx * cfg.stereo_baseline_m / p[2] + cfg.disparity_sigma * rng.standard_normal())

        # ---- shots whose beam-on time falls in this frame: evaluate against the truth
        for shot in [s for s in pending if s[0] < t + dt]:
            pending.remove(shot)
            t_fire, ideal = shot
            if turret is not None:
                turret.advance_to(t_fire)
            ang = ideal if turret is None else turret.angles
            origin, direction = rig.beam(ang)
            frac = t_fire - t  # position inside this frame
            h_true = hornet_pos(t_fire, {"ou": state["ou"] + (state["v"] - 2.0 * state["ou"]) * frac})
            miss = point_ray_distance(h_true, origin, direction)
            misses_mm.append(miss * 1000)
            stats["shots"] += 1
            stats["hits"] += miss < cfg.hit_radius_m
            for b in bees:
                stats["bees_in_beam"] += point_ray_distance(b[0] + b[1] * frac, origin, direction) < 0.008

        meas = to_measurements(dets, cam, t, cfg.mode, size_depth, stereo, disps, cfg.pix_sigma)
        confirmed = tracker.update(t, meas)
        dec = fc.decide(t, confirmed, tracker.tracks)
        stats[dec.reason.value] += 1
        if turret is not None:
            if dec.steer_angles is not None and rig.within_envelope(dec.steer_angles):
                turret.command(t + cfg.cmd_delay_s, dec.steer_angles)
            turret.advance_to(t + dt)
        if dec.fire:
            pending.append((t + cfg.latency_s + rng.normal(0, cfg.latency_jitter_s), dec.angles))

    shots = stats["shots"]
    return {
        "mode": cfg.mode,
        "laser_offset_cm": cfg.laser_offset_m * 100,
        "shots": shots,
        "hit_rate": stats["hits"] / shots if shots else 0.0,
        "median_miss_mm": float(np.median(misses_mm)) if misses_mm else float("nan"),
        "p90_miss_mm": float(np.percentile(misses_mm, 90)) if misses_mm else float("nan"),
        "bees_in_beam": stats["bees_in_beam"],
        "reasons": dict(stats),
        "actuator": cfg.actuator,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=60)
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    print(f"{'mode':14}{'offset':>8}{'shots':>8}{'hit%':>7}{'med mm':>8}{'p90 mm':>8}{'bee hits':>10}")
    rows = [("mono", 0.0, 0.004, "ideal"), ("mono", 0.02, 0.004, "ideal"), ("mono", 0.05, 0.004, "ideal"),
            ("mono", 0.05, 1.0, "ideal"), ("mono", 0.10, 1.0, "ideal"), ("stereo", 0.05, 0.004, "ideal"),
            ("stereo", 0.10, 0.004, "ideal"), ("mono", 0.02, 0.004, "servo"), ("stereo", 0.05, 0.004, "servo")]
    for mode, off, gate, act in rows:
        rs = [run(SimConfig(mode=mode, laser_offset_m=off, duration_s=a.duration, seed=s,
                            max_sigma_across_m=gate, actuator=act)) for s in range(a.seeds)]
        shots = sum(r["shots"] for r in rs)
        hit = sum(r["hit_rate"] * r["shots"] for r in rs) / max(shots, 1)
        label = mode + ("*" if gate > 0.1 else "") + ("+servo" if act == "servo" else "")
        print(f"{label:14}{off*100:6.0f}cm{shots:8d}{hit*100:6.0f}%"
              f"{np.mean([r['median_miss_mm'] for r in rs]):8.1f}"
              f"{np.mean([r['p90_miss_mm'] for r in rs]):8.1f}"
              f"{sum(r['bees_in_beam'] for r in rs):10d}")
    print("* = uncertainty gate disabled (shows the misses the gate prevents)")


if __name__ == "__main__":
    main()
