"""Fire-control logic: decides *whether* and *where* to fire. Pure logic, no hardware.

The galvo slews to the best candidate continuously (laser OFF); the laser is only pulsed
when every condition below holds on the current frame. A hardware interlock (key switch,
e-stop, pulse-length limiter, watchdog) must sit *after* this module - software alone is
not a safety system.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from .geometry import LaserRig, PinholeCamera, point_ray_distance, ray_plane_z
from .tracker import Track


class Reason(str, Enum):
    FIRE = "fire"
    DISARMED = "disarmed"
    NO_TARGET = "no_target"
    COOLDOWN = "cooldown"
    CLASS = "class_confidence"
    YOUNG = "track_too_young"
    UNCERTAIN = "position_uncertain"
    FAST = "too_fast"
    RANGE = "out_of_range"
    ENVELOPE = "outside_angular_envelope"
    BYSTANDER = "non_target_near_beam"
    FORBIDDEN = "beam_lands_in_forbidden_zone"
    SLEWING = "turret_not_on_target"


@dataclass
class FireConfig:
    target_class: int = 0
    min_class_prob: float = 0.85
    min_hits: int = 6
    max_pos_sigma_m: float = 0.004
    max_speed_mps: float = 1.5
    min_range_m: float = 0.15
    max_range_m: float = 0.9
    pulse_s: float = 0.03
    cooldown_s: float = 0.25
    latency_s: float = 0.04          # capture -> beam on; measure it on the real system!
    bystander_margin_m: float = 0.03  # nothing else within this distance of the beam line
    ground_z_m: float | None = 0.6    # depth of the ground plane below the camera
    forbidden_zones_px: list = field(default_factory=list)  # polygons [(u, v), ...]
    # Steering lead: aim the turret at where the target will be when the turret actually
    # gets there = (capture -> PWM update) + servo lag + half a frame. None -> latency_s
    # (right for a near-instant galvo). For servos: ~0.025 + 0.015 + 0.004 s.
    steer_lead_s: float | None = None
    max_aim_error_deg: float = 0.5    # fire only if the turret is (estimated) this close


@dataclass
class Decision:
    fire: bool
    reason: Reason
    track_id: int | None = None
    aim_point: np.ndarray | None = None
    angles: np.ndarray | None = None        # beam angles needed at beam-on time
    steer_angles: np.ndarray | None = None  # what to command the turret now (with lead)


def point_in_polygon(pt, poly) -> bool:
    x, y = pt
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


class FireControl:
    def __init__(self, cfg: FireConfig, rig: LaserRig, cam: PinholeCamera, servo=None):
        """`servo`: optional actuators.ServoModel. If given, FireControl tracks the
        estimated turret position and only fires when it is on target at beam-on time."""
        self.cfg, self.rig, self.cam, self.servo = cfg, rig, cam, servo
        self.armed = False
        self._last_fire_t = -1e9
        self._last_cmd: np.ndarray | None = None
        self._last_t: float | None = None

    @staticmethod
    def sigma_across(tr: Track, direction: np.ndarray, dt: float) -> float:
        """1-sigma position error perpendicular to the beam, propagated `dt` ahead."""
        F = np.hstack([np.eye(3), dt * np.eye(3)])
        P = F @ tr.P @ F.T
        Pp = np.eye(3) - np.outer(direction, direction)
        return float(np.sqrt(max(np.linalg.eigvalsh(Pp @ P @ Pp).max(), 0.0)))

    def _score(self, tr: Track) -> float:
        return tr.class_probs[self.cfg.target_class] - 10 * tr.pos_sigma

    def decide(self, t_now: float, confirmed: list[Track], all_tracks: list[Track]) -> Decision:
        """`confirmed`: tracks eligible as targets. `all_tracks`: every live track, any class,
        confirmed or not (new detections become tentative tracks, so this covers them)."""
        c = self.cfg
        if self.servo is not None and self._last_cmd is not None:
            self.servo.step(self._last_cmd, t_now - self._last_t)
        self._last_t = t_now
        cands = [tr for tr in confirmed if tr.class_id() == c.target_class]
        if not cands:
            return Decision(False, Reason.NO_TARGET)
        tr = max(cands, key=self._score)
        aim = tr.predict_pos(t_now + c.latency_s)
        angles = self.rig.angles_for(aim)
        lead = c.latency_s if c.steer_lead_s is None else c.steer_lead_s
        steer = self.rig.angles_for(tr.predict_pos(t_now + lead))
        if self.rig.within_envelope(steer):
            self._last_cmd = steer
        d = Decision(False, Reason.FIRE, tr.id, aim, angles, steer)

        def no(r):
            d.reason = r
            return d

        if not self.armed:
            return no(Reason.DISARMED)
        if t_now - self._last_fire_t < c.cooldown_s:
            return no(Reason.COOLDOWN)
        if tr.class_probs[c.target_class] < c.min_class_prob:
            return no(Reason.CLASS)
        if tr.hits < c.min_hits:
            return no(Reason.YOUNG)
        origin, direction = self.rig.beam(angles)
        # Only uncertainty *across* the beam makes us miss; error along the beam is harmless.
        # This is why mono depth works when the laser sits close to the camera: the beam is
        # then nearly parallel to the camera ray, along which the depth error lies.
        if self.sigma_across(tr, direction, c.latency_s) > c.max_pos_sigma_m:
            return no(Reason.UNCERTAIN)
        if np.linalg.norm(tr.vel) > c.max_speed_mps:
            return no(Reason.FAST)
        if not (c.min_range_m <= aim[2] <= c.max_range_m):
            return no(Reason.RANGE)
        if not self.rig.within_envelope(angles):
            return no(Reason.ENVELOPE)

        for ob in all_tracks:
            if ob.id == tr.id:
                continue
            p = ob.predict_pos(t_now + c.latency_s)
            s = self.sigma_across(ob, direction, c.latency_s)
            if point_ray_distance(p, origin, direction) < c.bystander_margin_m + 2 * s:
                return no(Reason.BYSTANDER)

        if c.ground_z_m is not None and c.forbidden_zones_px:
            hit = ray_plane_z(origin, direction, c.ground_z_m)
            if hit is not None:
                uv = self.cam.project(hit)
                if any(point_in_polygon(uv, z) for z in c.forbidden_zones_px):
                    return no(Reason.FORBIDDEN)

        if self.servo is not None:
            at_fire = self.servo.predict(self._last_cmd, c.latency_s)
            if np.degrees(np.max(np.abs(at_fire - angles))) > c.max_aim_error_deg:
                return no(Reason.SLEWING)

        d.fire = True
        self._last_fire_t = t_now
        return d
