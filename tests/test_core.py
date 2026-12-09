import numpy as np
import pytest

from hornet_defense.calibration import fit_laser_rig
from hornet_defense.fire_control import FireConfig, FireControl, Reason
from hornet_defense.geometry import (LaserRig, PinholeCamera, parallax_miss, point_ray_distance)
from hornet_defense.sim import SimConfig, run
from hornet_defense.tracker import Measurement, Tracker, measurement_cov

CAM = PinholeCamera.from_fov(1536, 864, 66.0)


def probs(c):
    p = np.full(4, 0.02)
    p[c] = 0.94
    return p


# ------------------------------------------------------------------ geometry
def test_project_backproject_roundtrip():
    p = CAM.backproject(1000.0, 200.0, 0.4)
    assert np.allclose(CAM.project(p), [1000.0, 200.0])


def test_beam_hits_aimed_point():
    rig = LaserRig(t=np.array([0.05, -0.02, 0.01]), rotvec=np.array([0.05, -0.1, 0.02]))
    p = np.array([0.03, 0.08, 0.42])
    o, d = rig.beam(rig.angles_for(p))
    assert point_ray_distance(p, o, d) < 1e-9


def test_parallax_miss_matches_exact_geometry():
    b, z_true, z_est = 0.05, 0.40, 0.48
    rig = LaserRig(t=np.array([b, 0, 0]))
    o, d = rig.beam(rig.angles_for(np.array([0, 0, z_est])))
    exact = point_ray_distance(np.array([0, 0, z_true]), o, d)
    assert exact == pytest.approx(parallax_miss(b, z_true, z_est), rel=0.02)


def test_calibration_recovers_rig():
    true = LaserRig(t=np.array([0.04, 0.01, -0.005]), rotvec=np.array([0.02, -0.08, 0.01]),
                    gain=np.array([5800.0, -5900.0]), offset=np.array([2040.0, 2060.0]))
    rng = np.random.default_rng(1)
    cmds, pts = [], []
    for z in (0.35, 0.55):
        for u in np.linspace(300, 1200, 6):
            for v in np.linspace(150, 700, 5):
                p = CAM.backproject(u, v, z)
                cmds.append(true.command_for(p) + rng.normal(0, 0.5, 2))
                pts.append(p)
    init = LaserRig(t=np.array([0.03, 0, 0]), gain=np.array([5000.0, -5000.0]),
                    offset=np.array([2048.0, 2048.0]))
    rig, rms = fit_laser_rig(np.array(cmds), np.array(pts), init)
    assert rms < 0.02
    assert np.allclose(rig.t, true.t, atol=2e-3)


def test_calibration_rejects_single_plane():
    pts = np.array([CAM.backproject(u, 400, 0.4) for u in range(300, 1300, 100)])
    with pytest.raises(ValueError):
        fit_laser_rig(np.zeros((len(pts), 2)), pts, LaserRig())


# ------------------------------------------------------------------ tracker
def _meas(p, t, cls=0, zs=0.003):
    u, v = CAM.project(p)
    return Measurement(p, measurement_cov(CAM.ray(u, v), p[2], CAM.fx, 1.5, zs), probs(cls), (), t)


def test_tracker_estimates_velocity():
    tr = Tracker(4)
    v = np.array([0.2, -0.1, 0.05])
    rng = np.random.default_rng(0)
    for k in range(60):
        t = k / 60
        tr.update(t, [_meas(np.array([0, 0.05, 0.4]) + v * t + rng.normal(0, 3e-4, 3), t)])
    (track,) = tr.confirmed()
    assert np.allclose(track.vel, v, atol=0.03)


def test_tracker_keeps_two_targets_apart():
    tr = Tracker(4)
    for k in range(30):
        t = k / 60
        tr.update(t, [_meas(np.array([-0.05, 0, 0.4]), t, 0), _meas(np.array([0.05, 0, 0.4]), t, 1)])
    ids = sorted(x.class_id() for x in tr.confirmed())
    assert ids == [0, 1]


# ------------------------------------------------------------------ fire control
def _scene(objs):
    tr = Tracker(4)
    for k in range(20):
        t = k / 60
        tr.update(t, [_meas(p, t, c) for p, c in objs])
    return tr, t


def _fc(**kw):
    fc = FireControl(FireConfig(ground_z_m=0.6, **kw), LaserRig(t=np.array([0.03, 0, 0])), CAM)
    fc.armed = True
    return fc


def test_fires_on_lone_hornet():
    tr, t = _scene([(np.array([0.0, 0.05, 0.4]), 0)])
    assert _fc().decide(t, tr.confirmed(), tr.tracks).fire


def test_never_fires_when_disarmed():
    tr, t = _scene([(np.array([0.0, 0.05, 0.4]), 0)])
    fc = _fc()
    fc.armed = False
    assert fc.decide(t, tr.confirmed(), tr.tracks).reason == Reason.DISARMED


def test_does_not_target_european_hornet_or_bee():
    tr, t = _scene([(np.array([0.0, 0.05, 0.4]), 2), (np.array([0.1, 0.0, 0.4]), 1)])
    assert _fc().decide(t, tr.confirmed(), tr.tracks).reason == Reason.NO_TARGET


def test_bee_behind_hornet_blocks_shot():
    # bee 10 cm further along the same beam line -> the beam would continue into it
    rig = LaserRig(t=np.array([0.03, 0, 0]))
    h = np.array([0.0, 0.05, 0.4])
    o, d = rig.beam(rig.angles_for(h))
    bee = h + 0.1 * d
    tr, t = _scene([(h, 0), (bee, 1)])
    assert _fc().decide(t, tr.confirmed(), tr.tracks).reason == Reason.BYSTANDER


def test_forbidden_zone_blocks_shot():
    h = np.array([0.0, 0.05, 0.4])
    tr, t = _scene([(h, 0)])
    zone = [[0, 0], [1536, 0], [1536, 864], [0, 864]]  # whole image forbidden
    assert _fc(forbidden_zones_px=[zone]).decide(t, tr.confirmed(), tr.tracks).reason == Reason.FORBIDDEN


# ------------------------------------------------------------------ closed loop
@pytest.mark.parametrize("mode,offset,min_hit", [("stereo", 0.10, 0.9), ("mono", 0.0, 0.9)])
def test_closed_loop_hit_rate(mode, offset, min_hit):
    r = run(SimConfig(mode=mode, laser_offset_m=offset, duration_s=15))
    assert r["shots"] > 20
    assert r["hit_rate"] >= min_hit
    assert r["bees_in_beam"] == 0


def test_mono_with_large_offset_refuses_rather_than_misses():
    r = run(SimConfig(mode="mono", laser_offset_m=0.10, duration_s=15))
    assert r["shots"] == 0 or r["hit_rate"] > 0.8


# ------------------------------------------------------------------ stereo matcher
def test_stereo_template_match_subpixel():
    cv2 = pytest.importorskip("cv2")
    from hornet_defense.stereo import match_disparity

    rng = np.random.default_rng(0)
    base = cv2.GaussianBlur((rng.random((200, 800)) * 255).astype(np.uint8), (0, 0), 2)
    true_d = 123.4
    M = np.float32([[1, 0, -true_d], [0, 1, 0]])
    right = cv2.warpAffine(base, M, (800, 200), flags=cv2.INTER_CUBIC)
    d = match_disparity(base, right, (400, 80, 440, 110), 40, 300)
    assert d == pytest.approx(true_d, abs=0.3)


# ------------------------------------------------------------------ servo turret
def test_servo_model_rate_limit_and_settle():
    from hornet_defense.actuators import ServoModel

    m = ServoModel(rate_rad_s=np.radians(500), tau_s=0.015)
    m.step(np.radians([20, 0]), 0.01)
    assert np.degrees(m.pos[0]) < 5.0 + 1e-6          # can't move more than 500 deg/s * 10 ms
    for _ in range(100):
        m.step(np.radians([20, 0]), 0.002)
    assert abs(np.degrees(m.pos[0]) - 20) < 0.05       # settles after 200 ms


def test_fire_control_waits_for_servo():
    from hornet_defense.actuators import ServoModel

    tr, t = _scene([(np.array([0.08, 0.05, 0.4]), 0)])   # target ~11 deg off axis, turret at 0
    fc = FireControl(FireConfig(ground_z_m=0.6), LaserRig(t=np.array([0.03, 0, 0])), CAM, ServoModel())
    fc.armed = True
    assert fc.decide(t, tr.confirmed(), tr.tracks).reason == Reason.SLEWING
    fired = False
    for k in range(1, 30):                               # target holds still, turret catches up
        d = fc.decide(t + k / 60, tr.confirmed(), tr.tracks)
        fired |= d.fire
    assert fired


def test_closed_loop_with_servos():
    r = run(SimConfig(mode="stereo", laser_offset_m=0.05, duration_s=15, actuator="servo"))
    assert r["shots"] > 20 and r["hit_rate"] >= 0.85 and r["bees_in_beam"] == 0


def test_turret_cad_has_no_collisions():
    pytest.importorskip("cadquery")
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("turret", Path(__file__).parents[1] / "cad" / "turret.py")
    turret = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(turret)
    base, yoke, cradle = turret.build(check=False)
    d = turret.make_dummies(turret.S["horn_face"], turret.WALL + turret.TILT_H)
    o = (0, 0, turret.S["horn_face"] + turret.WALL + turret.TILT_H)
    for ang in (-40, -20, 0, 20, 40):
        mov = cradle.union(d["laser"]).rotate(o, (1, 0, o[2]), ang)
        assert turret.vol(mov, yoke) < 1e-3 and turret.vol(mov, d["tilt_servo"]) < 1e-3
    assert turret.vol(base, d["pan_servo"]) < 1e-3
