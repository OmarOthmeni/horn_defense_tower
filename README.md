# Hornet defense: vision-guided laser against *Vespa velutina*

Two fixed cameras (stereo) on top of the hive look down at the flight zone in front of the entrance. A YOLO detector runs on the **Hailo-8L** (Raspberry Pi 5 AI Kit). Each insect is tracked in 3D. When a confirmed Asian hornet is locked and nothing else is near the beam line, a **3D-printed servo pan-tilt turret** fires a short laser pulse. Everything runs on the Raspberry Pi 5; there is no microcontroller.

> **Status:**
> - Done and tested: the core (geometry, 3D tracking, fire control, calibration, closed-loop simulator incl. servo dynamics), 20 tests.
> - Ready to print: the turret CAD (collision-checked).
> - Written but **not yet tested on hardware**: the camera, Hailo, PWM and GPIO drivers.
> - No trained model yet: data collection comes first.

---

## 1. What already exists

| Project | What it gives you | What it doesn't |
|---|---|---|
| **VespAI** (Univ. Exeter, *Communications Biology* 2024). Code + validation data at `github.com/andrw3000/vespai`, CC BY-NC-SA 4.0 | Raspberry Pi hornet detector (YOLOv5 + ViBe motion pre-filter), 3,302 labelled images (velutina / crabro / other), hardware manual | Bait-station side view; detection only, no tracking or laser |
| **"AI-equipped wasp and Asian hornet sentry gun"** (hackaday.io #161581) | Same idea as ours: camera-guided laser | Concept / build log only. No tested, reusable design |
| **Honeybee Booth** (MagPi) | Pi + TensorFlow hive-entrance classifier; code and 3D models on GitHub | Classification only, different hornet species (*V. mandarinia*) |
| **Roboflow Universe** datasets | Many YOLO-format *V. velutina* / *V. crabro* / bee sets (some CC BY 4.0) | Mostly side-view photos, inconsistent classes |

**Bottom line:** detection is a solved-ish problem you can bootstrap from. As far as I can find, there is **no open-source, tested hornet-laser system** with printable mechanics, so the tracking, targeting, calibration and safety parts are new work. 3D-printable parts exist only for generic pieces (Pi 5 cases, Pi-camera mounts, galvo mounts on Printables/Thingiverse). The **camera + laser bracket must be designed by us**, because its geometry (camera–laser offset, stereo baseline) is a design parameter (see §2).

## 2. One camera or two?

The camera and the laser are **not on the same axis**. One pixel gives you a *ray*, not a point. The laser, sitting at offset `b` from the camera, needs the **depth** to aim at the right point on that ray. A depth error `ΔZ` gives a lateral miss of

```
miss ≈ b · |ΔZ| / Z            (hornet thorax ≈ 6–8 mm wide → we need miss ≲ 5 mm)
```

The depth options are:

- **Mono, depth from apparent size.** `Z = f·L/l_px`, with ±20 % error (orientation, wings, blur). This works **only if the laser is very close to the camera** (`b` ≲ 2 cm). Then the beam is almost parallel to the camera ray, and depth error mostly runs *along* the beam, where it doesn't matter.
- **Stereo, two Pi cameras.** The Pi 5 has **two CSI ports**. With a 6 cm baseline at 40 cm and ±0.5 px disparity, depth error is about 1 mm. The laser can then go anywhere. Cheap: we only run the detector on the left image, then match each box along the epipolar line in the right image (~1 ms).
- **Co-axial laser** (dichroic beam-splitter in front of the lens). This gives `b = 0`, so no depth is needed at all. It's the most precise option, but optically fiddly and puts laser light into the camera path. You said you don't want it, and stereo gets the same result.

The closed-loop simulator (`python -m hornet_defense.sim`) runs the real tracker and fire-control code. It simulates a hawking hornet ~40 cm below the camera, 3 bees/s crossing, 60 Hz detections and 40 ms capture-to-beam latency:

```
mode            offset   shots   hit%  med mm  p90 mm  bee hits
mono               0cm     666    97%     2.5     4.9         0
mono               2cm     648    85%     3.5     6.7         0
mono               5cm       0     0%     nan     nan         0   <- fire control refuses: too uncertain
mono*              5cm     659    51%     6.1    12.3         0   <- what happens if it fired anyway
mono*             10cm     568    29%    10.2    22.4         0
stereo             5cm     639    97%     2.6     4.7         0
stereo            10cm     611    96%     2.6     4.7         0
mono+servo         2cm     661    85%     3.6     6.7         0
stereo+servo       5cm     647    96%     2.8     5.1         0
* = uncertainty gate disabled.  +servo = realistic hobby-servo turret (delay, rate limit, lag,
    0.25 deg dead-band, 0.3 deg backlash); other rows = ideal instant actuator
```

Turret (servo) results are in [docs/turret.md](docs/turret.md#6-calibration-and-timing-do-both-before-any-real-laser). With stereo and realistic digital servos, about **96 %** of simulated shots hit.

**Recommendation:** build for **stereo** (a second Camera Module 3 is ~€25; it also gives you ground-truth depth for the dataset). Keep the laser **within ~2–3 cm of the left camera** anyway. Then mono mode remains a working fallback, and the bracket stays compact. The code supports both modes (`depth_mode:` in `config/default.yaml`).

Other design consequences from the same model:
- **Timing matters more than detection fps.** A hornet hawking at ~0.15 m/s moves 6 mm in 40 ms. The turret follows the target continuously with the laser off. It is aimed `steer_lead_s` ahead (to cover command delay and servo lag), and the laser fires only when the servo model says the turret is on target. **Measure the timing** with `scripts/measure_turret.py`: a 20 ms error costs about 20 % of hits.
- **Servos work if driven well.** Use digital servos on the Pi 5's **hardware PWM** at 333 Hz, not a PCA9685 (whose 4.9 µs steps are ~0.9°). Backlash and dead-band of a few tenths of a degree are acceptable at 40 cm. A galvo set remains a drop-in upgrade (`steering: galvo`).
- **Short exposure** (≤ 1.5 ms) to freeze the insect; 1536×864 @ 120 fps mode of the IMX708. At 40 cm a hornet is ~70 px long.

## 3. Architecture

```
 Pi Cam L ─┐          ┌────────────┐  boxes   ┌──────────────┐ 3D pts ┌─────────┐ tracks ┌──────────────┐
 Pi Cam R ─┴─rectify─►│ YOLO on    ├─────────►│ depth: size  ├───────►│ 3D CV   ├───────►│ fire control │
           (stereo)   │ Hailo-8L   │          │ or disparity │  +cov  │ Kalman  │        │  + safety    │
                      └────────────┘          └──────────────┘        └─────────┘        └──────┬───────┘
                                                                                      angles │ fire?
                                       laser→camera calibration (t, R, gain, offset) ───────►│
                                                  Pi 5 hardware PWM ─► pan/tilt servos ◄┘   GPIO ─► 555 one-shot ─► laser
```

| File | Role |
|---|---|
| [hornet_defense/geometry.py](hornet_defense/geometry.py) | pinhole camera, laser rig model, depth estimators, parallax formula |
| [hornet_defense/tracker.py](hornet_defense/tracker.py) | multi-target 3D constant-velocity Kalman, anisotropic (ray-aligned) measurement noise, Mahalanobis gating |
| [hornet_defense/fire_control.py](hornet_defense/fire_control.py) | target selection, lead prediction, all fire interlocks (see §4) |
| [hornet_defense/perception.py](hornet_defense/perception.py) | detections → 3D measurements (mono / stereo) |
| [hornet_defense/detector.py](hornet_defense/detector.py) | Hailo-8L (`hailo_platform`) and Ultralytics backends |
| [hornet_defense/stereo.py](hornet_defense/stereo.py) | rectification + sub-pixel per-box disparity |
| [hornet_defense/camera.py](hornet_defense/camera.py) | Picamera2 mono/stereo sources, video replay |
| [hornet_defense/actuators.py](hornet_defense/actuators.py) | Pi 5 hardware-PWM servos, servo dynamics model, GPIO laser, galvo (upgrade), dry-run drivers |
| [hornet_defense/calibration.py](hornet_defense/calibration.py) | laser-spot detection, least-squares rig fit (needs ≥ 2 depths) |
| [hornet_defense/app.py](hornet_defense/app.py) | main loop, logging, live view |
| [hornet_defense/sim.py](hornet_defense/sim.py) | closed-loop simulator used for the table above |
| [scripts/](scripts/) | field data collection, stereo / laser calibration, turret timing measurement, dataset merging |
| [cad/turret.py](cad/turret.py) → [cad/out/](cad/out/) | parametric pan-tilt turret: printable STLs + STEP assembly |
| [docs/turret.md](docs/turret.md) | turret parts list, printing, **wiring**, assembly, calibration |
| [docs/data_and_training.md](docs/data_and_training.md) | dataset plan, labelling, YOLO training, Hailo-8L compilation |

## 4. Safety: read this before powering a laser

The software fires only if **all** of these hold on the current frame:
- the system was started with `--arm`;
- the target class is `vespa_velutina` with smoothed probability ≥ 0.85, and the track has existed ≥ 6 frames;
- the position uncertainty *across the beam* is ≤ 4 mm, and the target's speed and range are plausible;
- the beam stays inside the angular envelope;
- **no other tracked object** (bee, European hornet, anything) is within 3 cm + 2σ of the beam's full line, *including beyond the target*;
- the beam's ground impact is not inside a forbidden zone (e.g. the hive entrance or landing board);
- the servo model says the turret will be within 0.5° of the aim point when the laser turns on.

Software is not a safety system. Before any laser above class 2, you also need:
- **Hardware** (circuit in [docs/turret.md](docs/turret.md#4-wiring-everything-on-the-pi-5)):
  - a key switch and a 2-pole e-stop that cut the laser supply;
  - an edge-triggered **555 one-shot** that caps every pulse at ~50 ms, even if the Pi hangs with the pin high;
  - the Pi's hardware watchdog;
  - a **matte backstop** so the beam can only point down at the ground. Never up, and never towards where people stand.
- **People:** laser goggles for the wavelength, and do all calibration and tests at alignment power. Go through your school's **laser safety officer**. In France, possessing and using lasers above class 2 outside an authorised professional or research setting is restricted, so this has to run as an institutional project with a risk assessment.
- **Ecology:** *V. crabro* (European hornet) is native and must not be hit. That's why it has its own class, and why the class confidence threshold is high.

Laser power and wavelength (what actually disables a hornet) are still open. Decide them with the safety officer; everything here can be developed with a low-power alignment diode.

## 5. Getting started

```bash
pip install -e ".[dev]"
pytest                                   # 20 tests: geometry, tracker, fire control, calibration, servos, CAD, closed loop
python -m hornet_defense.sim             # mono vs stereo, ideal vs servo comparison
pip install -e ".[cad]" && python cad/turret.py && python cad/render.py   # regenerate the turret
```

On the Pi 5 (Raspberry Pi OS 64-bit, AI Kit installed):

```bash
sudo apt install hailo-all python3-picamera2 python3-gpiozero
python -m venv --system-site-packages .venv && . .venv/bin/activate   # keeps apt's picamera2/hailo visible
pip install -e .
python scripts/collect_data.py --stereo --every 600            # start collecting NOW
python scripts/calibrate_stereo.py data/calib/<run> --board 9 6 --square 0.025
python scripts/calibrate_laser.py --out calib/s1.npz           # 2 board positions, then --fit (docs/turret.md §6)
python scripts/measure_turret.py --axis 0                      # timing -> config
python -m hornet_defense.app                                   # dry run: logs decisions, never fires
```

## 6. Roadmap

1. **Print and assemble the turret** ([docs/turret.md](docs/turret.md)). First measure your servos and edit `SERVO` in `cad/turret.py`. Mount the turret on your existing camera/Pi holder: pan axis horizontal, gimbal centre ≤ 3 cm from the left camera.
2. **Data collection** on the real hive (Aug–Oct peak), with labelling and training (see the docs).
3. Bench tests with dry-run drivers, then the servos + alignment diode. Then **measure timing** and the calibration RMS.
4. Replay recorded footage through `app --source` and tune the fire-control thresholds on real tracks.
5. Add undistortion for mono mode, and a monitoring dashboard (shots, hits, bee-near-miss events).

Sources: [VespAI paper](https://www.nature.com/articles/s42003-024-05979-z) · [VespAI on raspberrypi.com](https://www.raspberrypi.com/news/track-asian-hornets-with-vespai-magpimonday/) · [Hackaday sentry-gun project](https://hackaday.io/project/161581-ai-equiped-wasp-and-asian-hornet-sentry-gun) · [Honeybee Booth](https://www.hackster.io/news/the-raspberry-pi-powered-tensorflow-honeybee-booth-keeps-an-electronic-eye-out-for-murder-hornets-8b130d6fc5cc) · [Roboflow V. crabro & V. velutina dataset](https://universe.roboflow.com/hornet-behavior/-augmented-vespa-crabro-and-vespa-velutina)
