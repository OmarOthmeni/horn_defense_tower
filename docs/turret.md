# Laser turret: parts, printing, wiring, assembly, calibration

Two hobby servos in a printed pan-tilt gimbal, driven **directly by the Raspberry Pi 5** (no microcontroller). The design files are [cad/turret.py](../cad/turret.py) (parametric CadQuery). Ready-to-print files are in [cad/out/](../cad/out/): `base.stl`, `yoke.stl`, `cradle.stl`, plus `turret_assembly.step` for FreeCAD/Onshape.

![preview](../cad/out/preview.png)

## 1. How it moves (and why it's built this way)

- The **pan axis** (Z in the CAD) and **tilt axis** (X) cross at one point. The laser bore runs through that point, so the beam always comes from the same place, whatever the angles. That's exactly the model the software calibrates (`LaserRig`).
- At zero command the beam is **perpendicular to the pan axis**. If the beam were parallel to the pan axis, panning would do nothing (gimbal lock). **Mount the turret with the pan axis horizontal**, beside the cameras, with the beam pointing down at the flight zone.
- Mount it so the gimbal centre is **≤ 3 cm from the left camera's lens**. That keeps mono mode usable as a fallback (README §2). In stereo mode the offset doesn't matter.
- The CAD script checks clearances automatically. Tilt ±40° and pan ±60° are collision-free (`python cad/turret.py`).

## 2. Parts list

| Qty | Part | Notes |
|---|---|---|
| 2 | Standard-size **digital** servo, metal gears, ball-bearing output, **180°** travel | Pick one that supports **333 Hz** frames, has dead-band ≤ 3 µs, and moves at ≤ 0.12 s/60° at 6 V. DS3218-class servos are cheap and common; better-centering brands cost more and are worth it. Prefer 180° over 270°, since it gives more resolution per degree. Measure the body and edit `SERVO` in the CAD before printing. |
| 2 | 25T aluminium disc horn (Ø ~25 mm, 4 × M3 holes on an 18 mm circle) | Edit `HORN` if your horn differs |
| 1 | 623ZZ bearing (3 × 10 × 4 mm) + M3×12 screw + 2 washers | Tilt axle on the -X arm |
| 1 | Class 2 alignment laser, 12 mm module, 650 nm, ≤ 1 mW | For all development and calibration |
| 1 | Effector laser | **Not chosen yet.** Decide with the safety officer (README §4). The cradle bore is parametric (`LASER["d"]`). |
| 1 | NE555 (or TLC555), 2N3904/BC547 NPN, 1N4148, R: 1 k, 10 k ×3, 47 k, 100 Ω, 100 k; C: 10 nF ×2, 1 µF film, 1000 µF/16 V | Laser pulse limiter (§4) |
| 1 | Logic-level N-MOSFET (AO3400 / IRLZ44N), or use the laser driver's TTL input | |
| 1 | Key switch + 2-pole latching e-stop (NC) | Laser enable chain |
| 1 | 6 V / 5 A UBEC (from a 7–12 V supply) for the servos | **Never** power servos from the Pi |
| — | M3 screws/nuts, Dupont wires, perfboard | |

## 3. Printing

PETG or ASA (outdoor UV and heat; PLA creeps in summer sun). Use 0.2 mm layers, 4 perimeters, 40 % gyroid, and no supports.

| Part | Orientation | Approx. volume |
|---|---|---|
| `base.stl` | bottom plate on the bed | 31 cm³ |
| `yoke.stl` | floor on the bed | 25 cm³ |
| `cradle.stl` | –Z face on the bed (clamp slit up) | 18 cm³ |

The holes for self-tapping M3 screws (servo ears, horn screws) are printed at 2.6–3.0 mm on purpose. The tilt axle hole in the cradle is a 2.5 mm pilot: tap it to M3 or use a heat-set insert.

To change anything (other servo, other laser, more tilt clearance), edit the parameter block at the top of `cad/turret.py`, then run:

```bash
pip install cadquery trimesh matplotlib
python cad/turret.py && python cad/render.py
```

## 4. Wiring (everything on the Pi 5)

```
 Pi 5 header                                   Servo power (6 V UBEC, own supply)
 ───────────                                   ──────────────────────────────────
 GPIO18 (pin 12) ── signal ──► PAN servo        +6V ──┬── servo red (both)
 GPIO19 (pin 35) ── signal ──► TILT servo             └── 1000 µF ── GND
 GND    (pin 14) ─────────────────────────────────────────── GND (common ground!)

 GPIO27 (pin 13) ── 1k ──► NPN ──► alignment laser (−)        alignment laser (+) ── 5V

 GPIO17 (pin 11) ── 1k ──► NPN base                    555 one-shot (5 V)
                           NPN collector ─┬─ 10k ── 5V
                                          └─ 10nF ──┬── TRIG (2)      THRES(6)+DISCH(7) ─┬─ 47k ── 5V
                                                    ├─ 10k ── 5V                         └─ 1µF ── GND
                                                    └─ 1N4148 (to 5V)  CONT(5) ── 10nF ── GND
                           5V ── KEY ── E-STOP(pole A) ──┬── RESET (4)
                                                         └── 10k ── GND
                           OUT (3) ── 100Ω ──► laser driver TTL / MOSFET gate (100k to GND)

 Laser supply (+) ── KEY ── E-STOP(pole B) ── laser driver
```

Why the 555 circuit matters:
- The 10 nF coupling capacitor makes the 555 trigger on the **edge** of GPIO17, not its level. If the Pi crashes with GPIO17 stuck high, the laser still gets **one** pulse of at most 1.1 × 47 kΩ × 1 µF ≈ **52 ms**, then stays off.
- The key switch and e-stop work twice: they cut the laser **supply** (pole B) and hold the 555 in reset (pole A).
- GPIO17 and GPIO27 have pull-downs at boot, so the lasers stay off while the Pi boots.

Pi configuration:

```bash
# /boot/firmware/config.txt
dtoverlay=pwm-2chan,pin=18,func=2,pin2=19,func2=2   # hardware PWM on GPIO18/19
dtparam=watchdog=on                                  # reboot if the OS hangs
# /etc/systemd/system.conf
RuntimeWatchdogSec=10
```

The servo signals are 3.3 V straight from the GPIO. Most digital servos accept that. If one jitters, add a 74AHCT125 buffer powered from 5 V.

## 5. Assembly

1. Bolt the pan servo into `base` (ears on top, 4 × M3 self-tapping). The shaft should be at the end nearer the cable slot.
2. Centre both servos: run `python -c "from hornet_defense.actuators import PiServoPanTilt as P; P()"` to send 1500 µs to both. Then fit the horns so that "centre" means **yoke square to the base** and **laser perpendicular to the pan axis**.
3. Screw `yoke` to the pan horn (4 × M3).
4. Push the tilt servo body through the window of the tall arm from the inside (ears against the inner face), and screw it down.
5. Press the 623 bearing into the short arm from the outside.
6. Clamp the laser in `cradle` (2 × M3 across the slit). Screw the tilt horn to the cradle's +X face, then put the cradle on the tilt servo spline. Fit the M3 axle through the bearing into the cradle, with a washer between them.
7. Check the full travel by hand **before** powering anything.

## 6. Calibration and timing (do both before any real laser)

```bash
# 1. stereo calibration (chessboard)                      -> calib/stereo.npz
python scripts/calibrate_stereo.py data/calib/<run> --board 9 6 --square 0.025
# 2. turret: two board positions, alignment laser          -> calib/laser_rig.npz
python scripts/calibrate_laser.py --out calib/s1.npz
python scripts/calibrate_laser.py --out calib/s2.npz        # board ~15 cm higher or tilted
python scripts/calibrate_laser.py --fit calib/s1.npz calib/s2.npz
# 3. timing                                                 -> numbers for config/default.yaml
python scripts/measure_turret.py --axis 0
python scripts/measure_turret.py --axis 1
```

Targets: calibration RMS **< 0.3°** (about 2 mm at 40 cm). If it's worse, check for loose horn screws, backlash and gear play.

**Timing matters as much as calibration.** In simulation, getting the servo command delay wrong by 10 ms drops the hit rate from 96 % to 87 %, and by 20 ms to 78 %. Re-run `measure_turret.py` whenever you change servos, frame rate or the detector model.

Expected performance (simulation, hawking hornet at ~40 cm, 60 Hz detections, servo dead-band 0.25° and backlash 0.3°):

| setup | hit rate | median miss |
|---|---|---|
| stereo + ideal actuator | 97 % | 2.6 mm |
| **stereo + servos** | **96 %** | 2.8 mm |
| mono (2 cm offset) + servos | 85 % | 3.6 mm |

## 7. Upgrade path

If servos turn out to be the limit (backlash > 0.5°, or hornets moving faster than the servos can follow), the same software drives an ILDA galvo set (`steering: galvo`, `GalvoMCP4922`). Only the mechanical mount changes.
