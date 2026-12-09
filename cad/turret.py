"""Parametric pan-tilt laser turret (CadQuery). Generates printable STLs + a STEP assembly.

    pip install cadquery
    python cad/turret.py                 # -> cad/out/*.stl, cad/out/turret_assembly.step

Kinematics (matches hornet_defense.geometry.LaserRig):
  * pan axis  = Z of this file, tilt axis = X, beam at zero command = +Y.
  * The beam line passes through the intersection of both axes (gimbal centre O),
    so the laser "origin" does not move when the turret turns.
  * Pan axis must NOT be parallel to the beam (gimbal lock). Mount the turret so the
    pan axis is HORIZONTAL and the beam points down at the flight zone.

Parts (print in PETG or ASA, 4 perimeters, 40 % gyroid, no supports needed if printed
in the orientation noted below):
  base    - holds the pan servo; screws onto your camera / Pi holder.   print: bottom down
  yoke    - U-bracket on the pan horn; carries the tilt servo + bearing. print: plate down
  cradle  - clamps the laser module; tilt horn on +X, M3 axle on -X.     print: -Z face down

ALL servo numbers below are for a "standard size" servo (DS3218 / MG996R class). Measure
yours with calipers and edit SERVO before printing.
"""
from pathlib import Path

import cadquery as cq

# ----------------------------------------------------------------------------- parameters
SERVO = dict(
    L=40.5,               # body length (along the line through the output shaft)
    W=20.2,               # body width
    below_flange=27.0,    # body height from bottom to underside of the flange ears
    ear_span=54.5,        # total length across the mounting ears
    ear_t=2.5,            # ear thickness
    hole_dx=49.5,         # ear hole spacing along L
    hole_dy=10.0,         # ear hole spacing along W
    shaft_off=10.0,       # shaft axis offset from body centre along L
    horn_face=16.5,       # underside of ears -> outer face of the mounted disc horn
)
HORN = dict(bolt_circle=18.0, hole_d=3.3, hub_clear_d=9.5, hub_clear_depth=4.0)  # 25T alu disc horn
LASER = dict(d=12.0, clearance=0.25, length=36.0)   # common 12 mm diode module; edit for yours
BEARING = dict(od=10.0, w=4.0, id=3.0)              # 623ZZ
TOL = 0.3          # printing clearance for pockets/windows
M3 = 3.4           # clearance hole
WALL = 4.0
TILT_H = 32.0      # tilt axis height above the yoke floor (clearance for tilting the module)
CRADLE_HALF_X = 12.0
CRADLE_Z = (-11.0, 14.0)

S = SERVO
OUT = Path(__file__).parent / "out"


def holes_on_circle(wp, r, d, n=4, start_deg=45):
    import math
    pts = [(r * math.cos(math.radians(start_deg + i * 360 / n)),
            r * math.sin(math.radians(start_deg + i * 360 / n))) for i in range(n)]
    return wp.pushPoints(pts).hole(d)


# ----------------------------------------------------------------------------- base
def make_base():
    """Pan servo hangs through the top plate (ears on top); pan shaft at the origin."""
    cx = S["shaft_off"]                       # body centre x (shaft at x = 0)
    x0, x1 = cx - S["ear_span"] / 2 - 6, cx + S["ear_span"] / 2 + 6
    y = S["W"] / 2 + TOL + WALL + 2
    depth = S["below_flange"] + 6             # room for the servo body + cable bend
    top = (cq.Workplane("XY").box(x1 - x0, 2 * y, WALL, centered=(False, True, False))
           .translate((x0, 0, -WALL)))
    top = top.cut(cq.Workplane("XY").box(S["L"] + 2 * TOL, S["W"] + 2 * TOL, 50)
                  .translate((cx, 0, 0)))
    ears = [(cx + sx * S["hole_dx"] / 2, sy * S["hole_dy"] / 2) for sx in (-1, 1) for sy in (-1, 1)]
    top = top.cut(cq.Workplane("XY").pushPoints(ears).circle(M3 / 2 - 0.4).extrude(-WALL)
                  .translate((0, 0, 0)))  # M3 self-tapping into plastic
    walls = (cq.Workplane("XY").box(x1 - x0, WALL, depth, centered=(False, True, False))
             .translate((x0, y - WALL / 2, -WALL - depth)))
    walls = walls.union(walls.mirror("XZ"))
    bottom = (cq.Workplane("XY").box(x1 - x0, 2 * y, WALL, centered=(False, True, False))
              .translate((x0, 0, -2 * WALL - depth)))
    # mounting holes: 4 in the bottom (M3, 20 mm grid in y) and 2 on the +Y wall
    mx = [x0 + 8, x1 - 8]
    bottom = bottom.cut(cq.Workplane("XY").pushPoints([(x, sy * 10) for x in mx for sy in (-1, 1)])
                        .circle(M3 / 2).extrude(-WALL).translate((0, 0, -WALL - depth)))
    base = top.union(walls).union(bottom)
    side = (cq.Workplane("XZ").pushPoints([(x, -WALL - depth / 2) for x in mx]).circle(M3 / 2)
            .extrude(-(y + 1)))  # through +Y wall only
    base = base.cut(side.translate((0, 0, 0)).intersect(
        cq.Workplane("XY").box(x1 - x0, WALL + 2, 200, centered=(False, True, True))
        .translate((x0, y - WALL / 2, 0))))
    # cable slot in the bottom at the shaft end
    base = base.cut(cq.Workplane("XY").box(10, 12, WALL + 2).translate((x0 + 4, 0, -1.5 * WALL - depth)))
    return base


# ----------------------------------------------------------------------------- yoke
def yoke_geometry():
    """x positions of the arm inner faces, derived from the cradle + tilt servo stack."""
    x_horn = CRADLE_HALF_X + 2.0              # cradle +X face (with horn hub recess)
    arm_pos_in = x_horn + S["horn_face"]      # tilt-servo ears sit on this inner face
    arm_neg_in = -(CRADLE_HALF_X + 2.0)       # 2 mm gap for an M3 washer
    return x_horn, arm_pos_in, arm_neg_in


def make_yoke():
    """Floor sits on the pan horn (floor bottom at z = 0 in this part's frame)."""
    x_horn, a_pos, a_neg = yoke_geometry()
    t = WALL
    floor_y = S["W"] / 2 + 8
    floor = (cq.Workplane("XY").box(a_pos + t - (a_neg - t), 2 * floor_y, t, centered=(False, True, False))
             .translate((a_neg - t, 0, 0)))
    floor = floor.cut(cq.Workplane("XY").circle(HORN["hub_clear_d"] / 2).extrude(t))
    floor = holes_on_circle(floor.faces(">Z").workplane(centerOption="CenterOfBoundBox")
                            .center(-(a_pos + a_neg) / 2, 0), HORN["bolt_circle"] / 2, HORN["hole_d"])
    zt = t + TILT_H                            # tilt axis height in yoke frame
    # +X arm: tilt servo, body along +Z, shaft at (y=0, z=zt), shaft pointing -X
    body_cz = zt + S["shaft_off"]
    arm_top = body_cz + S["ear_span"] / 2 + 5
    arm_pos = (cq.Workplane("XY").box(t, 2 * floor_y, arm_top, centered=(False, True, False))
               .translate((a_pos, 0, 0)))
    win = cq.Workplane("XY").box(t + 2, S["W"] + 2 * TOL, S["L"] + 2 * TOL).translate((a_pos + t / 2, 0, body_cz))
    arm_pos = arm_pos.cut(win)
    ears = [(sy * S["hole_dy"] / 2, body_cz + sz * S["hole_dx"] / 2) for sy in (-1, 1) for sz in (-1, 1)]
    arm_pos = arm_pos.cut(cq.Workplane("YZ").pushPoints(ears).circle(M3 / 2 - 0.4).extrude(t)
                          .translate((a_pos, 0, 0)))
    # -X arm: 623 bearing pocket (from outside) + axle clearance
    arm_neg_top = zt + BEARING["od"] / 2 + 8
    arm_neg = (cq.Workplane("XY").box(t + 2, 2 * floor_y, arm_neg_top, centered=(False, True, False))
               .translate((a_neg - t - 2, 0, 0)))
    arm_neg = arm_neg.cut(cq.Workplane("YZ").center(0, zt).circle(BEARING["od"] / 2 + 0.1)
                          .extrude(BEARING["w"]).translate((a_neg - t - 2, 0, 0)))
    arm_neg = arm_neg.cut(cq.Workplane("YZ").center(0, zt).circle(BEARING["id"] / 2 + 1.2)
                          .extrude(t + 2).translate((a_neg - t - 2, 0, 0)))
    # gussets between floor and arms, at the Y edges (clear of the servo ears and cradle)
    yoke = floor.union(arm_pos).union(arm_neg)
    g = 12.0
    for sy in (-1, 1):
        yc = sy * (floor_y - 2.5)
        tri_p = (cq.Workplane("XZ").polyline([(a_pos, t), (a_pos - g, t), (a_pos, t + g)]).close()
                 .extrude(2.5, both=True).translate((0, yc, 0)))
        tri_n = (cq.Workplane("XZ").polyline([(a_neg, t), (a_neg + 8, t), (a_neg, t + 8)]).close()
                 .extrude(2.5, both=True).translate((0, yc, 0)))
        yoke = yoke.union(tri_p).union(tri_n)
    return yoke, zt


# ----------------------------------------------------------------------------- cradle
def make_cradle():
    """Gimbal centre O at the origin; laser bore along Y through O; tilt axis = X."""
    x_horn, _, _ = yoke_geometry()
    z0, z1 = CRADLE_Z
    Lc = LASER["length"]
    c = (cq.Workplane("XY").box(x_horn + CRADLE_HALF_X, Lc, z1 - z0, centered=False)
         .translate((-CRADLE_HALF_X, -Lc / 2, z0)))
    bore = cq.Workplane("XZ").circle(LASER["d"] / 2 + LASER["clearance"]).extrude(Lc / 2 + 1, both=True)
    c = c.cut(bore)
    # clamp slit (top) + two M3 clamp screws across it
    c = c.cut(cq.Workplane("XY").box(1.6, Lc + 2, z1).translate((0, 0, z1 / 2 + 0.01)))
    clamp = cq.Workplane("YZ").pushPoints([(-Lc / 2 + 7, 9.5), (Lc / 2 - 7, 9.5)]).circle(M3 / 2) \
        .extrude(x_horn + CRADLE_HALF_X + 2).translate((-CRADLE_HALF_X - 1, 0, 0))
    c = c.cut(clamp)
    # +X face: horn bolt pattern + hub recess, centred on the tilt axis
    horn_face = cq.Workplane("YZ").workplane(offset=x_horn)
    c = c.cut(horn_face.circle(HORN["hub_clear_d"] / 2).extrude(-HORN["hub_clear_depth"]))
    import math
    r = HORN["bolt_circle"] / 2
    pts = [(r * math.cos(math.radians(a)), r * math.sin(math.radians(a))) for a in (45, 135, 225, 315)]
    c = c.cut(horn_face.pushPoints(pts).circle(HORN["hole_d"] / 2 - 0.5).extrude(-10))  # self-tap
    # -X face: M3 axle (tap or heat-set insert, 2.5 mm pilot)
    c = c.cut(cq.Workplane("YZ").workplane(offset=-CRADLE_HALF_X).circle(1.25).extrude(10))
    return c


# ----------------------------------------------------------------------------- dummies
def make_dummies(z_yoke, zt):
    """Servos, horns and laser module as simple solids - for clearance checks and preview only."""
    x_horn, a_pos, _ = yoke_geometry()
    body_h_top = 8.0  # body above the ears
    pan = (cq.Workplane("XY").box(S["L"], S["W"], S["below_flange"], centered=(True, True, False))
           .translate((S["shaft_off"], 0, -S["below_flange"])))
    pan = pan.union(cq.Workplane("XY").box(S["ear_span"], S["W"], S["ear_t"], centered=(True, True, False))
                    .translate((S["shaft_off"], 0, 0)))
    pan = pan.union(cq.Workplane("XY").box(S["L"], S["W"], body_h_top, centered=(True, True, False))
                    .translate((S["shaft_off"], 0, S["ear_t"])))
    pan_horn = cq.Workplane("XY").circle(12.5).extrude(2.5).translate((0, 0, S["horn_face"] - 2.5))
    zo = z_yoke + zt
    tilt = (cq.Workplane("YZ").rect(S["W"], S["L"]).extrude(S["below_flange"])
            .translate((a_pos, 0, zo + S["shaft_off"])))
    tilt = tilt.union(cq.Workplane("YZ").rect(S["W"], S["ear_span"]).extrude(-S["ear_t"])
                      .translate((a_pos, 0, zo + S["shaft_off"])))
    tilt = tilt.union(cq.Workplane("YZ").rect(S["W"], S["L"]).extrude(-body_h_top)
                      .translate((a_pos - S["ear_t"], 0, zo + S["shaft_off"])))
    tilt_horn = cq.Workplane("YZ").circle(12.5).extrude(2.5).translate((x_horn, 0, zo))
    laser = (cq.Workplane("XZ").circle(LASER["d"] / 2).extrude(LASER["length"] / 2 + 4, both=True)
             .translate((0, 0, zo)))
    return dict(pan_servo=pan, pan_horn=pan_horn, tilt_servo=tilt, tilt_horn=tilt_horn, laser=laser)


def vol(a, b):
    r = a.intersect(b)
    return r.val().Volume() if r.vals() else 0.0


# ----------------------------------------------------------------------------- assembly
def build(check=True):
    OUT.mkdir(exist_ok=True)
    base = make_base()
    yoke, zt = make_yoke()
    cradle = make_cradle()
    z_yoke = S["horn_face"]                         # yoke floor sits on the pan horn face
    yoke_a = yoke.translate((0, 0, z_yoke))
    cradle_a = cradle.translate((0, 0, z_yoke + zt))

    for name, part in [("base", base), ("yoke", yoke), ("cradle", cradle)]:
        cq.exporters.export(part, str(OUT / f"{name}.stl"), tolerance=0.05, angularTolerance=0.1)
    asm = cq.Assembly()
    asm.add(base, name="base", color=cq.Color("gray"))
    asm.add(yoke_a, name="yoke", color=cq.Color("orange"))
    asm.add(cradle_a, name="cradle", color=cq.Color("steelblue"))
    d = make_dummies(z_yoke, zt)
    for k, v in d.items():
        asm.add(v, name=k, color=cq.Color("red" if k == "laser" else "black"))
    asm.export(str(OUT / "turret_assembly.step"))
    cq.exporters.export(base.union(yoke_a).union(cradle_a), str(OUT / "preview_printed.stl"), tolerance=0.1)
    cq.exporters.export(d["pan_servo"].union(d["tilt_servo"]).union(d["pan_horn"]).union(d["tilt_horn"])
                        .union(d["laser"]), str(OUT / "preview_hardware.stl"), tolerance=0.1)

    if check:
        o = (0, 0, z_yoke + zt)
        worst = 0.0
        for ang in range(-40, 41, 5):  # tilt sweep: cradle + laser + horn vs yoke and tilt servo
            mov = cradle_a.union(d["laser"]).rotate(o, (1, 0, o[2]), ang)
            worst = max(worst, vol(mov, yoke_a), vol(mov, d["tilt_servo"]))
        print(f"tilt sweep -40..40 deg: max overlap = {worst:.3f} mm^3")
        fixed = base.union(d["pan_servo"])
        turning = yoke_a.union(d["tilt_servo"]).union(cradle_a)
        worst = max(vol(fixed, turning.rotate((0, 0, 0), (0, 0, 1), a)) for a in range(-60, 61, 15))
        print(f"pan sweep -60..60 deg: max overlap with base/pan servo = {worst:.3f} mm^3")
        print(f"servo in base pocket overlap = {vol(base, d['pan_servo']):.3f} mm^3, "
              f"tilt servo in yoke = {vol(yoke_a, d['tilt_servo']):.3f} mm^3, "
              f"laser in cradle = {vol(cradle_a, d['laser']):.3f} mm^3")
    print(f"gimbal centre O = (0, 0, {z_yoke + zt:.1f}) mm above the base top plate")
    print(f"written to {OUT}")
    return base, yoke_a, cradle_a


if __name__ == "__main__":
    build()
