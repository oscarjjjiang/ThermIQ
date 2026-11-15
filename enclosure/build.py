"""
Builds the PrintBarber Air enclosure from the numbers in params.py.

Run from the project folder:
    .venv\\Scripts\\python enclosure\\build.py            (parts + checks + pictures)
    .venv\\Scripts\\python enclosure\\build.py --no-render (faster, skips pictures)

Output goes to enclosure\\out :
    stl\\*.stl      one file per printable part, already turned to its print side
    *.png           assembled, exploded and section views
    report.txt      sizes, clearances and collision checks

How the shells are made (worth knowing before you edit anything):
  1. outer  = body + sensor pod + grip + receiver block, as solid shapes
  2. cavity = the same shapes, one wall thickness smaller
  3. every rib, boss and pocket is a "prism": a flat outline in the side view,
     pushed inward from a side wall to a chosen depth. Because each prism grows
     straight up from the wall that lies on the print bed, it prints without
     supports.
  4. openings (ports, slits, screw holes) are cut last.
"""
import math
import os
import sys

import numpy as np
from manifold3d import CrossSection, FillRule, JoinType, Manifold, OpType

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import params as P  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")

# ------------------------------------------------------------------ shortcuts
wall, rib, tol = P.wall, P.rib, P.tol
L, H = P.body_len, P.body_h
HW = P.body_w / 2            # body half width (outside)
IW = HW - wall               # body half width (inside)
GW = P.grip_w / 2
GI = GW - wall
AZ = P.axis_z
BIG = 60.0                   # "far outside the shell" in Y

RAKE = math.radians(P.grip_rake)
CR, SR = math.cos(RAKE), math.sin(RAKE)
C8 = math.cos(math.radians(22.5))


# ======================================================== geometry helpers ==
def union(items):
    items = [m for m in items if m is not None]
    if not items:
        return Manifold()
    return Manifold.batch_boolean(items, OpType.Add)


def rect(a0, a1, b0, b1):
    return [(a0, b0), (a1, b0), (a1, b1), (a0, b1)]


def circle(cx, cz, r, n=40):
    return [(cx + r * math.cos(2 * math.pi * i / n),
             cz + r * math.sin(2 * math.pi * i / n)) for i in range(n)]


def outline(pts):
    """Side-view outline given as (X, Z) points."""
    return CrossSection([[(z, x) for x, z in pts]], FillRule.NonZero)


def push(cs, y0, y1):
    """Turn a side-view outline into a solid between Y = y0 and Y = y1."""
    y0, y1 = min(y0, y1), max(y0, y1)
    m = np.array([[0, 1, 0, 0], [0, 0, 1, y0], [1, 0, 0, 0]], dtype=float)
    return cs.extrude(y1 - y0).transform(m)


def prism(pts, y0, y1):
    return push(outline(pts), y0, y1)


def chamfer_prism(cs, half_w, c):
    """Outline pushed to +-half_w with a 45 degree chamfer c on every edge."""
    small = cs.offset(-c, JoinType.Miter, 4.0)
    return Manifold.batch_hull([push(small, -half_w, half_w),
                                push(cs, -(half_w - c), half_w - c)])


def box(x0, x1, y0, y1, z0, z1):
    return Manifold.cube([x1 - x0, y1 - y0, z1 - z0]).translate([x0, y0, z0])


def cyl_x(x0, x1, r, y=0.0, z=None, n=72):
    z = AZ if z is None else z
    return Manifold.cylinder(x1 - x0, r, r, n).rotate([0, 90, 0]).translate([x0, y, z])


def cyl_y(x, z, r, y0, y1, n=36):
    y0, y1 = min(y0, y1), max(y0, y1)
    return Manifold.cylinder(y1 - y0, r, r, n).rotate([-90, 0, 0]).translate([x, y0, z])


def oct_x(x0, x1, r0, r1=None):
    """Octagon (flat on top) along the barrel axis. r = centre to flat."""
    r1 = r0 if r1 is None else r1
    cs = CrossSection.circle(r0 / C8, 8).rotate(22.5)
    m = cs.extrude(x1 - x0, 0, 0.0, (r1 / r0, r1 / r0))
    return m.rotate([0, 90, 0]).translate([x0, 0, AZ])


def rounded(w, h, r):
    r = min(r, w / 2 - 0.01, h / 2 - 0.01)
    return CrossSection.square([w - 2 * r, h - 2 * r], True).offset(r, JoinType.Round, 2.0, 24)


# ---- grip frame -----------------------------------------------------------
def G(u, v):
    """Grip coordinates (u, v) -> side-view (X, Z)."""
    return (P.grip_x + u * CR + v * SR, u * SR - v * CR)


def uv(pts):
    return [G(u, v) for u, v in pts]


def uv_rect(u0, u1, v0, v1):
    return uv(rect(u0, u1, v0, v1))


def to_grip(m):
    """Place a solid built in local grip axes (x = u, y = Y, z = -v)."""
    return m.rotate([0, -P.grip_rake, 0]).translate([P.grip_x, 0, 0])


# ======================================================= derived dimensions ==
# barrel and shroud
bare_r = P.barrel_od / 2 + P.air_gap          # plastic stays outside this
shroud_r = bare_r + P.shroud_wall             # shroud outside, centre to flat
shroud_front = -(P.barrel_protrude - P.nozzle_protrude)
rim_r = P.led_od / 2 + tol + rib              # bezel around the LED ring
rim_len = P.led_back_t + P.led_t + tol + 1.8   # room for back ring + LED ring
clamp_x0 = (P.barrel_len - P.barrel_protrude) - P.clamp_len   # clamp starts here
clamp_x1 = clamp_x0 + P.clamp_len + P.ceramic_paper_t + P.clamp_shoulder
clamp_r = P.clamp_af / 2

# infrared sensor: sits above the LED bezel and looks down at the target spot
ir_r = rim_r + 2.0 + rib + P.ir_window_d / 2
IR_W = (0.0, AZ + ir_r)                        # window centre on the front face
ir_dist = P.barrel_protrude + P.ir_target_ahead
IR_ANGLE = math.atan2(ir_r, ir_dist)
ia = (math.cos(IR_ANGLE), math.sin(IR_ANGLE))  # sensor axis, pointing rearward
inn = (-math.sin(IR_ANGLE), math.cos(IR_ANGLE))


def ir_pt(t, k):
    """Point t mm back along the sensor axis and k mm above it."""
    return (IR_W[0] + t * ia[0] + k * inn[0], IR_W[1] + t * ia[1] + k * inn[1])


ir_hb = P.ir_board_h / 2 + tol                 # half height of the board pocket
ir_hw = P.ir_board_w / 2 + tol
ir_t0 = 2.8                                    # sensor face sits this far behind the window
ir_t_board = ir_t0 + P.ir_can_len              # board face, along the axis

# fuse bay, duct and fan
bay_x0 = clamp_x1 + 0.3
bay_x1 = bay_x0 + P.fuse_bay_len
bay_r = P.fuse_bay_bore / 2
bay_or = bay_r + rib
fan_x0, fan_x1 = P.fan_x, P.fan_x + P.fan_size
fan_z0 = wall + 1.0
fan_z1 = fan_z0 + P.fan_size
fan_hw = P.fan_t / 2
out_z0 = fan_z0 + P.fan_outlet_offset
out_z1 = out_z0 + P.fan_outlet_len
out_hw = P.fan_outlet_w / 2
flange_hw = out_hw + 3.0
flange_z1 = out_z1 + 3.0
relay_z = AZ + bay_or                          # relay sits on the fuse bay

# grip
pico_so = GI - P.pico_usb_height               # standoff that centres the USB
pico_u1 = (P.grip_d - wall) - P.pico_usb_overhang
pico_u0 = pico_u1 - P.pico[0]
pico_v0, pico_v1 = P.pico_v, P.pico_v + P.pico[1]
usb_v = pico_v0 + P.pico[1] / 2
heel_in = P.grip_len - wall
pd_v1 = heel_in
pd_v0 = pd_v1 - P.pd[0]
buck_u0, buck_v0 = P.buck_uv
buck_u1, buck_v1 = buck_u0 + P.buck[1], buck_v0 + P.buck[0]
buck_y0 = -GI + 1.5


# ---- ToF distance sensors ---------------------------------------------------
def along(origin, angle_deg):
    """Placer for a sensor whose chip face sits at origin (X, Z) and looks forward,
    tilted angle_deg downward (negative = upward). In the sensor's own axes,
    local z points backward along its view axis and local x points down."""
    return lambda m: m.rotate([0, 90 - angle_deg, 0]).translate([origin[0], 0, origin[1]])


def along_ir(m):
    return along(IR_W, math.degrees(IR_ANGLE))(m)


TOF_HALF = math.radians(P.tof_fov / 2 + P.tof_fov_margin)
tb_long, tb_short, tb_pcb = P.tof_board
TOF = {"A": ((P.tof_recess, P.tof_a_z), P.tof_a_angle),
       "B": ((P.tof_recess, P.tof_b_z), -P.tof_b_angle)}


def tof_pockets(name):
    """Cut-outs for one VL53L0X. The pins run along the board's top edge."""
    origin, ang = TOF[name]
    place = along(origin, ang)
    bx, by = tb_short / 2 + tol, tb_long / 2 + tol
    cx = -P.tof_chip_off                       # board centre is above the chip
    zf = P.tof_chip_h                          # PCB front face
    zb = zf + tb_pcb + 0.3                     # PCB back face (with tolerance)
    h = P.tof_recess + 6.0
    window = Manifold.cylinder(h, 3.2 + h * math.tan(TOF_HALF + math.radians(2)), 3.2, 48) \
        .translate([0, 0, 0.3 - h])            # cone a little wider than the view
    parts = Manifold.cube([2 * bx - 2.4, 2 * by - 2.4, zf + 0.4], True) \
        .translate([cx, 0, (zf - 0.4) / 2])    # chip and small parts, 1.2 mm ledges
    slot = Manifold.cube([2 * bx, 2 * by, zb - zf], True).translate([cx, 0, (zf + zb) / 2])
    back = Manifold.cube([2 * bx - 2.4, 2 * by - 2.4, 3.0], True) \
        .translate([cx, 0, zb + 1.5 - 0.01])   # solder joints; 1.2 mm lips hold the PCB
    hx = cx - tb_short / 2 + 1.3               # pin row
    plugs = Manifold.cube([4.4, 18.0, P.tof_header_depth], True) \
        .translate([hx, 0, zb + P.tof_header_depth / 2 - 0.01])
    return {"window": place(window), "slot": place(slot),
            "pockets": place(union([parts, slot, back, plugs])), "place": place,
            "cx": cx, "zb": zb, "hx": hx}


def tof_cone(name, length=160.0):
    """The sensor's view, for the clearance check (starts at the chip face)."""
    origin, ang = TOF[name]
    r1 = 1.5 + length * math.tan(TOF_HALF)
    return along(origin, ang)(Manifold.cylinder(length, r1, 1.5, 64).translate([0, 0, -length]))


TA, TB = tof_pockets("A"), tof_pockets("B")


def xz_points(m):
    """Vertices of a solid as side-view points in CrossSection order (Z, X)."""
    v = np.asarray(m.to_mesh().vert_properties)[:, :3]
    return [(float(z), float(x)) for x, z in v[:, [0, 2]]]


# ================================================================== shells ==
addL, addR, addB = [], [], []      # ribs and bosses: left, right, both
cuts = []                          # openings, cut from both shells
late_add, late_cut = [], []        # things that live inside a cut-out


def wp(side, pts, y_top):
    """Prism growing from the side wall (side = -1 left, +1 right) to y_top."""
    m = prism(pts, y_top, side * BIG)
    (addL if side < 0 else addR).append(m)
    return m


def both(pts, y_top=0.0):
    for s in (-1, 1):
        wp(s, pts, s * abs(y_top))


# ---- outer shape and cavity -----------------------------------------------
body_cs = outline(rect(0, L, 0, H))
body_in_cs = outline(rect(wall, L - wall, wall, H - wall))
body_out = chamfer_prism(body_cs, HW, P.body_chamfer)
body_cav = chamfer_prism(body_in_cs, IW, P.body_chamfer - 1.0)

# sensor block on top of the front of the body: infrared sensor + ToF A.
# Its outline is the hull of everything it holds, plus one wall thickness,
# with a 45 degree ramp down to the roof at the back.
ir_can_cut = along_ir(Manifold.cylinder(P.ir_can_len + 0.1, P.ir_can_d / 2 + 0.2,
                                        P.ir_can_d / 2 + 0.2, 48).translate([0, 0, ir_t0 - 0.1]))
ir_slot_cut = along_ir(Manifold.cube([2 * ir_hb, 2 * ir_hw, 2.2], True)
                       .translate([0, 0, ir_t_board + 1.0]))
held = xz_points(ir_can_cut + ir_slot_cut + TA["pockets"])
z_hi = max(z for z, x in held)
x_ramp = max(x for z, x in held) + z_hi - (H - 2.0)
held += [(H - 6.0, 0.0), (H - 2.0 - wall, x_ramp), (H - 6.0, x_ramp)]
pod_cs = CrossSection.hull_points(held).offset(wall, JoinType.Miter, 4.0) \
    ^ outline(rect(0.0, 300.0, H - 6.0, 300.0))
hood_hw = max(ir_hw, tb_long / 2 + tol) + wall
hood_out = chamfer_prism(pod_cs, hood_hw, 3.0)
HOOD_TOP = hood_out.bounding_box()[5]
POD_END = hood_out.bounding_box()[3]

# low spine along the top (stiffens the roof, gives the blaster line)
spine = chamfer_prism(outline(rect(POD_END - 8, 150, H - 3.0, H + 2.5)), 6.0, 1.5)

# grip: octagonal bar in its own tilted frame
cf, cr_ = P.grip_chamfer + 1.0, P.grip_chamfer - 2.5
d = P.grip_d
grip_sec = CrossSection([[(0, -(GW - cf)), (cf, -GW), (d - cr_, -GW), (d, -(GW - cr_)),
                          (d, GW - cr_), (d - cr_, GW), (cf, GW), (0, GW - cf)]],
                        FillRule.NonZero)
grip_sec_in = grip_sec.offset(-wall, JoinType.Miter, 4.0)
GTOP = 22.0   # the grip runs up into the body so the two always overlap


def grip_bar(sec, v_end, end_c):
    main = sec.extrude(v_end - end_c + GTOP).translate([0, 0, -(v_end - end_c)])
    tip = sec.offset(-end_c, JoinType.Miter, 4.0).extrude(0.01).translate([0, 0, -v_end])
    return to_grip(Manifold.batch_hull([main, tip]))


grip_out = grip_bar(grip_sec, P.grip_len, 3.0)
grip_cav = grip_bar(grip_sec_in, heel_in, 2.0)

# receiver block: the deeper part under the body that holds the Pico
bf, bb = P.block_front, P.block_bottom
block_cs = outline(uv([(bf, -GTOP), (20, -GTOP), (20, bb), (bf + 6, bb), (bf, bb - 6)]))
block_in_cs = block_cs.offset(-wall, JoinType.Miter, 4.0)
block_out = chamfer_prism(block_cs, GW, 3.0)
block_cav = chamfer_prism(block_in_cs, GI, 2.0)

# right side of the receiver block and upper grip, widened flush with the body.
# The Wago rack sits against this wall, leaving the space above the Pico
# breakout free for upright Dupont plugs.
RW, RWI = P.grip_top_right, P.grip_top_right - wall
v_slope = P.wide_v + (RW - GW)                     # 45 degree slope back to the grip width


def grip_box(u0, u1, y0, y1, v0, v1):
    """Box in grip axes: u0..u1 front-to-back, y0..y1 across, v0..v1 down the grip."""
    return to_grip(Manifold.cube([u1 - u0, y1 - y0, v1 - v0]).translate([u0, y0, -v1]))


def right_swell(u0, u1, yo, v_end, v_low, c, grip_size):
    """Widened right half: full width down to v_end, then a 45 degree slope that
    ends at v_low on the grip's own cross-section (grip_size: list of (u0, u1, y))."""
    parts = [grip_box(u0 + c, u1 - c, 0, yo, -GTOP, v_end),       # widened part
             grip_box(u0, u1, 0, yo - c, -GTOP, v_end)]           # with chamfered edges
    parts += [grip_box(a, b, 0, y, v_low, v_low + 0.01) for a, b, y in grip_size]
    return Manifold.batch_hull(parts)


in_body_ok = box(-50, 300, 0, BIG, -300, P.body_chamfer)   # fills the body's lower chamfer too
swell_out = right_swell(bf, d, RW, P.wide_v, v_slope, 3.0,
                        [(cf, d - cr_, GW), (0, d, GW - cf)]) ^ in_body_ok
swell_cav = right_swell(bf + wall, d - wall, RWI, P.wide_v - 1.0, v_slope - 1.0, 2.0,
                        [(cf + 1.0, d - cr_ - 1.0, GI), (wall, d - wall, GI - cf)]) \
    ^ push(block_in_cs + outline(uv_rect(wall, d - wall, -GTOP, heel_in)), -1, BIG)

# the grip is only open to the body through one opening (wires, Pico corner)
JUNC = (134.0, G(d - wall, 0)[0] + (d - wall) * SR * SR / CR + 0.8)
below = box(-50, 300, -BIG, BIG, -300, 0)
junction = box(JUNC[0], JUNC[1], -GI, GI, -1, wall + 0.5)
grip_space = (grip_cav + block_cav + swell_cav) ^ (below + junction)

# ---- lower frame: chin pod (holds ToF B), keel and the hand loop ------------
# Everything here is hollow. The hollow is also the wire channel for ToF B:
# chin -> keel -> down the loop -> into the front of the grip.
chin_hw = tb_long / 2 + tol + wall
FW, FR = P.frame_w / 2, P.frame_t / 2
held_b = xz_points(TB["pockets"])
z_lo = min(z for z, x in held_b) - wall
ramp_x = P.chin_len + (P.keel_z - z_lo)            # where the 45 degree ramp meets the keel
chin_cs = CrossSection.hull_points(
    [(1.0, 0.0), (z_lo + 3.0, 0.0), (z_lo, 3.0), (z_lo, P.chin_len), (P.keel_z, ramp_x), (1.0, ramp_x)]
    + held_b)
chin_cs = chin_cs ^ outline(rect(0.0, 300.0, -300.0, 1.0))
chin_cav0 = TB["slot"].bounding_box()[3] + 1.2       # chin is solid in front of this
chin_cav_cs = chin_cs.offset(-wall, JoinType.Miter, 4.0) ^ outline(rect(chin_cav0, 300, -300, 300))


def octa(x, z, r):
    """Octagon in the side view, centred on (X, Z), r = centre to flat."""
    return CrossSection.circle(r / C8, 8).rotate(22.5).translate([z, x])


cz_ = P.loop_pts[-1][1]
loop_end = (G(0.0, -cz_ / CR)[0] + 4.0, cz_)          # bar runs 4 mm into the grip front
LOOP = list(P.loop_pts) + [loop_end]
seg_out, seg_in = [], []
for (xa, za), (xb, zb_) in zip(LOOP, LOOP[1:]):
    seg_out.append(chamfer_prism(CrossSection.batch_hull([octa(xa, za, FR), octa(xb, zb_, FR)]),
                                 FW, P.frame_chamfer))
    seg_in.append(chamfer_prism(CrossSection.batch_hull([octa(xa, za, FR - wall), octa(xb, zb_, FR - wall)]),
                                FW - wall, P.frame_chamfer - 1.0))
keel_x1 = LOOP[0][0]
keel_out = chamfer_prism(outline(rect(P.chin_len, keel_x1, P.keel_z, 1.0)), FW, P.frame_chamfer)
keel_in = chamfer_prism(outline(rect(P.chin_len - 4.0, keel_x1, P.keel_z + wall, 1.0 - wall)),
                        FW - wall, P.frame_chamfer - 1.0)

# gusset in the inner corner of the loop, with a seam screw in it
(bx_, bz_), (cx_, cz2), (dx_, dz_) = LOOP[-3], LOOP[-2], LOOP[-1]
n1 = np.array([bz_ - cz2, cx_ - bx_]) / math.hypot(cx_ - bx_, bz_ - cz2)   # inward normal of the leg
n1 = n1 if n1[0] > 0 else -n1
n2 = np.array([0.0, 1.0])                                                   # inward normal of the bar
bis = (n1 + n2) / np.linalg.norm(n1 + n2)
LOOP_SCREW = (cx_ + 11.0 * bis[0], cz2 + 11.0 * bis[1])
u_leg = np.array([bx_ - cx_, bz_ - cz2]) / math.hypot(bx_ - cx_, bz_ - cz2)
gusset_cs = CrossSection.batch_hull([octa(*LOOP_SCREW, 5.6), octa(cx_, cz2, FR),
                                     octa(cx_ + 16 * u_leg[0], cz2 + 16 * u_leg[1], FR),
                                     octa(cx_ + 18.0, cz2, FR)])
gusset = chamfer_prism(gusset_cs, FW, P.frame_chamfer)

chin_out = chamfer_prism(chin_cs, chin_hw, 3.0)
chin_cav = chamfer_prism(chin_cav_cs, chin_hw - wall, 2.0)
frame_out = union([chin_out, keel_out, gusset] + seg_out)
frame_cav = union([chin_cav, keel_in] + seg_in)
CHIN_SCREW = (ramp_x - 6.0, P.keel_z - 5.0)

outer = union([body_out, hood_out, spine, grip_out, block_out, frame_out, swell_out])
cavity = body_cav + grip_space + frame_cav
shell = outer - cavity

# seam outline of the cavity, used for the alignment lip
grip_in_cs = outline(uv_rect(wall, d - wall, -GTOP, heel_in))
allowed_cs = outline(rect(-50, 300, -300, 0)) + outline(rect(JUNC[0], JUNC[1], -1, wall + 0.5))
cav_cs = body_in_cs + ((grip_in_cs + block_in_cs) ^ allowed_cs)
lip_L = push(cav_cs - cav_cs.offset(-P.lip_t, JoinType.Miter, 4.0), -2.0, P.lip_h) ^ cavity
lip_relief = push(cav_cs - cav_cs.offset(-(P.lip_t + 0.25), JoinType.Miter, 4.0),
                  -0.01, P.lip_h + 0.3)


# ---- M3 screws joining the shells ------------------------------------------
SCREWS = []


def seam_screw(x, z, gap=0.0, seat=None):
    """Insert boss on the left, clearance hole and head pocket on the right."""
    seat = P.m3_head_seat if seat is None else seat
    addL.append(prism(circle(x, z, P.boss_r_insert), -BIG, -gap))
    addR.append(prism(circle(x, z, P.boss_r_screw), gap, BIG))
    cuts.append(cyl_y(x, z, P.insert_d / 2, -(gap + P.insert_depth), -gap + 0.01))
    cuts.append(cyl_y(x, z, P.m3_clear / 2, gap - 0.01, BIG))
    cuts.append(cyl_y(x, z, P.m3_head_d / 2, seat, BIG))
    SCREWS.append((x, z))


for x, z in P.body_screws:
    seam_screw(x, z)
for u, v in P.grip_screws:
    seam_screw(*G(u, v))
seam_screw(*LOOP_SCREW)                                    # loop corner
seam_screw(*CHIN_SCREW)                                    # chin pod
both(rect(184.5, L - wall + 0.1, wall - 0.1, 6.0))         # fills the corner behind the rear screw


# ---- board pockets ----------------------------------------------------------
def cradle(side, frame, a0, a1, b0, b1, wall_y, standoff, post_h, holes=None, extra=0.0):
    """Four corner posts that locate a board lying parallel to a side wall.

    The board rests on a ledge 'standoff' above the wall and drops in from the
    open side. holes = inset of screw holes from each corner (or None).
    """
    y_ledge = side * (wall_y - standoff)
    y_post = side * (wall_y - standoff - post_h)
    o1, o0, inn_ = tol + rib + extra / 2, tol + extra / 2, 4.5
    for ca, sa in ((a0, 1), (a1, -1)):
        for cb, sb in ((b0, 1), (b1, -1)):
            arm_a = rect(ca - sa * o1, ca - sa * o0, cb - sb * o1, cb + sb * inn_)
            arm_b = rect(ca - sa * o1, ca + sa * inn_, cb - sb * o1, cb - sb * o0)
            wp(side, frame(arm_a), y_post)
            wp(side, frame(arm_b), y_post)
            if standoff > 0:
                wp(side, frame(rect(ca, ca + sa * inn_, cb, cb + sb * inn_)), y_ledge)
                if holes:
                    hx, hz = frame([(ca + sa * holes, cb + sb * holes)])[0]
                    depth = standoff + wall - 0.8
                    cuts.append(cyl_y(hx, hz, P.pilot_m25 / 2,
                                      y_ledge + side * depth, y_ledge - side * 0.1))


def xz(pts):
    return pts


# ---- front: shroud seat, barrel clamp pocket --------------------------------
spig_r0, spig_r1 = shroud_r, shroud_r + 1.7
cuts.append(oct_x(-0.01, wall + 0.01, spig_r0 + tol, spig_r1 + tol))      # cone seat
cuts.append(cyl_x(wall, wall + 2.6, P.flange_r + 0.5))                    # flange room
cuts.append(box(-0.1, wall + 2.6, -3.5, 3.5, AZ + 14, AZ + 22.5))         # LED wires

both(rect(clamp_x0 - 1.9, clamp_x0 - 0.3, wall, AZ + 17))                  # front stop
cuts.append(cyl_x(clamp_x0 - 2.1, clamp_x0 - 0.1, bare_r))
both(rect(clamp_x0 + 1.5, clamp_x0 + 3.1, wall, AZ + 9))                   # saddles
both(rect(clamp_x1 - 3.1, clamp_x1 - 1.5, wall, AZ + 9))
cuts.append(oct_x(clamp_x0 - 0.15, clamp_x1 + 0.15, clamp_r + 0.15))

# ---- sensor block pockets: infrared sensor and ToF A --------------------------
cuts.append(along_ir(Manifold.cylinder(ir_t0 + 4.0, P.ir_window_d / 2, P.ir_window_d / 2, 48)
                     .translate([0, 0, -4.0])))                            # window
cuts += [ir_can_cut, ir_slot_cut]
# wire room: everything inside the block that lies behind the infrared board,
# open down into the body. ToF A's plug pocket runs back into it.
t_ch = ir_t_board + 2.1
behind = outline([ir_pt(t_ch, -200), ir_pt(t_ch, 200), ir_pt(t_ch + 300, 200), ir_pt(t_ch + 300, -200)])
chamber_cs = (pod_cs.offset(-wall, JoinType.Miter, 4.0) ^ behind) \
    + outline(rect(14.0, POD_END - 10.0, H - wall - 2.0, H + 0.5))   # opening down into the body
cuts.append(push(chamber_cs, -(ir_hw - 1.3), ir_hw - 1.3))
cuts += [TA["window"], TA["pockets"]]

# ---- chin pockets: ToF B --------------------------------------------------------
cuts += [TB["window"], TB["pockets"]]

# ---- fuse bay ---------------------------------------------------------------
addB.append(prism(rect(bay_x0, bay_x1, AZ - bay_or, AZ + bay_or), -BIG, BIG))
cuts.append(cyl_x(bay_x0 - 0.1, bay_x1 + 0.1, bay_r))
fuse_x0 = (bay_x0 + bay_x1) / 2 - P.fuse_len / 2
for fx in (fuse_x0 + 1.5, fuse_x0 + P.fuse_len - 2.7):                     # fuse clip
    late_add.append(box(fx, fx + 1.2, -bay_r - 0.2, bay_r + 0.2, AZ - 1.0, AZ + 1.0))
late_cut.append(cyl_x(fuse_x0, fuse_x0 + P.fuse_len, P.fuse_d / 2 + 0.05, n=24))
cuts.append(box(fuse_x0 - 3.5, fuse_x0 - 1.0,
                -1.2, 1.2, AZ - bay_or - 0.1, AZ))                         # lead exit

# ---- relay: lies flat on the fuse bay, edges held in grooves ----------------
rx0, rx1 = P.relay_x, P.relay_x + P.relay[0]
rhw = P.relay[1] / 2
both(rect(bay_x0, bay_x0 + 1.4, relay_z, relay_z + 4.0))                   # front stop
for s in (-1, 1):
    for xa in (rx0 + 2, rx0 + 20):
        wp(s, rect(xa, xa + 8, relay_z, relay_z + 3.4), s * (rhw + tol))   # side stop
        wp(s, rect(xa + 1, xa + 7, relay_z + 1.9, relay_z + 3.4), s * (rhw - 1.5))
wp(1, rect(rx1 + tol, rx1 + tol + rib, relay_z - 0.4, relay_z + 4.0), rhw - 2.0)

# ---- MPU6050: flat on the left wall, screwed --------------------------------
mx, mz = P.mpu_pos
cradle(-1, xz, mx, mx + P.mpu[0], mz, mz + P.mpu[1], IW, P.board_standoff, 3.1, holes=2.5)

# ---- fan pocket and duct guides ---------------------------------------------
for s in (-1, 1):
    for ca, sa in ((fan_x0, 1), (fan_x1, -1)):
        for cb, sb in ((fan_z0, 1), (fan_z1, -1)):
            wp(s, rect(ca, ca + sa * 7, cb, cb + sb * 7), s * (fan_hw + 0.15))
    wp(s, rect(fan_x1 + 0.2, fan_x1 + 1.8, fan_z0 + 3, fan_z0 + 11), 0)   # rear stops
    wp(s, rect(fan_x1 + 0.2, fan_x1 + 1.8, fan_z1 - 11, fan_z1 - 3), 0)
    wp(s, rect(fan_x0 + 8, fan_x1 - 8, fan_z1 + 0.2, fan_z1 + 1.8), 0)    # top stop
    wp(s, rect(fan_x0 + 4, fan_x0 + 12, wall - 0.1, fan_z0), 0)           # floor pads
    wp(s, rect(fan_x1 - 12, fan_x1 - 4, wall - 0.1, fan_z0), 0)
    wp(s, rect(fan_x0 - 1.75, fan_x0 - 0.15, flange_z1 + 1.5, fan_z1 - 2), 0)   # front
    wp(s, rect(fan_x0 - 6, fan_x0 - 1.9, out_z0 + 2, out_z1 - 2), s * (flange_hw + 0.15))
    wp(s, rect(fan_x0 - 6, fan_x0 - 1.9, flange_z1 + 0.3, flange_z1 + 1.9), 0)

# ---- wire lane past the fan, along the left wall ----------------------------
lx0, lx1, ly, lz0, lz1 = P.wire_lane
WIRE_LANE = box(lx0, lx1, -IW + 0.01, ly, lz0, lz1)
cuts.append(WIRE_LANE)
# the thermal fuse's leads come out under the fuse bay; open that pocket up into the lane
cuts.append(box(fuse_x0 - 4.0, 58.0, -IW + 0.01, ly, 8.0, lz0 + 1.0))

# ---- fan inlet: round hole in the side wall, lined up with the fan's inlet --
FAN_IN = ((fan_x0 + fan_x1) / 2 + P.fan_intake_off[0], (fan_z0 + fan_z1) / 2 + P.fan_intake_off[1])
fan_ri = P.fan_intake_d / 2
INTAKE_SIDES = {"left": (-1,), "right": (1,), "both": (-1, 1)}[P.fan_intake_side]
FAN_RING = (fan_ri + 3.0, fan_ri + 4.2)            # decorative groove around the hole
for s in INTAKE_SIDES:
    wp(s, circle(*FAN_IN, fan_ri + rib, 72), s * (fan_hw + 0.3))     # collar out to the fan
    cuts.append(prism(circle(*FAN_IN, fan_ri, 72), s * (fan_hw + 0.2), s * BIG))
    lip = Manifold.cylinder(0.81, fan_ri, fan_ri + 0.8, 72).rotate([-90, 0, 0]) \
        .translate([FAN_IN[0], HW - 0.8, FAN_IN[1]])
    cuts.append(lip if s > 0 else lip.mirror([0, 1, 0]))              # 45 degree edge
    cuts.append(prism(circle(*FAN_IN, FAN_RING[1], 72), s * (HW - 0.6), s * BIG)
                - prism(circle(*FAN_IN, FAN_RING[0], 72), -BIG, BIG))
    # finger guard: slanted bars like the rear slits, in the outer half of the wall
    bars = []
    slope = math.tan(math.radians(P.intake_angle))
    n = P.fan_grille_bars
    for k in range(n):
        off = (k - (n - 1) / 2) * (2 * fan_ri / (n + 1))
        z0, z1 = FAN_IN[1] - fan_ri - 1, FAN_IN[1] + fan_ri + 1
        xa, xb = FAN_IN[0] + off + (z0 - FAN_IN[1]) * slope, FAN_IN[0] + off + (z1 - FAN_IN[1]) * slope
        w = P.fan_grille_w / 2 / math.cos(math.radians(P.intake_angle))
        bars.append(prism([(xa - w, z0), (xa + w, z0), (xb + w, z1), (xb - w, z1)],
                          s * (HW - 1.6), s * (HW - 0.01)))
    if bars:
        late_add.append(union(bars) ^ prism(circle(*FAN_IN, fan_ri + 0.5, 72), -BIG, BIG))
INLET_AREA = math.pi * fan_ri ** 2 - P.fan_grille_bars * P.fan_grille_w * 2 * fan_ri * 0.85

# ---- rear bay: vibration motor (right), switch, intake ----------------------
vx, vz = P.vib_pos
cradle(1, xz, vx, vx + P.vib[0], vz, vz + P.vib[1], IW, 0.0, 5.0, extra=P.vib_extra)
wp(-1, rect(vx + 2, vx + 12, vz + 17, vz + 19.4), IW - P.vib[2] - tol - P.vib_extra)   # press fin

sw0, sw1 = P.switch_z - P.switch_h / 2, P.switch_z + P.switch_h / 2
if P.switch_kind == "toggle":       # round bushing hole, nut on the outside
    cuts.append(Manifold.cylinder(wall + 2.0, P.toggle_hole_d / 2, P.toggle_hole_d / 2, 40)
                .rotate([0, 90, 0]).translate([L - wall - 1.2, 0, P.switch_z]))
else:                               # KCD1 snap-in rocker
    cuts.append(box(L - wall - 1.2, L + 0.1, -P.switch_w / 2, P.switch_w / 2, sw0, sw1))
    cuts.append(box(L - (wall - P.switch_panel_t), L + 0.1,
                    -P.switch_w / 2 - 2, P.switch_w / 2 + 2, sw0 - 2, sw1 + 2))

slant = (P.intake_z1 - P.intake_z0) * math.tan(math.radians(P.intake_angle))
for i in range(P.intake_n):
    x = P.intake_x0 + i * P.intake_pitch
    slit = [(x, P.intake_z0), (x + P.intake_w, P.intake_z0),
            (x + P.intake_w + slant, P.intake_z1), (x + slant, P.intake_z1)]
    for s in (-1, 1):
        cuts.append(prism(slit, s * (IW - 0.5), s * BIG))
INTAKE_AREA = 2 * P.intake_n * P.intake_w * (P.intake_z1 - P.intake_z0)

# ---- recessed panel lines (decoration, 0.6 deep) ----------------------------
panel = [rect(30, 31.2, 6, 46), rect(12, 13.2, 9, 43), rect(31.2, 118, 9.5, 10.7),
         [(118, 9.5), (119.4, 9.5), (140.0, 46.5), (138.6, 46.5)]]
for s in (-1, 1):
    for pl in panel:
        groove = prism(pl, s * (HW - 0.6), s * BIG)
        if s in INTAKE_SIDES:     # panel lines stop at the ring around the fan inlet
            groove = groove - prism(circle(*FAN_IN, FAN_RING[0], 72), -BIG, BIG)
        cuts.append(groove)
    for k in range(4):
        v = 64 + 9 * k
        cuts.append(prism(uv([(9, v + 6), (38, v), (38, v + 1.4), (9, v + 7.4)]),
                          s * (GW - 0.6), s * BIG))

# ---- receiver block: Pico (left) and Wago connectors ---------------------------
hi = P.pico_hole_inset
for pu in (pico_u0 + hi, pico_u1 - hi):
    for pv in (pico_v0 + hi, pico_v1 - hi):
        cx, cz = G(pu, pv)
        wp(-1, circle(cx, cz, 3.2), -(GI - pico_so))
        cuts.append(cyl_y(cx, cz, P.pilot_m25 / 2, -(GI - pico_so) - (pico_so + wall - 0.8),
                          -(GI - pico_so) + 0.1))

# Wago pockets. Each pocket: a stop behind the connector's back face, side
# walls, and two small tabs at the open (wire) end so it cannot slide out.
WL = P.wago_len + tol
wago_y = RWI - P.wago_h - 0.15                # flat ones: face toward the seam
stand_y0 = -GI + 0.3                          # standing ones: left end
WAGO_SLOTS = []
wr = P.wago_rib
for ways, how, wu, wv in P.wagos:
    W = P.wago_w[ways] + tol
    if how == "flat":
        u0, u1, v0, v1 = wu, wu + W, wv, wv + WL
        reach = wago_y + 3.0                  # ribs cover the outer part of the connector
        wp(1, uv_rect(u0, u1, v0 - wr, v0), reach)                        # back stop
        wp(1, uv_rect(u0 - wr, u0, v0 - wr, v1), reach)                   # sides
        wp(1, uv_rect(u1, u1 + wr, v0 - wr, v1), reach)
        wp(1, uv_rect(u0, u0 + 1.2, v1, v1 + wr), wago_y + 1.5)           # wire-end tabs
        wp(1, uv_rect(u1 - 1.2, u1, v1, v1 + wr), wago_y + 1.5)
        y0, y1 = wago_y, wago_y + P.wago_h
        u_len = W
    else:
        T = P.wago_h + tol
        u0, u1, v0, v1 = wu, wu + T, wv, wv + WL
        dn = how == "stand_dn"
        back = (v0 - wr, v0) if dn else (v1, v1 + wr)
        wire = (v1, v1 + wr) if dn else (v0 - wr, v0)
        sides = (v0 - wr, v1) if dn else (v0, v1 + wr)
        both(uv_rect(u0, u1, *back))                                      # back stop
        both(uv_rect(u0 - wr, u0, *sides))                                # sides
        both(uv_rect(u1, u1 + wr, *sides))
        wp(-1, uv_rect(u0, u1, *wire), stand_y0 + 1.5)                    # wire-end tabs
        wp(1, uv_rect(u0, u1, *wire), stand_y0 + W - 1.5)
        y0, y1 = stand_y0, stand_y0 + W - tol
        u_len = T
    WAGO_SLOTS.append((ways, how, u0 + tol / 2, u0 + u_len - tol / 2, v0 + tol / 2, v1 - tol / 2, y0, y1))

# data port: Pico micro-USB out of the back of the grip
mw, mh = P.musb_slot
cw, ch, cdp = P.musb_cbore
port = rounded(mw, mh, 0.5).extrude(4.0).rotate([0, 90, 0]).translate([d - wall - 1.0, 0, -usb_v])
cbore = rounded(cw, ch, 1.5).extrude(cdp + 0.2).rotate([0, 90, 0]).translate([d - cdp, 0, -usb_v])
lipc = rounded(cw, ch, 1.5).extrude(0.8, 0, 0.0, ((cw + 1.6) / cw, (ch + 1.6) / ch)) \
    .rotate([0, 90, 0]).translate([d - 0.79, 0, -usb_v])
notch = Manifold.cube([2.2, 4.0, 4.6]).translate([d - 2.0, -2.0, -usb_v - cw / 2 - 4.4])
cuts += [to_grip(port), to_grip(cbore), to_grip(lipc), to_grip(notch)]      # notch = finger room under the tab

# ---- lower grip: buck (left), PD board (right, heel) -------------------------
cradle(-1, uv, buck_u0, buck_u1, buck_v0, buck_v1, GI, 1.5, 3.1)
wp(1, uv_rect(10.5, 12.9, 66, 74), buck_y0 + P.buck[2] + tol)            # buck hold-down

# MOSFET module: right wall of the lower grip, long side down the grip. The
# buck converter right beside it stops it from falling out of its posts.
mu0, mv0 = P.mosfet_uv
mu1, mv1 = mu0 + P.mosfet[1], mv0 + P.mosfet[0]
cradle(1, uv, mu0, mu1, mv0, mv1, GI, P.board_standoff, 3.1)

pdu0, pdu1 = P.pd_u - P.pd[1] / 2, P.pd_u + P.pd[1] / 2
pd_sock = P.pd_y - P.pd_socket_h / 2          # socket face toward the seam
pd_pcb = P.pd_y + P.pd_socket_h / 2           # PCB face under the socket
pd_seat = pd_pcb + 1.6                        # where the board rests
wp(1, uv_rect(pdu0, pdu0 + 1.5, pd_v0, pd_v1), pd_seat)                   # rails
wp(1, uv_rect(pdu1 - 1.5, pdu1, pd_v0, pd_v1), pd_seat)
wp(1, uv_rect(pdu0 - tol - rib, pdu0 - tol, pd_v0 + 1.5, pd_v0 + 15), pd_pcb - 0.8)
wp(1, uv_rect(pdu1 + tol, pdu1 + tol + rib, pd_v0 + 1.5, pd_v0 + 15), pd_pcb - 0.8)
wp(1, uv_rect(pdu0, pdu1, pd_v0 - tol - rib, pd_v0 - tol), pd_sock + 1.0)  # end stop
PD_BAR_V = (pd_v1 - 9.0, pd_v1 - 3.0)
pd_boss = [(P.pd_u - 9.35, sum(PD_BAR_V) / 2), (P.pd_u + 9.35, sum(PD_BAR_V) / 2)]
for bu, bv in pd_boss:
    cx, cz = G(bu, bv)
    wp(1, circle(cx, cz, 2.75), pd_sock)
    cuts.append(cyl_y(cx, cz, P.pilot_m25 / 2, pd_sock - 0.1, pd_sock + 7.0))

sw_, sh_, sr_ = P.usbc_slot
uw, uh, ud = P.usbc_cbore
zb = -(P.grip_len + 0.2)
cuts.append(to_grip(rounded(sw_, sh_, sr_).extrude(wall + 0.6).translate([P.pd_u, P.pd_y, zb])))
cuts.append(to_grip(rounded(uw, uh, 1.5).extrude(ud + 0.2).translate([P.pd_u, P.pd_y, zb])))
cuts.append(to_grip(rounded(uw + 1.6, uh + 1.6, 2.0)
                    .extrude(0.8, 0, 0.0, (uw / (uw + 1.6), uh / (uh + 1.6)))
                    .translate([P.pd_u, P.pd_y, -P.grip_len - 0.01])))

# ---- put the two shells together -------------------------------------------
half_L = box(-100, 320, -BIG, 0, -300, 150)
half_R = box(-100, 320, 0, BIG, -300, 150)
all_cuts = union(cuts)
late_a, late_c = union(late_add), union(late_cut)


def finish(shell_half, adds, half, lip=None, relief=None):
    inner = union(adds + addB) ^ outer
    if relief is not None:
        inner = inner - relief
    m = (shell + inner) ^ half
    if lip is not None:
        m = m + (lip ^ outer)
    m = m - all_cuts
    m = m + (late_a ^ half)
    return m - late_c


left_shell = finish(shell, addL, half_L, lip=lip_L)
right_shell = finish(shell, addR, half_R, relief=lip_relief)


# ============================================================ other parts ==
# ---- muzzle shroud (also the LED bezel and diffuser) -------------------------
def make_shroud():
    fr_x1 = -rim_len
    fr_x0 = fr_x1 - (rim_r - shroud_r)                    # 45 degree flare
    skin = P.diffuser_t / math.cos(math.radians(45))
    solid = union([
        oct_x(shroud_front, wall, shroud_r),              # cage tube + spigot core
        oct_x(shroud_front, shroud_front + 4, shroud_r + 1.2),   # front rim
        oct_x(fr_x0, fr_x1, shroud_r, rim_r),             # flare
        oct_x(fr_x1, 0, rim_r),                           # bezel rim
        oct_x(0, wall, spig_r0, spig_r1),                 # cone that seats in the body
        cyl_x(wall, wall + 2.0, P.flange_r),              # flange behind the wall
    ])
    led_room = union([
        oct_x(fr_x0 + skin, fr_x1, shroud_r, rim_r - skin),
        oct_x(fr_x1 - 0.01, 0.1, rim_r - skin),           # octagon pocket, ring drops in
    ]) - oct_x(fr_x0, 0.2, shroud_r)                      # keep the centre tube
    ribs = []
    for k in range(4):
        r_ = box(fr_x0, -(P.led_back_t + 0.2 + 1.7), -rib / 2, rib / 2, shroud_r - 0.5, rim_r + 1)
        ribs.append(r_.translate([0, 0, -AZ]).rotate([45 + 90 * k, 0, 0]).translate([0, 0, AZ]))
    solid = (solid - led_room) + (union(ribs) ^ led_room)
    solid = solid - cyl_x(shroud_front - 1, wall + 3, bare_r)            # barrel bore
    # vent slits on seven faces, sight slot on the top face
    slot = Manifold.cube([P.shroud_slot_len, P.shroud_slot_w, 12], True) \
        .rotate([0, 0, P.shroud_slot_angle])
    vents = []
    span = fr_x0 - 3 - (shroud_front + 6)
    for k in range(1, 8):
        for j in range(3):
            xs = shroud_front + 6 + P.shroud_slot_len / 2 + j * (span - P.shroud_slot_len) / 2
            vents.append(slot.translate([xs, 0, bare_r + 2]).rotate([45 * k, 0, 0])
                         .translate([0, 0, AZ]))
    sight = box(shroud_front - 1, fr_x0 - 4, -P.shroud_sight_w / 2, P.shroud_sight_w / 2,
                AZ + bare_r - 3, AZ + shroud_r + 4)
    return solid - union(vents) - sight


# ---- fan duct ----------------------------------------------------------------
def make_duct():
    xf = fan_x0 - 0.15                                    # face against the fan
    zc = (out_z0 + out_z1) / 2
    hz = (out_z1 - out_z0) / 2
    dw, br = P.duct_wall, P.duct_bore / 2
    flange = box(xf - rib, xf, -flange_hw, flange_hw, max(out_z0 - 3, wall + 1.0), flange_z1)
    outer_ = Manifold.batch_hull([
        box(xf - rib - 0.1, xf - rib, -out_hw - dw, out_hw + dw, zc - hz - dw, zc + hz + dw),
        cyl_x(bay_x1, bay_x1 + 0.1, br + dw)])
    inner_ = Manifold.batch_hull([
        box(xf - 0.1, xf + 0.1, -out_hw, out_hw, zc - hz, zc + hz),
        cyl_x(bay_x1 - 0.1, bay_x1, br)])
    spigot = cyl_x(bay_x1 - 3.0, bay_x1 + 0.05, bay_r - 0.15)
    return (flange + outer_ + spigot) - inner_ - cyl_x(bay_x1 - 3.1, bay_x1 + 0.2, br)


# ---- barrel clamp ring -------------------------------------------------------
def make_clamp():
    ring = oct_x(clamp_x0, clamp_x1, clamp_r)
    ears = union([box(clamp_x0, clamp_x1, s * 0.75 if s > 0 else -5.75,
                      5.75 if s > 0 else -0.75, AZ + clamp_r - 0.5, AZ + clamp_r + 9)
                  for s in (-1, 1)])
    x_seat = clamp_x0 + P.clamp_len + P.ceramic_paper_t
    m = ring + ears
    m = m - cyl_x(clamp_x0 - 0.1, x_seat, P.clamp_bore / 2)              # tube seat
    m = m - cyl_x(x_seat - 0.1, clamp_x1 + 0.1, P.duct_bore / 2)         # air hole
    m = m - box(clamp_x0 - 0.1, clamp_x1 + 0.1, -0.75, 0.75, AZ, AZ + 40)  # pinch slit
    return m - cyl_y((clamp_x0 + clamp_x1) / 2, AZ + clamp_r + 4.8, 1.7, -7, 7)


# ---- small parts -------------------------------------------------------------
def make_pd_bar():
    m = prism(uv_rect(P.pd_u - 12.3, P.pd_u + 12.3, PD_BAR_V[0], PD_BAR_V[1]), pd_sock - 2.5, pd_sock)
    for bu, bv in pd_boss:
        cx, cz = G(bu, bv)
        m = m - cyl_y(cx, cz, 1.4, pd_sock - 3, pd_sock + 1)
    return m


def make_port_plug():
    """Cover for the data port. Built in grip axes, pushed in along +u."""
    plate = rounded(cw - 0.3, ch - 0.3, 1.4).extrude(cdp)
    collar = rounded(mw - 0.3, mh - 0.3, 0.4).extrude(cdp + 0.35)
    tongue = rounded(6.6, 1.6, 0.3).extrude(cdp + 4.0)
    tab = Manifold.cube([4.0, 3.4, 1.0]).translate([-cw / 2 - 3.5, -1.7, 0])   # pull tab
    m = plate + collar + tongue + tab            # z = 0 is the flush outer face
    PRINT_AS["data_port_plug"] = m               # prints exactly like this, face down
    # turn local z so it points into the grip (along -u); the tab points down
    return to_grip(m.rotate([0, -90, 0]).translate([d, 0, -usb_v]))


PRINT_AS = {}    # parts that are exported in a different pose than they sit in the gun


def make_led_back():
    """Thin ring that closes the back of the bezel behind the LED ring."""
    m = cyl_x(-P.led_back_t, 0, P.led_od / 2 + tol - 0.2) - cyl_x(-P.led_back_t - 1, 1, P.flange_r + 0.3)
    return m - box(-P.led_back_t - 1, 1, -3.5, 3.5, AZ + 14, AZ + 22.5)     # LED wires


shroud = make_shroud()
duct = make_duct()
clamp = make_clamp()
pd_bar = make_pd_bar()
port_plug = make_port_plug()

PARTS = {
    "left_shell": left_shell, "right_shell": right_shell, "muzzle_shroud": shroud,
    "fan_duct": duct, "barrel_clamp_ring": clamp,
    "pd_clamp_bar": pd_bar, "data_port_plug": port_plug, "led_back_ring": make_led_back(),
}
COLORS = {
    "left_shell": (0.27, 0.29, 0.32), "right_shell": (0.33, 0.35, 0.38),
    "muzzle_shroud": (0.86, 0.84, 0.78), "fan_duct": (0.55, 0.60, 0.66),
    "barrel_clamp_ring": (0.72, 0.68, 0.60),
    "pd_clamp_bar": (0.98, 0.45, 0.10), "data_port_plug": (0.98, 0.45, 0.10),
    "led_back_ring": (0.86, 0.84, 0.78),
}
# how each part is turned so its flat side lies on the print bed
PRINT_ROT = {
    "left_shell": [90, 0, 0], "right_shell": [-90, 0, 0], "muzzle_shroud": [0, -90, 0],
    "fan_duct": [0, 90, 0], "barrel_clamp_ring": [0, 90, 0],
    "pd_clamp_bar": [-90, 0, 0], "data_port_plug": None, "led_back_ring": [0, 90, 0],
}
CONES = {"ToF A view": (tof_cone("A"), (0.98, 0.80, 0.30)),
         "ToF B view": (tof_cone("B"), (0.98, 0.80, 0.30))}


# ============================ the bought parts, as simple blocks (for checks) ==
def components():
    c = {}
    x_rear = P.barrel_len - P.barrel_protrude
    tube = cyl_x(-P.barrel_protrude + 14, x_rear, P.barrel_od / 2)
    nozzle = Manifold.batch_hull([cyl_x(-P.barrel_protrude + 14, -P.barrel_protrude + 14.1, P.barrel_od / 2),
                                  box(-P.barrel_protrude, -P.barrel_protrude + 6, -P.nozzle_w / 2,
                                      P.nozzle_w / 2, AZ - P.nozzle_h / 2, AZ + P.nozzle_h / 2)])
    c["barrel"] = ((tube + nozzle) - cyl_x(-P.barrel_protrude + 14, x_rear + 1, P.barrel_id / 2), (0.80, 0.82, 0.85))
    c["ceramic wrap"] = (cyl_x(clamp_x0, x_rear, P.barrel_wrap_od / 2) - cyl_x(clamp_x0 - 1, x_rear + 1, P.barrel_od / 2),
                         (0.95, 0.95, 0.90))
    xl = -(P.led_back_t + 0.1)
    c["LED ring"] = (cyl_x(xl - P.led_t, xl, P.led_od / 2) - cyl_x(xl - 5, 1, P.led_id / 2), (0.2, 0.75, 0.45))
    can = along_ir(Manifold.cylinder(P.ir_can_len, P.ir_can_d / 2, P.ir_can_d / 2, 32).translate([0, 0, ir_t0]))
    brd = along_ir(Manifold.cube([P.ir_board_h, P.ir_board_w, 1.6], True).translate([0, 0, ir_t_board + 0.9]))
    c["IR sensor"] = (can + brd, (0.75, 0.25, 0.25))
    c["thermal fuse"] = (cyl_x(fuse_x0, fuse_x0 + P.fuse_len, P.fuse_d / 2, n=24), (0.9, 0.8, 0.3))
    c["fan"] = (box(fan_x0, fan_x1, -fan_hw, fan_hw, fan_z0, fan_z1), (0.15, 0.15, 0.17))
    c["relay"] = (box(rx0, rx1, -rhw, rhw, relay_z, relay_z + 1.6)                 # board
                  + box(rx0 + 1, rx1 - 1, -rhw + 2, rhw - 2, relay_z, relay_z + P.relay[2]),
                  (0.20, 0.40, 0.80))
    yb = -IW + P.board_standoff
    c["MPU6050"] = (box(mx, mx + P.mpu[0], yb, yb + P.mpu[2], mz, mz + P.mpu[1]), (0.30, 0.60, 0.90))
    my1 = GI - P.board_standoff
    c["MOSFET"] = (prism(uv_rect(mu0, mu1, mv0, mv1), my1 - P.mosfet[2], my1), (0.80, 0.30, 0.30))
    c["vibration motor"] = (box(vx, vx + P.vib[0], IW - P.vib[2], IW, vz, vz + P.vib[1]), (0.60, 0.30, 0.70))
    if P.switch_kind == "toggle":
        th, tw, td = P.toggle_body
        td += P.toggle_terminals
        xb = L - wall - P.toggle_nut_gap
        sw_solid = (box(xb - td, xb, -tw / 2, tw / 2, P.switch_z - th / 2, P.switch_z + th / 2)
                    + cyl_x(xb, L + 8.0, P.toggle_hole_d / 2 - 0.2, z=P.switch_z)          # bushing
                    + cyl_x(L, L + 6.0, 9.5, z=P.switch_z))                              # boot nut
    else:
        sw_solid = (box(L - P.switch_depth, L + 1.5, -P.switch_w / 2 + 1, P.switch_w / 2 - 1, sw0 + 1, sw1 - 1)
                    + box(L - 0.4, L + 1.5, -P.switch_w / 2 - 1.5, P.switch_w / 2 + 1.5, sw0 - 1.5, sw1 + 1.5))
    c["rear switch"] = (sw_solid,
                          (0.85, 0.15, 0.15))
    py = -GI + pico_so
    c["Pico breakout"] = (prism(uv_rect(pico_u0, pico_u1, pico_v0, pico_v1), py, py + P.pico[2]), (0.15, 0.55, 0.30))
    top = py + P.pico[2] + 0.05
    c["Pico plug space"] = (prism(uv_rect(pico_u0, pico_u1, pico_v0, pico_v1), top, top + P.pico_plug_h),
                            (0.70, 0.90, 0.70))
    c["buck XY-3606"] = (prism(uv_rect(buck_u0, buck_u1, buck_v0, buck_v1), buck_y0, buck_y0 + P.buck[2]),
                         (0.20, 0.35, 0.75))
    c["PD trigger"] = (prism(uv_rect(pdu0, pdu1, pd_v0, pd_v1), pd_pcb, pd_seat)
                       + prism(uv_rect(P.pd_u - 4.5, P.pd_u + 4.5, pd_v1 - 7.5, pd_v1), pd_sock, pd_pcb),
                       (0.25, 0.65, 0.65))
    for i, (ways, how, a0, a1, b0, b1, y0, y1) in enumerate(WAGO_SLOTS):
        c[f"Wago {i + 1} ({ways}-way)"] = (prism(uv_rect(a0, a1, b0, b1), y0, y1), (0.95, 0.60, 0.15))
    for name, T in (("ToF A", TA), ("ToF B", TB)):
        zf = P.tof_chip_h
        pcb = Manifold.cube([tb_short, tb_long, tb_pcb], True).translate([T["cx"], 0, zf + 0.15 + tb_pcb / 2])
        chip = Manifold.cube([2.4, 4.4, zf], True).translate([0, 0, zf / 2 + 0.1])
        plugs = Manifold.cube([2.6, 15.3, 14.0], True).translate([T["hx"], 0, T["zb"] + 7.2])
        c[name] = (T["place"](pcb + chip + plugs), (0.55, 0.25, 0.75))
    return c


COMPONENTS = components()


# ================================================================== checks ==
WIRED = ["Pico breakout", "buck XY-3606", "PD trigger", "MOSFET", "relay", "MPU6050", "vibration motor", "rear switch", "fan", "IR sensor", "ToF A", "ToF B"]


def check_wires():
    """Every board that needs wires must be reachable from the Pico's plug space."""
    import wiring
    bundles = {n: P.wire_bundle for n in WIRED + [k for k in COMPONENTS if k.startswith("Wago")]}
    bundles["LED ring"] = P.led_bundle
    bundles["thermal fuse"] = 2.0                               # its bare legs, through the lead slot
    comps = {n: m for n, (m, _) in COMPONENTS.items() if n != "Pico plug space"}
    envelope = outer + oct_x(-rim_len - 0.5, 0.1, rim_r)       # the gun incl. the LED bezel
    return wiring.check(envelope, PARTS.values(), comps, bundles, COMPONENTS["Pico plug space"][0],
                        os.path.join(OUT, "wire_paths.png"))


def run_checks():
    lines = []
    say = lines.append
    say("PrintBarber Air enclosure - build report")
    say("=" * 60)
    bb_all = union(list(PARTS.values())).bounding_box()
    say(f"Overall size (X, Y, Z): {bb_all[3] - bb_all[0]:.0f} x {bb_all[4] - bb_all[1]:.0f} "
        f"x {bb_all[5] - bb_all[2]:.0f} mm")
    say(f"Sensor block top: {HOOD_TOP:.1f} mm above the body floor "
        f"({HOOD_TOP - H:.1f} above the body roof); chin bottom {-z_lo:.1f} mm below the body floor")
    say(f"IR aim angle: {math.degrees(IR_ANGLE):.1f} degrees down "
        f"(sensor {ir_r:.1f} above the barrel axis, target {ir_dist:.0f} ahead)")
    say(f"Intake open area: {INTAKE_AREA:.0f} mm2 rear slits (need 400), plus a "
        f"{P.fan_intake_d:.0f} mm fan inlet on the {P.fan_intake_side} side "
        f"(about {INLET_AREA:.0f} mm2 open)")
    say(f"Shell screws: {len(SCREWS)} x M3 (need 7)")
    say("")
    say("Printable parts")
    total = 0.0
    for name, m in PARTS.items():
        b = m.bounding_box()
        vol = m.volume() / 1000
        total += vol
        ok = "ok" if m.status().name == "NoError" and not m.is_empty() else "PROBLEM"
        say(f"  {name:18s} {b[3] - b[0]:6.1f} x {b[4] - b[1]:5.1f} x {b[5] - b[2]:6.1f} mm"
            f"  {vol:6.1f} cm3  pieces={len(m.decompose())}  {ok}")
    say(f"  plastic if printed solid: {total:.0f} cm3 = about {total * 1.07:.0f} g in ASA "
        f"(real prints with infill weigh less)")
    say("")
    say("Hot zone: plastic within %.1f mm of the bare barrel (must be none)" % P.air_gap)
    keep = cyl_x(-P.barrel_protrude, clamp_x0 - 0.05, P.barrel_od / 2 + 6.0)
    bad = False
    for name, m in PARTS.items():
        v = (m ^ keep).volume()
        if v > 0.5:
            bad = True
            say(f"  !! {name}: {v:.1f} mm3 inside the 6 mm zone")
    if not bad:
        say("  none - every part keeps 6 mm or more")
    say("")
    say("Collisions between bought parts and printed parts (should be none)")
    hits = 0
    for cname, (cm, _) in COMPONENTS.items():
        for pname, pm in PARTS.items():
            if cname in ("barrel", "ceramic wrap") and pname == "barrel_clamp_ring":
                continue        # the clamp is meant to grip the wrapped tube
            if cname == "Pico breakout" and pname == "data_port_plug":
                continue        # the plug's tongue sits inside the USB socket
            v = (cm ^ pm).volume()
            if v > 1.0:
                hits += 1
                say(f"  !! {cname} overlaps {pname} by {v:.0f} mm3")
    names = list(COMPONENTS)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            v = (COMPONENTS[a][0] ^ COMPONENTS[b][0]).volume()
            if v > 1.0 and {a, b} != {"barrel", "ceramic wrap"}:
                hits += 1
                say(f"  !! {a} overlaps {b} by {v:.0f} mm3")
    pn = list(PARTS)
    for i, a in enumerate(pn):
        for b in pn[i + 1:]:
            v = (PARTS[a] ^ PARTS[b]).volume()
            if v > 1.0:
                hits += 1
                say(f"  !! printed parts {a} and {b} overlap by {v:.0f} mm3")
    if hits == 0:
        say("  none")
    say("")
    say("ToF view cones (%.1f deg wide incl. margin): plastic or metal inside them (must be none)"
        % (2 * math.degrees(TOF_HALF)))
    clear = True
    for cname, (cone, _) in CONES.items():
        for pname, pm in list(PARTS.items()) + [("barrel", COMPONENTS["barrel"][0])]:
            v = (cone ^ pm).volume()
            if v > 0.5:
                clear = False
                say(f"  !! {cname} hits {pname} ({v:.0f} mm3)")
    if clear:
        say("  none - both sensors see past the shroud")
    say("")
    say("Wire paths from the Pico (bundle %.0f mm wide, LED ring %.0f mm; see wire_paths.png)"
        % (P.wire_bundle, P.led_bundle))
    for name, ok in check_wires().items():
        say(f"  {name:16s} {'reached' if ok else '!! NOT REACHED - no path wide enough'}")
    say("")
    say("ToF geometry, for the firmware (flat surface square to the barrel,")
    say("d = distance from the nozzle tip):")
    reach = P.barrel_protrude + P.tof_recess
    for name, ((x0, z0), ang) in TOF.items():
        a = math.radians(abs(ang))
        side = "above" if z0 > AZ else "below"
        spot = abs(z0 - AZ) - (reach + 30.0) * math.tan(a)
        say(f"  ToF {name}: {abs(z0 - AZ):.1f} mm {side} the barrel axis, tilted {abs(ang):.0f} deg "
            f"toward it. reading = (d + {reach:.1f}) / {math.cos(a):.3f}")
        say(f"           at d = 30 it looks at a {2 * (reach + 30) * math.tan(TOF_HALF):.0f} mm patch "
            f"centred {spot:.0f} mm {side} the hot spot; d = 20 mm reads {(20 + reach) / math.cos(a):.0f} mm")
    say("")
    say("Hand loop: front leg %.0f mm behind the front face; bottom bar meets the grip "
        "%.0f mm down its front edge" % (P.loop_pts[0][0], -loop_end[1] / CR))
    say("  finger room on the grip front between the receiver block and the loop bar: %.0f mm"
        % ((-loop_end[1] - FR) / CR - P.block_bottom))
    say("")
    say("Overhangs steeper than 45 degrees, in print position (area that needs support)")
    for name, m in PARTS.items():
        say(f"  {name:18s} {overhang_area(PRINT_AS.get(name, m), PRINT_ROT[name]):7.0f} mm2")
    return "\n".join(lines)


def overhang_area(m, rot, detail=False):
    """Area of downward faces steeper than 45 degrees that do not sit on the bed."""
    if rot:
        m = m.rotate(rot)
    zmin = m.bounding_box()[2]
    mesh = m.to_mesh()
    v = np.asarray(mesh.vert_properties)[:, :3]
    tri = v[np.asarray(mesh.tri_verts)]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(n, axis=1) / 2
    nz = n[:, 2] / np.maximum(2 * area, 1e-12)
    zc = tri[:, :, 2].mean(axis=1) - zmin
    bad = (nz < -0.72) & (zc > 0.3)
    if detail:
        return tri[bad], area[bad], zc[bad]
    return float(area[bad].sum())


def write_stl(path, m):
    mesh = m.to_mesh()
    v = np.asarray(mesh.vert_properties)[:, :3].astype(np.float32)
    t = np.asarray(mesh.tri_verts)
    tri = v[t]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    rec = np.zeros(len(tri), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = nrm, tri
    with open(path, "wb") as f:
        f.write(b"PrintBarber Air".ljust(80, b" "))
        f.write(np.uint32(len(tri)).tobytes())
        f.write(rec.tobytes())


def export():
    os.makedirs(os.path.join(OUT, "stl"), exist_ok=True)
    for name, m in PARTS.items():
        m = PRINT_AS.get(name, m)
        rot = PRINT_ROT[name]
        if rot:
            m = m.rotate(rot)
        b = m.bounding_box()
        m = m.translate([-b[0], -b[1], -b[2]])
        write_stl(os.path.join(OUT, "stl", name + ".stl"), m)


if __name__ == "__main__":
    report = run_checks()
    print(report)
    export()
    with open(os.path.join(OUT, "report.txt"), "w", encoding="utf-8") as f:
        f.write(report + "\n")
    if "--no-render" not in sys.argv:
        import views
        views.make_all(PARTS, COMPONENTS, COLORS, OUT, cones=CONES)
    print("\nDone. Files are in", OUT)
