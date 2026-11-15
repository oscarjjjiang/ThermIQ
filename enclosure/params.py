"""
PrintBarber Air enclosure - every dimension lives here, in millimetres.

Change a number, then run:   .venv\\Scripts\\python enclosure\\build.py
The STL files and preview pictures in enclosure\\out are rebuilt.

Values marked  [MEASURE]  are guesses for parts that vary between sellers.
Measure your real part with calipers and type the number in before printing.

Coordinate system (side view, muzzle pointing left):
    X = along the barrel. X = 0 is the front face of the body, +X is the rear.
    Y = left/right. Y = 0 is the seam between the two shells. Left shell is -Y.
    Z = up. Z = 0 is the underside of the upper body.
The grip has its own tilted frame:
    u = front-to-back across the grip (u = 0 is the grip's front face)
    v = down the grip (v = 0 is where the grip's front face meets the body)
"""

# ----------------------------------------------------------------- printing
wall = 2.4            # shell wall thickness
rib = 1.6             # internal ribs, pocket walls
tol = 0.3             # fit tolerance around every part
clearance = 1.5       # free space kept around every board
lip_t = 0.8           # alignment lip thickness along the seam
lip_h = 1.5           # how far the lip reaches into the other shell

# --------------------------------------------------------------- upper body
body_len = 190.0
body_w = 48.0
body_h = 52.0
body_chamfer = 5.0    # 45 degree chamfer on the long edges
axis_z = 19.0         # height of the barrel centre line above the body floor

# ------------------------------------------------------------- barrel (metal)
barrel_od = 12.0
barrel_id = 11.0
barrel_len = 85.0
barrel_protrude = 60.0     # length in front of the body
barrel_wrap_od = 16.0      # tube wrapped in ceramic paper
clamp_bore = 16.5
clamp_len = 10.0           # only the rear 10 mm of the tube is held
clamp_af = 30.0            # clamp ring outside, across the flats (octagon)
clamp_shoulder = 2.0       # rear lip that stops the tube sliding back
ceramic_paper_t = 1.0      # paper washer between tube end and the lip
air_gap = 6.5              # plastic-free gap around the bare tube (min 6)
nozzle_w = 17.0
nozzle_h = 3.0
nozzle_protrude = 5.0      # slot nozzle sticks out of the shroud this far

# ------------------------------------------------------------ muzzle shroud
shroud_wall = 2.0
shroud_slot_w = 3.2        # vent slit width
shroud_slot_len = 12.0
shroud_slot_angle = 30.0   # slits are slanted this many degrees
shroud_sight_w = 9.0       # open slot on top so the IR sensor can see out
diffuser_t = 1.1           # thin skin the LED ring shines through
flange_r = 17.6            # must be smaller than led_id / 2 (ring slides over)

# ----------------------------------------------------------------- LED ring
led_od = 50.0              # [MEASURE]
led_id = 36.0              # [MEASURE]
led_t = 3.2                # [MEASURE] board plus LEDs
led_back_t = 1.2           # thin printed ring that closes the back of the bezel

# ---------------------------------------------------- MLX90614 infrared sensor
ir_board_w = 17.0          # [MEASURE] across the gun
ir_board_h = 12.0          # [MEASURE]
ir_can_d = 9.0
ir_can_len = 17.0
ir_window_d = 10.0
ir_target_ahead = 30.0     # aims at the spot this far in front of the nozzle
ir_wire_room = 14.0        # space behind the board for the header and wires

# ------------------------------------------------------ thermal fuse and duct
fuse_d = 4.0
fuse_len = 11.0
fuse_bay_len = 40.0
fuse_bay_bore = 14.0
duct_bore = 11.0           # round end of the fan duct (matches the tube bore)
duct_wall = 1.6

# ---------------------------------------------------------------- blower fan
fan_size = 40.0            # [MEASURE]
fan_t = 20.0               # [MEASURE] report says 40x40x20, brief says 10
fan_outlet_len = 20.0      # [MEASURE] outlet size along the 40 mm side
fan_outlet_w = 18.0        # [MEASURE] outlet size across the thickness
fan_outlet_offset = 2.0    # [MEASURE] outlet starts this far from the corner
fan_x = 92.0               # front face of the fan
# The blower's round inlet is on its flat 40 x 40 face, which faces the side of
# the gun. A matching hole in the side wall plus a short collar out to the fan
# lets it breathe straight from outside.
fan_intake_d = 28.0        # [MEASURE] diameter of the inlet hole on the fan's face
fan_intake_off = (0.0, 0.0)  # [MEASURE] inlet centre from the fan face's centre (X, Z)
fan_intake_side = "right"  # "left", "right" or "both" - the side your fan's inlet faces
fan_grille_bars = 3        # finger guard bars across the hole (0 = open hole)
fan_grille_w = 1.6

# ---------------------------------------------------- boards in the upper body
#                 (length, height, thickness)
relay = (50.0, 26.0, 19.0)
mosfet = (34.0, 17.0, 12.0)
mpu = (21.0, 16.0, 3.0)
vib = (22.0, 20.0, 8.0)
vib_extra = 0.5            # its pocket is this much bigger than the module, each way
relay_x = 30.0             # relay lies flat on top of the fuse bay
mpu_pos = (61.0, 30.5)     # (X, Z) of the board's front-bottom corner, left wall
mosfet_uv = (15.0, 52.5)   # in the lower grip, right wall: (u, v) of its front-top corner,
                           # long side down the grip (moved out of the wire lane's way)
vib_pos = (136.0, 15.0)    # right wall, pressed against the shell
board_standoff = 2.0

# --------------------------------------------- rear switch (the only switch)
switch_kind = "toggle"     # "rocker": KCD1 snap-in cut-out   "toggle": round hole
# Toggle switch KN3C-101 (Joinfworld, with boot cover): M12 threaded bushing,
# fixed with the boot's nut outside and a nut + washer inside.
toggle_hole_d = 12.2       # [MEASURE] bushing thread 12 mm + 0.2
toggle_body = (30.0, 20.0, 20.0)   # measured 15 x 20 x 30 mm: height (lever moves
                                   # up/down), width, depth behind the panel. 20 is kept
                                   # for both short sides so it fits either way round.
toggle_terminals = 10.0    # screw terminals and wire bends below the body
toggle_nut_gap = 3.0       # inside nut + washer between the panel and the body
switch_w = 15.0            # KCD1 cut-out, across the gun
switch_h = 21.0
switch_z = 33.4            # centre height on the rear face
switch_panel_t = 2.0       # wall thickness left at the cut-out (1.5 - 2)
switch_depth = 24.0        # switch body plus terminals behind the panel

# ------------------------------------------------------------ wire passages
# Lane along the inside of the left wall, front of the body to the rear bay:
# (X from, X to, inner edge Y, Z from, Z to). It is notched through the ribs
# it crosses so a wire bundle can get past the fan.
wire_lane = (3.0, 165.0, -13.4, 18.0, 27.0)
wire_bundle = 6.0          # the build checks every board is reachable with this bundle
led_bundle = 3.0           # the LED ring's 3 thin wires use the small notch in the bezel

# ------------------------------------------------------------- intake slits
intake_n = 7               # slits per side
intake_w = 3.4
intake_z0 = 36.5
intake_z1 = 46.5
intake_x0 = 142.0
intake_pitch = 5.4
intake_angle = 30.0

# --------------------------------------------------------------------- grip
grip_rake = 15.0           # degrees, heel swept back
grip_x = 134.5             # where the grip's front face meets the body floor
grip_len = 118.0           # brief asked for 105 - see README for why
grip_w = 34.0
grip_d = 46.0              # brief asked for 42 - see README for why
grip_chamfer = 6.0
block_front = -39.5        # receiver block: front face, in u (in front of grip);
                           # long enough to hold four standing Wagos in front of the Pico
block_bottom = 52.4        # receiver block: underside, in v

# ---------------------------------------------------------- boards in the grip
pico = (57.0, 42.0, 15.0)      # screw-terminal breakout with the Pico on it
pico_usb_height = 12.0     # [MEASURE] breakout underside to USB socket centre
pico_usb_overhang = 1.0    # [MEASURE] socket sticks out past the board edge
pico_hole_inset = 3.0      # [MEASURE] mounting holes, from each corner
pico_v = 1.5               # top edge of the board
pico_plug_h = 9.5          # [MEASURE] free space kept above the breakout for upright
                           # Dupont plugs and their wire bends (on top of the 15 mm stack)
grip_top_right = 24.0      # right side of the receiver block and upper grip is widened
                           # to this (flush with the body) so the Wagos clear the plugs
wide_v = 46.0              # the widening runs down the grip to here, then slopes back in
buck = (63.0, 27.0, 12.0)      # XY-3606
buck_uv = (9.5, 51.0)
pd = (25.0, 12.0, 5.0)         # USB-C PD trigger board
pd_u = 23.0                # centre of the board, front-to-back
pd_y = 5.5                 # socket centre, off the seam toward the right
pd_socket_h = 3.2
# Wago 221 lever connectors: length (the way the wires go in) and thickness,
# and width for each size (2-, 3- and 5-way).
wago_len = 20.2            # [MEASURE]
wago_h = 8.5               # [MEASURE]
wago_w = {2: 13.1, 3: 18.7, 5: 29.8}   # [MEASURE]
# One entry per connector: (ways, how it sits, u, v of the pocket's front-top
# corner). Wires always go in from the open side of the pocket.
#   "flat":     lies against the right wall (widened side), wires in from below
#   "stand_dn": stands across the gun in the front of the receiver block,
#               wires in from below
#   "stand_up": the same, wires in from above; the two rows share the gap
#               between them for wiring
wagos = [(5, "stand_dn", -35.0, -4.0), (5, "stand_dn", -25.0, -4.0),
         (5, "stand_up", -35.0, 24.3), (5, "stand_up", -25.0, 24.3),
         (5, "flat", -14.0, 4.5), (3, "flat", 17.3, 9.8)]
wago_rib = 1.2             # walls between Wago pockets

# -------------------------------------------------------------- cable ports
usbc_slot = (9.5, 3.6, 1.5)      # power port: width, height, corner radius
usbc_cbore = (13.0, 7.5, 2.0)    # width, height, depth
musb_slot = (8.5, 3.5)           # data port
musb_cbore = (12.0, 8.0, 2.0)

# ------------------------------------------- ToF distance sensors (2 x VL53L0X)
# ToF A sits in the sensor block on top (above the infrared window), ToF B in
# the chin under the body. Both look past the muzzle shroud: their view cones
# must not touch it, or they would measure the shroud instead of the part.
tof_board = (25.0, 10.7, 1.6)   # [MEASURE] long side (across the gun), short side, PCB
tof_chip_off = 2.0         # [MEASURE] sensor chip centre to board centre, away from the pins
tof_chip_h = 1.0           # chip height above the PCB
tof_fov = 25.0             # VL53L0X full view cone, degrees
tof_fov_margin = 1.5       # extra degrees on each side kept free of plastic
tof_recess = 2.6           # chip face sits this far behind the front face
tof_header_depth = 16.0    # room behind the pins for Dupont plugs
tof_a_z = 67.0             # ToF A chip centre height (barrel axis is at axis_z)
tof_a_angle = 10.0         # ToF A tilted this many degrees down, toward the axis
tof_b_z = -17.5            # ToF B chip centre height
tof_b_angle = 4.0          # ToF B tilted this many degrees up, toward the axis

# ---------------------------------- lower frame: chin pod, keel and hand loop
chin_len = 24.0            # chin pod (holds ToF B) length behind the front face
keel_z = -12.0             # underside of the keel between the chin and the loop
frame_w = 22.0             # width of keel and loop
frame_t = 12.0             # loop bar thickness, side view
frame_chamfer = 3.0
# loop centre line (X, Z): top of the front leg, bottom of the leg, corner.
# The bottom bar runs straight back from the corner into the front of the grip.
loop_pts = [(73.0, -4.0), (79.0, -70.0), (99.0, -98.0)]

# ----------------------------------------------------------------- fasteners
insert_d = 4.2             # M3 heat-set insert hole
insert_depth = 5.5
m3_clear = 3.4
m3_head_d = 6.0            # counterbore for a socket-cap head
m3_head_seat = 8.0         # head sits this far from the seam (use M3 x 12)
boss_r_insert = 3.7
boss_r_screw = 4.2
pilot_m25 = 2.1            # self-tapping hole for M2.5 board screws

# screw positions.  body: (X, Z)   grip: (u, v)
body_screws = [(9.0, 46.0), (34.0, 6.2), (64.0, 6.2), (87.4, 45.4),
               (137.0, 45.9), (185.0, 6.0)]
grip_screws = [(4.8, 88.0), (4.8, 110.6), (41.2, 57.0), (41.2, 110.6), (-7.0, 48.6)]
# plus two in the lower frame (chin pod and loop corner), placed by build.py
