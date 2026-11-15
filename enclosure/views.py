"""
Draws the preview pictures (assembled, exploded, section) without any 3D
viewer: a small software renderer using only numpy and Pillow.

You normally don't run this file directly - build.py calls make_all().
"""
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SS = 2            # draw at 2x and shrink, for smooth edges
BG = (244, 245, 247)


def _camera(toward):
    """Camera basis from the direction pointing from the scene to the camera."""
    c = np.asarray(toward, dtype=float)
    c /= np.linalg.norm(c)
    right = np.cross([0.0, 0.0, 1.0], c)
    right /= np.linalg.norm(right)
    up = np.cross(c, right)
    return right, up, c


def _triangles(m):
    mesh = m.to_mesh()
    v = np.asarray(mesh.vert_properties)[:, :3].astype(float)
    return v[np.asarray(mesh.tri_verts)]


def render(items, toward, path, width=1700, title=None, labels=None, margin=70):
    """items: list of (solid, (r, g, b)).  labels: list of (text, (x, y, z))."""
    right, up, c = _camera(toward)
    light = right * -0.35 + up * 0.55 + c * 0.76
    light /= np.linalg.norm(light)

    tris, cols, ids = [], [], []
    for k, (m, col) in enumerate(items):
        if m is None or m.is_empty():
            continue
        t = _triangles(m)
        tris.append(t)
        cols.append(np.tile(np.asarray(col, dtype=float), (len(t), 1)))
        ids.append(np.full(len(t), k + 1))
    tri = np.concatenate(tris)
    col = np.concatenate(cols)
    pid = np.concatenate(ids)

    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ln = np.linalg.norm(nrm, axis=1)
    keep = ln > 1e-9
    tri, col, pid, nrm = tri[keep], col[keep], pid[keep], nrm[keep] / ln[keep][:, None]
    facing = nrm @ c > 1e-6
    tri, col, pid, nrm = tri[facing], col[facing], pid[facing], nrm[facing]

    sx, sy, sz = tri @ right, tri @ up, tri @ c
    x0, x1, y0, y1 = sx.min(), sx.max(), sy.min(), sy.max()
    W = width * SS
    scale = (W - 2 * margin * SS) / (x1 - x0)
    Hh = int((y1 - y0) * scale + 2 * margin * SS + (60 * SS if title else 0))
    px = (sx - x0) * scale + margin * SS
    py = (y1 - sy) * scale + margin * SS + (60 * SS if title else 0)

    depth = np.full((Hh, W), -1e9)
    img = np.empty((Hh, W, 3))
    img[:] = np.asarray(BG) / 255.0
    nbuf = np.zeros((Hh, W, 3))
    ibuf = np.zeros((Hh, W), dtype=np.int32)

    shade = 0.42 + 0.58 * np.clip(nrm @ light, 0, 1)
    rgb = col * shade[:, None]

    for i in range(len(tri)):
        ax, bx, cx = px[i]
        ay, by, cy = py[i]
        u0, u1 = max(int(min(ax, bx, cx)), 0), min(int(max(ax, bx, cx)) + 1, W - 1)
        v0, v1 = max(int(min(ay, by, cy)), 0), min(int(max(ay, by, cy)) + 1, Hh - 1)
        if u1 < u0 or v1 < v0:
            continue
        area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        if abs(area) < 1e-9:
            continue
        gx = np.arange(u0, u1 + 1) + 0.5
        gy = (np.arange(v0, v1 + 1) + 0.5)[:, None]
        w0 = ((bx - gx) * (cy - gy) - (by - gy) * (cx - gx)) / area
        w1 = ((cx - gx) * (ay - gy) - (cy - gy) * (ax - gx)) / area
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not inside.any():
            continue
        z = w0 * sz[i, 0] + w1 * sz[i, 1] + w2 * sz[i, 2]
        sub = depth[v0:v1 + 1, u0:u1 + 1]
        win = inside & (z > sub)
        if not win.any():
            continue
        sub[win] = z[win]
        img[v0:v1 + 1, u0:u1 + 1][win] = rgb[i]
        nbuf[v0:v1 + 1, u0:u1 + 1][win] = nrm[i]
        ibuf[v0:v1 + 1, u0:u1 + 1][win] = pid[i]

    # outline: where the surface direction, the part or the depth jumps
    edge = np.zeros((Hh, W), dtype=bool)
    for ax_ in (0, 1):
        dn = np.abs(np.diff(nbuf, axis=ax_)).sum(axis=2) > 0.30
        di = np.diff(ibuf, axis=ax_) != 0
        dz = np.abs(np.diff(np.where(depth < -1e8, 0, depth), axis=ax_)) > 1.2
        e = dn | di | dz
        if ax_ == 0:
            edge[:-1] |= e
        else:
            edge[:, :-1] |= e
    img[edge] *= 0.38

    out = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    out = out.resize((W // SS, Hh // SS), Image.LANCZOS)
    draw = ImageDraw.Draw(out)
    try:
        f_big = ImageFont.truetype("segoeui.ttf", 30)
        f_small = ImageFont.truetype("segoeui.ttf", 15)
    except OSError:
        f_big = f_small = ImageFont.load_default()
    if title:
        draw.text((margin, 22), title, fill=(30, 32, 36), font=f_big)
    for text, pos in (labels or []):
        p = np.asarray(pos, dtype=float)
        lx = ((p @ right) - x0) * scale / SS + margin
        ly = (y1 - (p @ up)) * scale / SS + margin + (60 if title else 0)
        tw = draw.textlength(text, font=f_small)
        draw.rectangle([lx - tw / 2 - 4, ly - 10, lx + tw / 2 + 4, ly + 10], fill=(255, 255, 255))
        draw.text((lx - tw / 2, ly - 10), text, fill=(20, 20, 20), font=f_small)
    _save(out, path)
    return path


def _save(img, path):
    """Write via a temporary file; if the picture is open elsewhere (Windows locks
    it), retry a few times and then carry on without it instead of stopping."""
    import time
    tmp = path + ".tmp.png"
    img.save(tmp)
    for _ in range(10):
        try:
            os.replace(tmp, path)
            return
        except OSError:
            time.sleep(0.5)
    print(f"  (could not replace {os.path.basename(path)} - is it open? new version left in {tmp})")


def _centre(m):
    b = m.bounding_box()
    return ((b[0] + b[3]) / 2, (b[1] + b[4]) / 2, (b[2] + b[5]) / 2)


def make_all(parts, comps, colors, out_dir, cones=None):
    os.makedirs(out_dir, exist_ok=True)
    P = [(parts[n], colors[n]) for n in parts]
    C = [(m, col) for m, col in comps.values()]

    render(P + C, (-0.55, -0.62, 0.42), os.path.join(out_dir, "view_assembled.png"),
           title="PrintBarber Air - assembled")
    render(P + C, (-1.0, -0.42, 0.30), os.path.join(out_dir, "view_front.png"),
           title="Front view (IR window, ToF A above it, ToF B in the chin)")
    render(P + C, (0.0, -1.0, 0.0), os.path.join(out_dir, "view_side.png"),
           title="Side view (left side, muzzle to the left)")
    render(P + C, (0.62, 0.55, 0.40), os.path.join(out_dir, "view_rear.png"),
           title="Rear three-quarter view (switch, data port, heel)")

    # exploded: shells slide apart sideways, shroud forward, small parts out
    move = {"left_shell": (0, -95, 0), "right_shell": (0, 95, 0), "muzzle_shroud": (-75, 0, 0),
            "barrel_clamp_ring": (0, 0, 0), "fan_duct": (0, 0, 0),
            "pd_clamp_bar": (0, -35, -30), "data_port_plug": (40, 0, 0),
            "led_back_ring": (-22, 0, 0)}
    ex = [(parts[n].translate(list(move.get(n, (0, 0, 0)))), colors[n]) for n in parts]
    cmove = {"LED ring": (-45, 0, 0)}       # so the ring shows between shroud and back ring
    C_ex = [(m.translate(list(cmove.get(n, (0, 0, 0)))), col) for n, (m, col) in comps.items()]
    render(ex + C_ex, (-0.50, -0.70, 0.45), os.path.join(out_dir, "view_exploded.png"),
           width=2000, title="Exploded view")

    # sections through the centre plane (Y = 0)
    def half(m, keep_left):
        return m.trim_by_plane([0, -1.0 if keep_left else 1.0, 0], 0.0)

    for keep_left, cam, name, ttl in (
            (True, (0, 1, 0), "section_left_half.png",
             "Section at the centre plane - looking into the LEFT shell (muzzle to the right)"),
            (False, (0, -1, 0), "section_right_half.png",
             "Section at the centre plane - looking into the RIGHT shell (muzzle to the left)")):
        items = [(half(parts[n], keep_left), colors[n]) for n in parts]
        labels = []
        for cname, (m, col) in comps.items():
            h = half(m, keep_left)
            if h.is_empty() or h.volume() < 0.25 * m.volume():
                continue
            items.append((h, col))
            cx, cy, cz = _centre(h)
            labels.append((cname, (cx, 0.0, cz)))
        render(items, cam, os.path.join(out_dir, name), width=2000, title=ttl, labels=labels)

    # the ToF view cones next to the shroud, cut at the centre plane
    if cones:
        items = [(half(parts[n], False), colors[n]) for n in parts]
        items += [(half(m, False), col) for m, col in comps.values()]
        labels = []
        for cname, (m, col) in cones.items():
            h = half(m, False).trim_by_plane([1.0, 0, 0], -150.0)
            items.append((h, col))
            cx, cy, cz = _centre(h)
            labels.append((cname, (cx - 25, 0.0, cz)))
        render(items, (0, -1, 0), os.path.join(out_dir, "section_tof_views.png"), width=2000,
               title="ToF view cones (yellow, 28 deg incl. margin) clear the shroud", labels=labels)

    # the shells on their own, open side up, as they sit while you fit the parts
    for n, cam in (("left_shell", (-0.25, 0.80, 0.55)), ("right_shell", (-0.25, -0.80, 0.55))):
        render([(parts[n], colors[n])], cam, os.path.join(out_dir, f"inside_{n}.png"),
               title=f"Inside of the {n.replace('_', ' ')}")
