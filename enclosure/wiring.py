"""
Wire-path check: can a bundle of wires get from the Pico to every board?

The inside of the closed gun is turned into 1 mm cubes. Cubes that are not
plastic and not a bought part are free air. The free air is then shrunk by
half the bundle width, so only paths at least that wide survive. A board
counts as reached when it touches the piece of that air that also touches
the Pico's plug space.

build.py calls check(). It also draws wire_paths.png: the free paths seen
from the side, with the boards that can and cannot be reached.
"""
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

VOX = 1.0                     # cube size, mm


def _raster(manifold, z, x0, y0, nx, ny):
    """Cubes inside a solid at height z, as a boolean (ny, nx) grid."""
    acc = np.zeros((ny, nx), dtype=bool)
    for poly in manifold.slice(z).to_polygons():
        if len(poly) < 3:
            continue
        tmp = Image.new("1", (nx, ny), 0)
        ImageDraw.Draw(tmp).polygon([((p[0] - x0) / VOX, (p[1] - y0) / VOX) for p in poly], fill=1)
        acc ^= np.asarray(tmp, dtype=bool)          # even-odd: holes cancel out
    return acc


def _voxels(manifold, box):
    x0, y0, z0, nx, ny, nz = box
    out = np.zeros((nz, ny, nx), dtype=bool)
    for k in range(nz):
        out[k] = _raster(manifold, z0 + (k + 0.5) * VOX, x0, y0, nx, ny)
    return out


def _ball(r):
    n = int(np.ceil(r)) + 1
    g = np.mgrid[-n:n + 1, -n:n + 1, -n:n + 1]
    return (g ** 2).sum(axis=0) <= r * r


def check(outer, parts, comps, bundles, seed, out_png):
    """outer: the gun's outside shape. parts: printed parts. comps: name -> solid
    (all bought parts; they block wires). bundles: name -> bundle width (mm) for
    each board that needs wires. seed: where the wires start (Pico plug space).
    Returns {name: True/False}."""
    from manifold3d import Manifold, OpType
    b = outer.bounding_box()
    x0, y0, z0 = b[0] - 2, b[1] - 2, b[2] - 2
    nx, ny, nz = [int(np.ceil((b[3 + i] - b[i] + 4) / VOX)) for i in range(3)]
    box = (x0, y0, z0, nx, ny, nz)

    blockers = Manifold.batch_boolean(list(parts) + list(comps.values()), OpType.Add)
    free = _voxels(outer, box) & ~_voxels(blockers, box)
    seed_vox = _voxels(seed, box)
    near = ndimage.generate_binary_structure(3, 1)

    result, reach_main = {}, None
    for width in sorted(set(bundles.values()), reverse=True):
        ball = _ball(width / 2.0 / VOX)
        labels, _ = ndimage.label(ndimage.binary_erosion(free, structure=ball))
        ids = np.unique(labels[seed_vox & (labels > 0)])
        reach = np.isin(labels, ids[ids > 0])
        grown = ndimage.binary_dilation(reach, structure=ball)
        if reach_main is None:
            reach_main = grown
        for name, w in bundles.items():
            if w == width:
                touch = ndimage.binary_dilation(_voxels(comps[name], box), structure=near, iterations=2)
                result[name] = bool((touch & grown).any())

    _draw(free, reach_main, comps, bundles, result, box, out_png)
    return result


def _draw(free, reach, comps, bundles, result, box, path):
    x0, y0, z0, nx, ny, nz = box
    s = 4
    img = np.full((nz, nx, 3), 245, dtype=np.uint8)
    img[free.any(axis=1)[::-1]] = (205, 210, 220)
    img[reach.any(axis=1)[::-1]] = (120, 190, 120)
    im = Image.fromarray(img).resize((nx * s, nz * s), Image.NEAREST)
    d = ImageDraw.Draw(im)
    for name in bundles:
        bb = comps[name].bounding_box()
        col = (40, 120, 40) if result[name] else (200, 30, 30)
        d.rectangle([(bb[0] - x0) * s, (z0 + nz - bb[5]) * s, (bb[3] - x0) * s, (z0 + nz - bb[2]) * s],
                    outline=col, width=3)
        d.text(((bb[0] - x0) * s + 4, (z0 + nz - bb[5]) * s + 4),
               name + ("" if result[name] else "  NOT REACHED"), fill=col)
    d.text((10, 10), "Wire paths seen from the side (muzzle left). Green = air the main wire "
           "bundle can reach from the Pico. Boxes = boards (green reached, red not).", fill=(20, 20, 20))
    im.save(path)
