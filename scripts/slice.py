"""Slices the source meshes in meshes/ into the contour files in public/shapes/.

Run: pip install trimesh shapely scipy networkx contourpy numpy && python scripts/slice.py
Every shape has LEVELS x STRANDS closed loops of POINTS points, so any shape can turn into any other.
"""
import hashlib
import json
from functools import partial
from multiprocessing import Pool, cpu_count
from pathlib import Path
import numpy as np
import trimesh
import contourpy
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import distance_transform_edt, gaussian_filter, grey_closing, map_coordinates
from scipy.spatial import cKDTree
from shapely import MultiLineString, contains_xy, line_merge, prepare, set_precision, unary_union
from shapely.geometry import Polygon

ROOT = Path(__file__).parent.parent
OUT = ROOT / 'public/shapes'
LEVELS, STRANDS, POINTS = 100, 4, 160  # the page numbers points with 16 bits, so keep the product under 65,536
ANY = (-9, 9)


def load(name, parts):
    scene = trimesh.load(ROOT / 'meshes' / name)
    found = []
    for node in scene.graph.nodes_geometry:
        clip = next((c for p, c in parts.items() if p in node), None)
        if clip:
            T, g = scene.graph[node]
            m = scene.geometry[g].copy()
            m.apply_transform(T)
            m.metadata['right_edge'] = 'right' in node and 'marginal' in node
            m.metadata['chamber'] = 'ventricle' in node or 'atrium' in node
            found.append((m, clip))
    return found


def close(seg):
    """Filled outlines of one part. Some surfaces have openings, so widen the join until the area stops growing."""
    lines = MultiLineString([s[:, [0, 2]] for s in seg]).simplify(0)
    lines = line_merge(set_precision(lines, 1e-6)).simplify(1e-4)
    tries = []
    for r in (0.0008, 0.002, 0.004, 0.007):
        blob = lines.buffer(r, quad_segs=3)
        tries.append(unary_union([Polygon(p.exterior) for p in getattr(blob, 'geoms', [blob])]).buffer(-r * 0.95))
    return next(t for t in tries if t.area >= 0.8 * tries[-1].area)


CELL = 0.0008  # metres


def fill_level(meshes, xs, zs, inflate, y):
    """Which cells of the grid are inside the parts at height y."""
    shapes = []
    for m, (low, high) in meshes:
        if low <= y <= high:
            seg = trimesh.intersections.mesh_plane(m, [0, 1, 0], [0, y, 0])
            if len(seg):
                part = close(seg)
                # Heart chambers have wide open mouths where the valves sit. Seal those across.
                if m.metadata.get('chamber') and part.area < 0.7 * part.convex_hull.area:
                    part = part.convex_hull
                shapes.append(part.buffer(inflate))
    if not shapes:
        return np.zeros((len(zs), len(xs)), 'f4')
    joined = unary_union(shapes)
    prepare(joined)
    return contains_xy(joined, *np.meshgrid(xs, zs)).astype('f4')


def solid(meshes, details=(), carve=None):
    """One smooth solid from many overlapping parts. `details` are thin vessels, thickened to show on the surface."""
    low = np.min([[m.bounds[0][0], max(m.bounds[0][1], c[0]), m.bounds[0][2]] for m, c in meshes], axis=0) - 0.006
    high = np.max([[m.bounds[1][0], min(m.bounds[1][1], c[1]), m.bounds[1][2]] for m, c in meshes], axis=0) + 0.006
    xs, ys, zs = (np.arange(l, h, CELL) for l, h in zip(low, high))
    with Pool(max(1, cpu_count() - 2)) as pool:
        volume = np.array(pool.map(partial(fill_level, meshes, xs, zs, 0), ys, chunksize=8))
        # Torn mesh edges leave a few slices empty. Fill any gap that has solid just above and below it.
        volume = gaussian_filter(grey_closing(volume, (13, 1, 1)), 1.7)
        if details:
            raised = np.array(pool.map(partial(fill_level, details, xs, zs, 0.0017), ys, chunksize=8))
            volume = np.maximum(volume, gaussian_filter(raised, 1.5))
    if carve:
        volume = carve(volume, xs, ys, zs)
    used = np.flatnonzero((volume > 0.5).sum((1, 2)) > 25)
    levels = []
    for y in np.linspace(ys[used[-1]], ys[used[0]], LEVELS):
        i = np.interp(y, ys, np.arange(len(ys)))
        k = min(int(i), len(ys) - 2)
        gen = contourpy.contour_generator(xs, zs, volume[k] * (1 - i + k) + volume[k + 1] * (i - k))
        whole = unary_union([Polygon(l).buffer(0) for l in gen.lines(0.5) if len(l) > 3])
        polys = sorted(getattr(whole, 'geoms', [whole]), key=lambda p: -p.area)
        polys = [p for p in polys if p.area > 1.5e-5][:STRANDS] or polys[:1]
        levels.append([np.insert(resample(p.exterior.coords, 0.7), 1, y, axis=1) for p in sorted(polys, key=lambda p: p.centroid.x)])
    return np.array([l[s * len(l) // STRANDS] for l in levels for s in range(STRANDS)])


def resample(ring, smooth=1.2, inner=1):
    """POINTS even steps, always the same direction and starting side, so loops do not twist as they change.

    `inner` below 1 spends fewer points near x = 0, where two halves face each other and nobody looks."""
    p = np.asarray(ring)[:-1]
    area = np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
    if area < 0:
        p = p[::-1]
    p = np.roll(p, -np.argmax(p[:, 0]), axis=0)
    q = np.vstack([p, p[:1]])
    hidden = np.abs(q[:-1, 0] + q[1:, 0]) / 2 < 0.07
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1) * np.where(hidden, inner, 1))]
    t = np.linspace(0, d[-1], POINTS, endpoint=False)
    r = np.c_[np.interp(t, d, q[:, 0]), np.interp(t, d, q[:, 1])]
    k = np.exp(-0.5 * (np.arange(-4, 5) / smooth) ** 2)
    k /= k.sum()
    return np.stack([np.convolve(np.r_[c[-4:], c, c[:4]], k, 'valid') for c in r.T], axis=1)


def mammogram():
    """The two standard views of a mammogram, back to back: MLO (from the side, at an angle) in front and CC (from above) behind.

    Each strand is one part: breast, glandular tissue, chest muscle, film edge.
    """
    wall = -0.72
    film = Polygon([(wall, -1), (0.72, -1), (0.72, 1), (wall, 1)])
    gx, gy = np.meshgrid(np.linspace(wall, 0.72, 300), np.linspace(-1, 1, 400))

    def outlines(shape):
        return [ring for p in getattr(shape, 'geoms', [shape]) if p.area > 0.002 for ring in (p.exterior, *p.interiors)]

    def view(breast, muscle, lumps):
        field = np.zeros_like(gx)
        for cx, cy, sx, sy, h in lumps:
            field += h * np.exp(-((gx - cx) / sx) ** 2 - ((gy - cy) / sy) ** 2)
        field += 0.08 * np.sin(gx * 23 + gy * 9) * np.sin(gy * 19 - gx * 7) * np.clip(field, 0, 1)
        gen = contourpy.contour_generator(gx, gy, field)
        above = lambda h: unary_union([Polygon(l).buffer(0) for l in gen.lines(h) if len(l) > 12])
        gland = above(0.32).intersection(breast.difference(muscle.buffer(0.03)))
        fat = breast.difference(unary_union([muscle, gland]))
        parts = [
            [o for d in np.arange(0, 0.4, 0.021) for o in outlines(fat.buffer(-d))],
            [o for h in np.linspace(0.32, field.max() * 0.96, 24) for o in outlines(above(h).intersection(gland))],
            [o for d in np.arange(0, 0.3, 0.015) for o in outlines(muscle.buffer(-d))],
            [film.exterior],
        ]
        print('mammogram loops', [len(p) for p in parts])
        assert max(map(len, parts)) <= LEVELS
        parts = [[resample(o.coords, 0.8) for o in p] for p in parts]
        flat = np.array([p[i * len(p) // LEVELS] for i in range(LEVELS) for p in parts])
        return np.stack([flat[..., 0], flat[..., 1], np.zeros(flat.shape[:2])], axis=2)

    y = np.linspace(-0.86, 0.92, 200)
    t = np.clip((y + 0.14) / 0.74, -1, 1)
    curve = 1.12 * np.clip(1 - np.abs(t) ** 2.3, 0, 1) ** 0.62
    curve = np.maximum(curve, np.interp(y, [-0.1, 0.92], [0.95, 0.5]) * (y > -0.1))
    breast = Polygon([(wall, y[0]), *zip(wall + curve, y), (wall, y[-1])]).buffer(0.12).buffer(-0.24).buffer(0.12).intersection(film)
    bend = np.linspace(0, 1, 40)
    muscle = Polygon([(wall, 0.92), *zip(wall + 0.5 * (1 - bend) ** 0.8, 0.92 - 1.12 * bend)]).intersection(breast)
    mlo = view(breast, muscle, ((-0.2, -0.12, 0.24, 0.2, 1), (0.02, -0.02, 0.17, 0.11, 0.6), (-0.02, -0.28, 0.17, 0.1, 0.55),
                                (-0.36, 0.1, 0.13, 0.16, 0.45), (-0.38, -0.36, 0.14, 0.12, 0.5), (-0.1, 0.16, 0.12, 0.1, 0.4)))

    # From above the breast is an even half circle, and only a sliver of muscle shows at the chest wall.
    a = np.linspace(-np.pi / 2, np.pi / 2, 160)
    breast = Polygon([(wall + 1.08 * np.cos(v) ** 0.85, 0.84 * np.sin(v)) for v in a]).buffer(0)
    muscle = Polygon([(wall, 0.42), *[(wall + 0.13 * np.cos(v), 0.42 * np.sin(v)) for v in a[::-1]], (wall, -0.42)]).buffer(0)
    cc = view(breast, muscle, ((-0.16, 0.06, 0.24, 0.26, 1), (0.06, 0.16, 0.15, 0.12, 0.6), (0.07, -0.06, 0.16, 0.11, 0.6),
                               (-0.3, 0.32, 0.17, 0.13, 0.55), (-0.32, -0.24, 0.17, 0.14, 0.5)))
    cc[..., 0] *= -1  # it is seen from behind
    return mlo, (0, 0, 0), cc


ANGLES = np.linspace(0, 2 * np.pi, POINTS, endpoint=False)


def spread(loops):
    """Fills every slot. Extra slots repeat a loop, so they sit exactly on top of it."""
    n = LEVELS * STRANDS
    assert len(loops) <= n
    return np.array([loops[i * len(loops) // n] for i in range(n)])


def ring(x, y, z, rx, rz=None):
    return np.c_[x + rx * np.cos(ANGLES), np.full(POINTS, y), z + (rz or rx) * np.sin(ANGLES)]


def docking():
    """A folded protein with a pocket in its surface. A drug starts outside the pocket, then slides in."""
    rng = np.random.default_rng(3)
    xs, zs = np.linspace(-1.1, 1.3, 300), np.linspace(-0.9, 1.6, 300)
    x, z = np.meshgrid(xs, zs)
    balls = []
    for p in rng.uniform(-1, 1, (60000, 3)) * [0.84, 0.74, 0.66]:  # atoms packed into a rounded, uneven body
        reach = np.linalg.norm(p / [0.84, 0.74, 0.66]) + 0.13 * np.sin(p[0] * 6 + 1) * np.sin(p[1] * 6) + 0.1 * np.sin(p[2] * 7 + p[0] * 4)
        if reach < 0.92 and all(np.linalg.norm(p - q) > 0.165 for q in balls):
            balls.append(p)
    balls = np.array(balls)
    pocket = np.array([0.1, 0.04, 0.6])
    # A ring of six atoms with a short tail, like many real drugs.
    drug = [pocket + [0.1 * np.cos(a) - 0.09, 0.1 * np.sin(a), 0.02 * np.sin(2 * a)] for a in np.arange(6) * np.pi / 3]
    drug += [pocket + p for p in ([0.11, 0.01, 0.02], [0.19, -0.06, 0.03], [0.28, -0.02, 0.05], [-0.14, 0.19, 0])]
    apart = np.array([0.34, 0.1, 0.72])

    def largest(field, count):
        lines = [l for l in contourpy.contour_generator(xs, zs, field).lines(0) if len(l) > 8]
        lines = sorted(lines, key=lambda l: -Polygon(l).area)[:count]
        return [resample(l, 0.6) for l in lines if Polygon(l).area > 0.004]

    before, after = [], []
    for y in np.linspace(0.8, -0.8, LEVELS):
        bumps = sum(np.exp(-((x - p[0]) ** 2 + (y - p[1]) ** 2 + (z - p[2]) ** 2) / 0.105 ** 2) for p in balls if abs(y - p[1]) < 0.26) - 0.5
        hole = np.sqrt(((x - pocket[0]) / 0.38) ** 2 + ((y - pocket[1]) / 0.27) ** 2 + ((z - pocket[2]) / 0.32) ** 2) - 1
        ligand = sum(np.exp(-((x - p[0]) ** 2 + (y - p[1]) ** 2 + (z - p[2]) ** 2) / 0.06 ** 2) for p in drug) - 0.5
        found = [(l, 1) for l in largest(ligand, 1)]
        found = [(l, 0) for l in largest(np.minimum(bumps, hole), STRANDS - len(found))] + found
        if not found:
            continue
        for i in range(STRANDS):
            loop, moves = found[i * len(found) // STRANDS]
            loop = np.insert(loop, 1, y, axis=1)
            before.append(loop + apart * moves)
            after.append(loop)
    return spread(before), pocket, spread(after)


def tissue():
    """A piece of heart tissue, then the same cells taken apart by type. Strands: muscle, vessel lining, connective tissue, immune cells."""
    def muscle():  # a brick-like cell, banded like real heart muscle
        for h in np.linspace(-1, 1, 25):
            s = 0.23 * (1 - 0.4 * abs(h) ** 9) * (1 + 0.03 * np.cos(h * 25))
            box = Polygon([(-s, -s * 0.85), (s, -s * 0.85), (s, s * 0.85), (-s, s * 0.85)]).buffer(-s * 0.45).buffer(s * 0.45)
            yield np.insert(resample(box.exterior.coords), 1, h * 0.52, axis=1)

    def vessel():  # an open tube, slightly bent, bulging where each lining cell sits
        for h in np.linspace(-1, 1, 50):
            yield ring(0.05 * np.sin(h * 2.4), h * 0.8, 0.04 * np.cos(h * 2), 0.2 + 0.014 * np.cos(h * 15))

    def connective(turn):  # a long thin cell with a twist, thickest in the middle
        for h in np.linspace(-1, 1, 25):
            edge = (0.025 + 0.17 * (1 - abs(h)) ** 1.3) * (1 + 0.45 * np.cos(3 * (ANGLES - turn - h * 0.8)))
            yield np.c_[edge * np.cos(ANGLES), np.full(POINTS, h * 0.46), edge * np.sin(ANGLES)]

    def immune(size):
        for h in np.cos((np.arange(10) + 0.5) * np.pi / 10):
            yield ring(0, size * h, 0, size * np.sqrt(1 - h * h))

    corners = [(-1, 1), (1, 1), (-1, -1), (1, -1)]
    # Each cell: its loops, where it sits in the tissue, and where it goes once sorted.
    muscles = [(muscle(), (0.33 * i, 0.3 * i * j, 0.33 * j), (-0.6 + 0.27 * i, 0.5 + 0.05 * i * j, 0.25 * j)) for i, j in corners]
    vessels = [(vessel(), (0, 0, 0), (0.62, 0.26, 0))]
    fibres = [(connective(k), (x, y, z), (-0.6 + 0.24 * i, -0.62 + 0.06 * i * j, 0.22 * j))
              for k, ((i, j), (x, y, z)) in enumerate(zip(corners, [(-0.72, 0.45, 0), (0.72, -0.45, 0.1), (0.05, 0.5, 0.68), (0, -0.4, -0.7)]))]
    balls = [(immune(s), spot, sorted_) for s, spot, sorted_ in (
        (0.15, (0.74, 0.35, 0.05), (0.24, -0.86, 0.2)), (0.13, (-0.74, -0.32, 0.1), (0.56, -0.92, 0.3)), (0.16, (0.0, -0.32, 0.7), (0.9, -0.84, 0.15)),
        (0.13, (0.02, 0.35, -0.72), (0.42, -0.72, -0.2)), (0.14, (0.0, 0.98, 0.0), (0.76, -0.74, -0.2)))]
    states = [[], []]
    for kind in (muscles, vessels, fibres, balls):
        made = [(list(cell), *places) for cell, *places in kind]
        for state, k in zip(states, (1, 2)):
            state.append([loop + cell[k] for cell in made for loop in cell[0]])
    a, b = (np.array([part[i * len(part) // LEVELS] for i in range(LEVELS) for part in state]) for state in states)
    return a, (0, 0, 0), b


THERE_AND_BACK = np.r_[np.linspace(0, 1, POINTS // 2), np.linspace(1, 0, POINTS // 2)]


def messages():
    """100 messages leave a sender for 100 members. First as planned, then as it was: 64 stop at the email failure, drawn as a wall."""
    turn = np.pi * (3 - np.sqrt(5))
    planned, actual = [], []

    def add(a, b):
        planned.append(a)
        actual.append(b)

    for h in np.linspace(0, 1, 36):  # the sender
        loop = ring(0, 0.34 * h, 0, 0.17 * np.sqrt(1 - h ** 3) + 0.012)
        add(loop, loop)
    for h in np.linspace(0, 1, 44):  # the wall rises only in the second state
        add(ring(0, 0, 0, 0.5), ring(0, 0.8 * h, 0, 0.5))
    for r in np.linspace(0.62, 1.36, 20):  # the ground
        add(ring(0, 0, 0, r), ring(0, 0, 0, r))
    for i in range(100):
        a, reach = i * turn, 0.72 + 0.6 * np.sqrt((i + 0.5) / 100)
        lands = (i * 36) // 100 != ((i + 1) * 36) // 100
        path = lambda end: (lambda u: np.c_[np.cos(a) * reach * u, 0.1 + 3.4 * u * (1 - u) * (1.45 - 0.45 * reach), np.sin(a) * reach * u])(THERE_AND_BACK * end)
        add(path(1), path(1 if lands else 0.5 / reach))
        for h, r in ((0, 0.055), (0.05, 0.045)):  # a member, who shrinks if nothing arrives
            here = np.cos(a) * reach, np.sin(a) * reach
            add(ring(here[0], h, here[1], r), ring(here[0], h, here[1], r) if lands else ring(here[0], 0, here[1], r * 0.35))
    return spread(planned), (0, 0.55, 0), spread(actual)


def conversation():
    """An open laptop. Messages from a client and a coach lift off its screen. Strands: laptop, client, coach, keys."""
    def pill(x0, z0, x1, z1, r):
        return Polygon([(x0 + r, z0 + r), (x1 - r, z0 + r), (x1 - r, z1 - r), (x0 + r, z1 - r)]).buffer(r)

    at = lambda shape, y: np.insert(resample(shape.exterior.coords, 0.5), 1, y, axis=1)
    lean = np.radians(20)

    def up(shape, out):
        """Stands a flat outline on the screen, which leans back from the hinge at z = 0. `out` is towards the reader."""
        flat = at(shape, 0)
        return np.stack([flat[..., 0], -flat[..., 2] * np.cos(lean) + out * np.sin(lean), flat[..., 2] * np.sin(lean) + out * np.cos(lean)], axis=-1)

    deck, lid = pill(-1.3, 0.04, 1.3, 1.62, 0.1), pill(-1.3, -1.7, 1.3, -0.03, 0.1)
    body = [at(deck.buffer(-0.03 * abs(h) ** 3), -0.05 + 0.05 * h) for h in np.linspace(-1, 1, 9)]
    body += [up(lid.buffer(-0.02 * abs(h) ** 3), -0.03 + 0.03 * h) for h in np.linspace(-1, 1, 7)]
    body += [up(lid.buffer(-d), 0.002) for d in (0.055, 0.067)]
    # Keys in staggered rows, and the row with the space bar.
    keys = []
    for row, shift in enumerate((0, 0.03, 0.06, 0.1)):
        edges = [-1.14, *(-1.14 + 0.205 * np.arange(1, 11) + shift), 1.14]
        keys += [at(pill(l + 0.014, 0.2 + 0.16 * row, r - 0.014, 0.335 + 0.16 * row, 0.025), 0.012) for l, r in zip(edges, edges[1:])]
    edges = [-1.14, -0.9, -0.66, 0.66, 0.9, 1.14]
    keys += [at(pill(l + 0.014, 0.84, r - 0.014, 0.975, 0.025), 0.012) for l, r in zip(edges, edges[1:])]
    body += [at(pill(-0.42, 1.08, 0.42, 1.52, 0.05).buffer(-d), 0.004) for d in (0, 0.012)]  # trackpad
    # On the screen: the camera, a list of clients with the first one open, and the box to type in.
    body += [up(pill(-0.012, -1.684, 0.012, -1.66, 0.0115), 0.006)]
    body += [up(pill(-1.17, -1.56, -0.56, -0.17, 0.05), 0.004), up(pill(-1.13, -1.51, -0.6, -1.25, 0.05), 0.006)]
    for k in range(4):
        z = -1.38 + 0.33 * k
        body += [up(pill(-1.09, z - 0.08, -0.93, z + 0.08, 0.078).buffer(-d), 0.01) for d in (0, 0.02, 0.04)]
        body += [up(pill(-0.88, z - 0.045 + 0.06 * j, -0.65 - 0.07 * j, z - 0.02 + 0.06 * j, 0.012), 0.01) for j in range(2)]
    body += [up(pill(-0.47, -0.29, 1.17, -0.17, 0.058).buffer(-d), 0.004) for d in (0, 0.012)]
    low, high = {-1: [], 1: []}, {-1: [], 1: []}
    top = -1.56
    for side, width, rows in ((-1, 0.86, 2), (1, 0.95, 2), (-1, 0.6, 1), (1, 0.8, 2)):
        deep = 0.1 + 0.075 * rows
        edge = 0.35 + side * 0.76
        x0, x1 = sorted((edge, edge - side * width))
        bubble = unary_union([pill(x0, top, x1, top + deep, 0.075),
                              Polygon([(edge - side * 0.16, top + deep - 0.05), (edge + side * 0.045, top + deep + 0.035), (edge - side * 0.01, top + deep - 0.12)])])
        bubble = bubble.buffer(-0.01).buffer(0.01)
        for h in np.linspace(0, 1, 13):
            shape = bubble.buffer(-0.035 * h ** 4)
            low[side].append(up(shape, 0.006 + 0.02 * h))
            high[side].append(up(shape, 0.03 + 0.2 * h))
        for row in range(rows):
            end = x1 - 0.08 - (0.22 * width if row == rows - 1 else 0)
            line = pill(x0 + 0.08, top + 0.075 + 0.075 * row, end, top + 0.1 + 0.075 * row, 0.012)
            low[side].append(up(line, 0.03))
            high[side].append(up(line, 0.235))
        top += deep + 0.075
    states = [[body, s[-1], s[1], keys] for s in (low, high)]
    assert max(len(p) for p in states[0]) <= LEVELS // 2  # small screens draw every other level
    a, b = (np.array([p[i * len(p) // LEVELS] for i in range(LEVELS) for p in parts]) for parts in states)
    return a, (0, 0, 0), b


def brain():
    """A drawn brain, not a scan: two folded halves, the cerebellum, and the stem. x is across, y is up, z is forward."""
    xs, ys, zs = np.arange(-0.85, 0.85, 0.011), np.arange(-0.95, 0.8, 0.011), np.arange(-1.15, 1.1, 0.011)
    y, z, x = np.meshgrid(ys, zs, xs, indexing='ij')
    side = np.abs(x)

    def ball(centre, r):
        d = np.sqrt(sum(((a - c) / s) ** 2 for a, c, s in zip((side, y, z), centre, r)))
        return (1 - d) * min(r)

    # Winding folds. Sharpening and smoothing noise over and over leaves long ridges of even width, like a maze.
    maze = np.random.default_rng(8).normal(size=x.shape)
    for _ in range(14):
        maze = gaussian_filter(maze, (3.6, 2.6, 2.6)) - gaussian_filter(maze, (5.8, 4.2, 4.2))
        maze = np.tanh(2.2 * maze / maze.std())
    # Each fold runs straight in from the surface, so the pattern is read off one shell around each half.
    out = np.stack([y - 0.05, z, side - 0.25])
    out /= np.sqrt((out[0] / 0.55) ** 2 + (out[1] / 0.95) ** 2 + (out[2] / 0.4) ** 2) + 1e-6
    where = [(out[0] + 0.05 - ys[0]) / 0.011, (out[1] - zs[0]) / 0.011, (np.sign(x) * (out[2] + 0.25) - xs[0]) / 0.011]
    folds = np.clip((0.15 - map_coordinates(maze, where, order=1, mode='nearest')) / 0.9, 0, 1) ** 1.3
    folds *= np.clip((0.74 - y) / 0.3, 0.25, 1)  # shallower on top, where level lines would turn them into steps
    halves = np.maximum(ball((0.3, 0.12, 0), (0.4, 0.58, 0.98)), ball((0.3, 0.0, -0.5), (0.34, 0.42, 0.52)))
    halves = np.minimum(halves, y + 0.3 + 0.12 * z)
    temple = ball((0.44, -0.3, 0.12), (0.24, 0.23, 0.56))
    halves = np.minimum(np.maximum(halves, temple), 0.5 * (side - 0.018)) - 0.075 * folds
    cleft = np.abs(y + 0.13 - 0.28 * (0.45 - z)) + 9 * np.clip(np.abs(z - 0.2) - 0.42, 0, None)
    halves -= 0.09 * np.exp(-((cleft / 0.035) ** 2)) * (side > 0.4)
    small = ball((0.16, -0.47, -0.58), (0.37, 0.24, 0.32)) - 0.022 * (1 + np.sin(y * 90))
    stem = np.minimum(0.125 + 0.05 * np.clip(y + 0.55, -0.4, 0.3) - np.hypot(x, z + 0.2 - 0.2 * (y + 0.5)), np.minimum(y + 0.92, -0.2 - y))
    volume = gaussian_filter(np.maximum(np.maximum(halves, small), stem), 0.8)

    used = np.flatnonzero((volume > 0).sum((1, 2)) > 25)
    loops = []
    for level in np.linspace(ys[used[-1]], ys[used[0]], LEVELS):
        k = int(np.argmin(np.abs(ys - level)))
        found = [Polygon(l).buffer(0) for l in contourpy.contour_generator(xs, zs, volume[k]).lines(0) if len(l) > 8]
        polys = [p for f in found for p in getattr(f, 'geoms', [f])]
        polys = sorted(polys, key=lambda p: -p.area)
        polys = [p for p in polys if p.area > 0.012][:STRANDS] or polys[:1]
        rings = [np.insert(resample(p.exterior.coords, 0.7, 0.3), 1, level, axis=1) for p in sorted(polys, key=lambda p: p.centroid.x)]
        loops += [rings[s * len(rings) // STRANDS] for s in range(STRANDS)]
    return np.array(loops), (0.6, 0.2, 0.6)


CARINA = np.array([-0.001, 0.522, -0.086])  # where the windpipe splits
WINDPIPE_TOP = np.array([-0.001, 0.655, -0.07])


def windpipe():
    """The lung model has no windpipe, so this adds one that joins its two main bronchi."""
    tube = lambda a, b, r: (trimesh.creation.cylinder(radius=r, segment=[a, b], sections=32), ANY)
    # Rings of cartilage every 11 mm.
    rings = [tube(p - [0, 0.0028, 0], p + [0, 0.0028, 0], 0.0128) for p in np.linspace(WINDPIPE_TOP, CARINA, 13)[:-1]]
    return [tube(WINDPIPE_TOP, CARINA, 0.0102), *rings, tube(CARINA + [0, 0.006, 0], [-0.045, 0.484, -0.085], 0.0078), tube(CARINA + [0, 0.006, 0], [0.045, 0.487, -0.087], 0.0074)]


def lobe(node):
    """Which of the five lobes a piece of lung belongs to."""
    if 'right' in node:
        return 'right lower' if 'basal' in node or 'superior' in node else 'right middle' if 'lateral' in node or 'medial' in node else 'right upper'
    return 'left lower' if 'basal' in node or 'left_superior' in node else 'left upper'


def fissures(volume, xs, ys, zs):
    """Cuts shallow grooves where two lobes of the same lung meet. The lobes come from the lung model."""
    scene, lobes = trimesh.load(ROOT / 'meshes/3d-vh-f-lung.glb'), {}
    for node in scene.graph.nodes_geometry:
        if 'bronchopulmonary' in node:
            T, g = scene.graph[node]
            piece = scene.geometry[g].copy().apply_transform(T)
            lobes.setdefault(lobe(node), []).append(trimesh.sample.sample_surface(piece, 6000, seed=1)[0])
    step = 3
    coarse = volume[::step, ::step, ::step] > 0.5
    inside = np.argwhere(coarse)
    depth = distance_transform_edt(coarse)[coarse] * step * CELL
    skin = depth < 0.012
    where = np.c_[xs[::step][inside[skin, 2]], ys[::step][inside[skin, 0]], zs[::step][inside[skin, 1]]]
    gap = np.full(len(where), 1.0)
    for side, sign in (('right', -1), ('left', 1)):
        here = where[:, 0] * sign > 0.014
        near = np.sort([cKDTree(np.concatenate(v)).query(where[here])[0] for k, v in lobes.items() if side in k], axis=0)
        gap[here] = near[1] - near[0]
    cut = np.zeros(coarse.shape, 'f4')
    cut[tuple(inside[skin].T)] = np.exp(-((gap / 0.0028) ** 2)) * np.clip((0.0062 - depth[skin]) / 0.003, 0, 1)
    cut[tuple(inside[skin].T)] *= np.clip((where[:, 1] - 0.4) / 0.025, 0, 1)  # the thin lower edge stays whole
    fine = np.empty_like(volume)
    j, k = np.meshgrid(np.arange(volume.shape[1]) / step, np.arange(volume.shape[2]) / step, indexing='ij')
    for i in range(len(volume)):
        fine[i] = map_coordinates(cut, [np.full(j.shape, i / step), j, k], order=1, mode='nearest')
    return np.clip(volume - 1.3 * fine, 0, 1)


def airways(count=8, steps=48):
    """Paths of air: from outside, down the windpipe, along each real bronchus and on into the lung."""
    rng = np.random.default_rng(2)
    scene = trimesh.load(ROOT / 'meshes/3d-vh-f-lung.glb')
    lobes, tips = {-1: [], 1: []}, []
    for node in scene.graph.nodes_geometry:
        if 'bronch' in node and 'pulmonary' not in node and 'cartilage' not in node:
            T, g = scene.graph[node]
            v = scene.geometry[g].copy().apply_transform(T).vertices
            side = int(np.sign(v[:, 0].mean()))
            if 'lobar' in node:
                lobes[side].append(v.mean(0))
            else:
                tips.append((side, v.mean(0), v[np.argmax(np.linalg.norm(v - CARINA, axis=1))]))
    paths = []
    for side, middle, tip in tips:
        lobe = min(lobes[side], key=lambda p: np.linalg.norm(p - middle))
        for _ in range(count):
            out = tip + (tip - lobe) * rng.uniform(0.1, 0.4) + rng.normal(0, 0.008, 3)
            swirl = rng.normal(0, 0.0045, 3)
            above = WINDPIPE_TOP + [rng.normal(0, 0.024), rng.uniform(0.018, 0.038), rng.normal(0, 0.014)]
            knots = np.array([above, WINDPIPE_TOP + swirl, (WINDPIPE_TOP + CARINA) / 2 + swirl, CARINA + swirl + [side * 0.004, 0, 0],
                              lobe + swirl, middle + swirl, tip + swirl, out])
            d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(knots, axis=0), axis=1))]
            paths.append(PchipInterpolator(d / d[-1], knots)(np.linspace(0, 1, steps)))
    return np.array(paths)


def save(name, shape, radius, size, tilt, yaw=0.0, across=False, on_surface=True, stretch=(1, 1, 1), flat=False, rest=1):
    """Centres and scales a shape, writes its points, and returns what the page needs to light and turn it.

    A shape is (loops, heat centre) or (loops, heat centre, the same loops in a second state). `rest` is the state it settles in.
    """
    pts, heat, *second = shape
    states = [pts, *second]
    both = np.concatenate(states)
    assert all(p.shape == (LEVELS * STRANDS, POINTS, 3) for p in states)
    low, high = both.min((0, 1)), both.max((0, 1))
    mid, scale = (low + high) / 2, size / (high - low)[0 if across else 1]
    states = [(p - mid) * scale for p in states]
    assert np.abs(states).max() < 2
    for p, suffix in zip(states, ('', '-2')):
        (OUT / f'{name}{suffix}.bin').write_bytes((p * 16383).astype('<i2').tobytes())
    heat = (np.array(heat) - mid) * scale
    if on_surface:
        points = states[-1].reshape(-1, 3)
        heat = points[np.argmin(np.linalg.norm(points - heat, axis=1))]
    print(name, 'extent', ((high - low) * scale).round(2))
    more = {'second': f'{name}-2', 'rest': rest} if second else {}
    return {'file': name, 'heat': heat.round(3).tolist(), 'radius': radius, 'stretch': stretch, 'tilt': tilt, 'yaw': yaw, 'flat': flat, **more}


def main():
    heart = load('3d-vh-f-heart.glb', {'ventricle': ANY, 'atrium': ANY, 'septum': ANY})
    vessels = '3d-vh-f-blood-vasculature.glb'
    heart += load(vessels, {
        'ascending_aorta': ANY, 'aortic_arch': ANY, 'descending_aorta_a': (0.485, 9),
        'pulmonary_trunk': ANY, 'pulmonary_artery': ANY, 'superior_vena_cava': ANY, 'inferior_vena_cava_a': (0.415, 9),
        'brachiocephalic_artery_a': ANY, 'left_subclavian_artery_a': ANY, 'left_common_carotid_artery_a': ANY,
    })
    coronaries = load(vessels, {
        'left_anterior_descending': ANY, 'right_coronary': ANY, 'diagonal_branch': ANY, 'left_circumflex': ANY,
        'marginal': ANY, 'posterior_descending': ANY, 'left_coronary': ANY,
    })
    # This heart lies nearly flat in the body. Tipping it brings the apex down to the familiar pose.
    tip = trimesh.transformations.rotation_matrix(np.radians(-24), [0, 0, 1], [0.03, 0.45, 0])
    # The right marginal branch runs along the level lines, which would draw it as a ragged edge.
    coronaries = [(m, c) for m, c in coronaries if not m.metadata['right_edge']]
    for m, _ in heart + coronaries:
        m.apply_transform(tip)
    node = (tip @ [-0.03, 0.474, -0.03, 1])[:3]  # sinoatrial node: where the superior vena cava meets the right atrium

    lungs = load('3d-vh-f-lung.glb', {'bronchopulmonary': ANY, 'hilum': ANY})
    # Each lung is a set of open patches that only close when joined.
    lungs = [(trimesh.util.concatenate([m for m, _ in lungs if (m.centroid[0] > 0) == left]), ANY) for left in (False, True)]

    empty = solid(lungs + windpipe(), carve=fissures)
    middle = np.array([-0.005, 0.48, -0.08])

    def inhale(p):
        full = (p - middle) * [1.13, 1.0, 1.24] + middle
        full[..., 1] -= 0.2 * np.clip(0.59 - p[..., 1], 0, None)  # the diaphragm drops
        # The windpipe stays put, and the lungs move more the further out they are.
        moves = np.clip((np.abs(p[..., :1]) - 0.013) / 0.02, 0, 1)
        return p + (full - p) * moves

    full = inhale(empty)
    chest = save('chest-x-rays', (empty, (0.085, 0.43, 0), full), 0.55, 2.05, 8, -0.1)
    air = airways()
    # The same centring as the lungs, so the air stays inside them. Air moves with the lung only below the windpipe.
    both = np.concatenate([empty, full])
    low, high = both.min((0, 1)), both.max((0, 1))
    scale = 2.05 / (high - low)[1]
    moved = air + inhale(air) - air
    states = np.array([(p - (low + high) / 2) * scale for p in (air, moved)])
    assert np.abs(states).max() < 2
    (OUT / 'air.bin').write_bytes((states * 16383).astype('<i2').tobytes())
    print('air', states.shape, states.max((0, 1, 2)).round(2))
    single = {k: v for k, v in chest.items() if k not in ('second', 'rest')}
    chest |= {'breathes': True, 'tint': 0.6}
    meta = {
        'ecg': {**save('ecg', (solid(heart, coronaries), node), 0.4, 2.15, 13, 0.12), 'tint': 0.45},
        'breast-imaging': {**save('breast-imaging', mammogram(), 1, 2.05, 0, -0.25, on_surface=False, flat=True, rest=0), 'parts': 0, 'faces': True},
        'chest-x-rays': chest,
        'synthetic-x-rays': {**single, 'yaw': 0.0, 'dotted': True, 'rest': 0.5},
        'protein-docking': {**save('protein-docking', docking(), 0.5, 2.0, 14, -0.35, on_surface=False), 'tint': 0.5},
        'heart-cells': {**save('heart-cells', tissue(), 1, 2.1, 16, -0.2, on_surface=False), 'parts': 0},
        'outreach': save('outreach', messages(), 0.62, 2.55, 24, 0.0, across=True, on_surface=False, flat=True),
        'brain': {**save('brain', brain(), 0.45, 1.72, 10, -1.0), 'tint': 0.6, 'spots': [[0.5, 0.35, 0.85], [0.75, -0.3, 0.1], [0.68, 0.4, -0.62]]},
        'coaching-app': {**save('coaching-app', conversation(), 1, 1.78, 20, 0.36, across=True, on_surface=False), 'parts': 1},
    }
    # Changes with the drawings, so browsers never pair a saved old drawing with new text.
    version = hashlib.sha1(b''.join(p.read_bytes() for p in sorted(OUT.glob('*.bin')))).hexdigest()[:8]
    (ROOT / 'src/shapes.json').write_text(json.dumps({'version': version, 'levels': LEVELS, 'strands': STRANDS, 'points': POINTS, 'shapes': meta}, indent=2) + '\n')


if __name__ == '__main__':
    main()
