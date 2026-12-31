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
from scipy.ndimage import distance_transform_edt, gaussian_filter, gaussian_filter1d, grey_closing, map_coordinates
from scipy.spatial import cKDTree
from shapely import MultiLineString, contains_xy, line_merge, prepare, set_precision, unary_union
from shapely.geometry import LineString, Polygon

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
            m.metadata['name'] = node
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


def shaded(loop, up=0.0, open_=1.0):
    """Adds what the light needs to each point: how far the surface faces up (-1 to 1), and how open it is (0 deep in a groove, 1 clear)."""
    up, open_ = np.clip(np.broadcast_to(up, POINTS), -1, 1), np.clip(np.broadcast_to(open_, POINTS), 0, 1)
    packed = np.round(open_ * 127) * 256 + np.round((up * 0.5 + 0.5) * 255)
    return np.c_[loop, packed]


def surface(inside, reach):
    """Reads the light values off a solid, given as a grid ordered y, z, x. `reach` is the size of groove to darken, in cells."""
    soft, wide = gaussian_filter(inside, 2.0), gaussian_filter(inside, reach)
    rise = [np.gradient(soft, axis=k) for k in range(3)]

    def light(cells):  # cells: grid positions, 3 x points
        g = np.array([map_coordinates(d, cells, order=1, mode='nearest') for d in rise])
        crowded = map_coordinates(wide, cells, order=1, mode='nearest')
        return -g[0] / (np.linalg.norm(g, axis=0) + 1e-6), 1 - (crowded - 0.47) / 0.2
    return light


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
    light = surface((volume > 0.5).astype('f4'), 6)
    levels = []
    for y in np.linspace(ys[used[-1]], ys[used[0]], LEVELS):
        i = np.interp(y, ys, np.arange(len(ys)))
        k = min(int(i), len(ys) - 2)
        gen = contourpy.contour_generator(xs, zs, volume[k] * (1 - i + k) + volume[k + 1] * (i - k))
        whole = unary_union([Polygon(l).buffer(0) for l in gen.lines(0.5) if len(l) > 3])
        polys = sorted(getattr(whole, 'geoms', [whole]), key=lambda p: -p.area)
        polys = [p for p in polys if p.area > 1.5e-5][:STRANDS] or polys[:1]
        loops = [np.insert(resample(p.exterior.coords, 0.7), 1, y, axis=1) for p in sorted(polys, key=lambda p: p.centroid.x)]
        levels.append([shaded(l, *light([np.full(POINTS, i), (l[:, 2] - zs[0]) / CELL, (l[:, 0] - xs[0]) / CELL])) for l in loops])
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

    Each strand is one part: breast, glandular tissue, chest muscle, film edge with its label.
    """
    wall = -0.72
    film = Polygon([(wall, -1), (0.72, -1), (0.72, 1), (wall, 1)])
    gx, gy = np.meshgrid(np.linspace(wall, 0.72, 420), np.linspace(-1, 1, 580))
    strokes = {'L': [[(0, 1), (0, 0), (0.6, 0)]], 'M': [[(0, 0), (0, 1), (0.4, 0.4), (0.8, 1), (0.8, 0)]],
               'O': [[(0.35 + 0.35 * np.cos(v), 0.5 + 0.5 * np.sin(v)) for v in np.linspace(0, 2 * np.pi, 30)]],
               'C': [[(0.4 + 0.4 * np.cos(v), 0.5 + 0.5 * np.sin(v)) for v in np.linspace(0.8, 2 * np.pi - 0.8, 26)]]}

    def outlines(shape, least=0.0015):
        return [ring for p in getattr(shape, 'geoms', [shape]) if p.area > least for ring in (p.exterior, *p.interiors)]

    def label(word, left, foot, size=0.075):
        found = []
        for letter in word:
            for line in strokes[letter]:
                found += outlines(LineString([(left + size * u, foot + size * v) for u, v in line]).buffer(0.009), 0)
            left += size * (max(u for line in strokes[letter] for u, _ in line) + 0.42)
        return found

    def view(breast, muscle, fibres, nipple, spread_, word):
        """Glandular tissue fans back from the nipple in lobes, the way milk ducts do."""
        far = np.hypot(gx - nipple[0], gy - nipple[1])
        way = np.arctan2(gy - nipple[1] - spread_[2] * far, nipple[0] - gx)
        lobes = 0.5 + 0.5 * np.cos(way * 12 + 0.9 * np.sin(far * 6) + 0.6)
        grain = 0.5 + 0.5 * np.sin(far * 21 + 3 * np.sin(way * 5)) * np.sin(way * 13 + far * 6)
        reach = np.exp(-((far - 0.46) / 0.36) ** 6) * np.exp(-(way / spread_[0]) ** 4)
        fused = np.clip((far - 0.3) / 0.4, 0, 0.6)  # lobes are separate near the nipple and merge further back
        field = gaussian_filter(reach * (0.12 + 0.75 * (lobes * (1 - fused) + fused) + 0.22 * grain), 4)
        gen = contourpy.contour_generator(gx, gy, field)
        above = lambda h: unary_union([Polygon(l).buffer(0) for l in gen.lines(h) if len(l) > 12])
        soft = breast.difference(muscle.buffer(0.022)).buffer(-0.02).buffer(0.02)
        gland = above(0.3).intersection(soft.buffer(-0.06))
        # Fat: lines that follow the skin, stopping where the gland begins. The first two sit close together, as skin does.
        insets = [0, 0.014, *np.arange(0.05, 0.5, 0.034)]
        parts = [
            [o for d in insets for o in outlines(soft.buffer(-d - 0.03).buffer(0.03).difference(gland.buffer(0.012)) if d else breast)],
            [o for h in np.linspace(0.3, field.max() * 0.97, 11) for o in outlines(above(h).intersection(gland), 0.0008)],
            fibres,
            [film.buffer(-0.03).buffer(0.03).exterior, *label(word, 0.66 - 0.0863 * len(word), 0.86)],
        ]
        print('mammogram loops', [len(p) for p in parts])
        assert max(map(len, parts)) <= LEVELS
        parts = [[resample(o.coords, 0.8) for o in p] for p in parts]
        flat = np.array([p[i * len(p) // LEVELS] for i in range(LEVELS) for p in parts])
        return np.stack([flat[..., 0], flat[..., 1], np.zeros(flat.shape[:2])], axis=2)

    def fan(edge, count):
        """Muscle fibres: narrow strips between the chest wall and the muscle's edge."""
        steps = np.linspace(0, 1, count + 1)
        across = lambda k: np.c_[wall + (edge[:, 0] - wall) * k, edge[:, 1]]
        return [Polygon([*across(u + 0.006), *across(v - 0.006)[::-1]]).buffer(0).exterior for u, v in zip(steps, steps[1:])]

    y = np.linspace(-0.86, 0.92, 200)
    t = np.clip((y + 0.14) / 0.74, -1, 1)
    curve = 1.12 * np.clip(1 - np.abs(t) ** 2.3, 0, 1) ** 0.62
    curve = np.maximum(curve, np.interp(y, [-0.1, 0.92], [0.95, 0.5]) * (y > -0.1))
    breast = Polygon([(wall, y[0]), *zip(wall + curve, y), (wall, y[-1])]).buffer(0.12).buffer(-0.24).buffer(0.12).intersection(film)
    tip = max(breast.exterior.coords, key=lambda p: p[0])
    bud = lambda p: LineString([(p[0] - 0.03, p[1]), (p[0] + 0.022, p[1])]).buffer(0.034)
    whole = unary_union([breast, bud(tip)]).buffer(0.02).buffer(-0.04).buffer(0.02)
    bend = np.linspace(0, 1, 60)
    edge = np.c_[wall + 0.02 + 0.5 * (1 - bend) ** 0.8, 0.9 - 1.12 * bend]
    muscle = Polygon([(wall, 0.92), *edge, (wall, edge[-1, 1])]).buffer(0)
    mlo = view(whole, muscle, fan(edge, 14), tip, (0.85, 0, 0.12), 'LMLO')

    # From above the breast is an even half circle, and only a sliver of muscle shows at the chest wall.
    a = np.linspace(-np.pi / 2, np.pi / 2, 160)
    breast = Polygon([(wall + 1.08 * np.cos(v) ** 0.85, 0.84 * np.sin(v)) for v in a]).buffer(0)
    tip = (wall + 1.08, 0.0)
    whole = unary_union([breast, bud(tip)]).buffer(0.02).buffer(-0.04).buffer(0.02)
    edge = np.array([(wall + 0.004 + 0.13 * np.cos(v), 0.42 * np.sin(v)) for v in a])
    muscle = Polygon([(wall, -0.42), *edge, (wall, 0.42)]).buffer(0)
    cc = view(whole, muscle, fan(edge, 5), tip, (0.95, 0, 0), 'LCC')
    cc[..., 0] *= -1  # it is seen from behind
    return mlo, (0, 0, 0), cc


ANGLES = np.linspace(0, 2 * np.pi, POINTS, endpoint=False)


def ring(x, y, z, rx, rz=None):
    return np.c_[x + rx * np.cos(ANGLES), np.full(POINTS, y), z + (rz or rx) * np.sin(ANGLES)]


def docking():
    """A protein drawn the way biologists draw them: spiral ribbons, flat arrows, and thin links. A drug slides into the gap in front.

    Every loop here runs along a ribbon and comes back beside itself, so it is a strip, not a level line."""
    s = ALONG

    def spiral(a, b):
        a, b = np.array(a), np.array(b)
        axis = unit(b - a)
        side = unit(np.cross(axis, [0.3, 0.2, 1]))
        turn = 2 * np.pi * np.linalg.norm(b - a) / 0.27 * s
        line = a + (b - a) * s + 0.15 * (np.cos(turn) * side + np.sin(turn) * np.cross(axis, side))
        return line, ribbon(line, np.minimum(1, 9 * np.minimum(s, 1 - s) + 0.25) * axis * 0.085, 16)

    def arrow(a, b, lean):
        a, b = np.array(a), np.array(b)
        line = a + (b - a) * s + np.array([0, 0, 0.09]) * np.sin(np.pi * s)
        twist = lean + 0.7 * (s - 0.5)
        width = np.where(s < 0.74, 0.085, 0.165 * (1 - s) / 0.26 + 0.004)
        return line, ribbon(line, width * np.concatenate([np.cos(twist), 0 * s, np.sin(twist)], axis=1), 16)

    def link(p, q):  # leaves one part and enters the next smoothly
        (a, da), (b, db) = (p[-1], unit(p[-1] - p[-4])), (q[0], unit(q[3] - q[0]))
        pull = 0.9 * np.linalg.norm(b - a) + 0.15
        line = (2 * s ** 3 - 3 * s ** 2 + 1) * a + (s ** 3 - 2 * s ** 2 + s) * da * pull + (3 * s ** 2 - 2 * s ** 3) * b + (s ** 3 - s ** 2) * db * pull
        return tube(line, 0.026, 6)

    parts = [spiral((0.5, -0.78, 0.1), (-0.45, -0.9, 0.3)), arrow((-0.45, -0.5, -0.15), (-0.5, 0.52, -0.1), 0.5),
             spiral((-0.72, 0.6, 0.15), (-0.86, -0.5, 0.4)), arrow((-0.17, -0.55, -0.22), (-0.16, 0.55, -0.18), 0.25),
             spiral((-0.42, 0.78, 0.02), (0.5, 0.9, 0.2)), arrow((0.47, 0.5, -0.1), (0.43, -0.52, -0.15), -0.3),
             spiral((0.74, -0.58, 0.35), (0.88, 0.52, 0.12)), spiral((0.35, 0.6, -0.72), (-0.1, -0.6, -0.7)),
             arrow((0.14, -0.55, -0.22), (0.13, 0.55, -0.2), 0.0)]
    protein = [l for _, found in parts for l in found]
    for (p, _), (q, _) in zip(parts, parts[1:]):
        protein += link(p, q)

    # A ring of six atoms with a short tail, like many real drugs.
    pocket = np.array([-0.02, 0.02, 0.42])
    atoms = [[0.17 * np.cos(k) - 0.12, 0.17 * np.sin(k), 0.03 * np.sin(2 * k)] for k in np.arange(6) * np.pi / 3]
    atoms += [[0.21, 0.07, 0.03], [0.33, -0.03, 0.0], [0.46, 0.06, 0.04], [-0.3, 0.29, 0.02]]
    atoms = pocket + np.array(atoms)
    drug = []
    for k, c in enumerate(atoms):
        size = 0.074 if k in (3, 8, 9) else 0.062
        drug += [ring(c[0], c[1] + size * h, c[2], size * np.sqrt(1 - h * h)) for h in np.cos((np.arange(14) + 0.5) * np.pi / 14)]
    for i, j in [(k, (k + 1) % 6) for k in range(6)] + [(0, 6), (6, 7), (7, 8), (2, 9)]:
        side = unit(np.cross(atoms[j] - atoms[i], [0, 0, 1]))
        line = atoms[i] + (atoms[j] - atoms[i]) * s
        drug += ribbon(line, side * 0.02, 3)
    apart = np.array([0.5, 0.12, 0.85])
    loops = [(l, 0) for l in protein] + [(l, 1) for l in drug]
    n = LEVELS * STRANDS
    assert len(loops) <= n
    picked = [loops[i * len(loops) // n] for i in range(n)]
    # Small screens draw every other level. Give those levels every other strip, so no part goes missing.
    slots = sorted(range(n), key=lambda i: i // STRANDS % 2)
    order = dict(zip(slots, picked[::2] + picked[1::2]))
    before = np.array([order[i][0] + apart * order[i][1] for i in range(n)])
    return before, pocket, np.array([order[i][0] for i in range(n)])


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


ALONG = np.linspace(0, 1, POINTS // 2)[:, None]


def ribbon(centre, across, count):
    """Cuts a ribbon into side by side strips. `across` reaches from its middle to its edge."""
    edges = [centre + across * k for k in np.linspace(-1, 1, count + 1)]
    return [np.concatenate([p, q[::-1]]) for p, q in zip(edges, edges[1:])]


def tube(line, thick, sides):
    """A round rod along a line, as strips."""
    along = unit(np.gradient(line, axis=0))
    side = unit(np.cross(along, [0.31, 0.2, 0.93]))
    edges = [line + thick * (np.cos(t) * side + np.sin(t) * np.cross(along, side)) for t in np.arange(sides + 1) * 2 * np.pi / sides]
    return [np.concatenate([p, q[::-1]]) for p, q in zip(edges, edges[1:])]


def dna():
    """A DNA double helix, then the same helix opened in the middle, as when a cell reads a gene. Each strand of the data is one stretch of it."""
    turns, pairs, height = 2.9, 32, 2.5

    def helix(opened):
        t = np.linspace(0, 1, 2001)
        gap = opened * np.exp(-(((t - 0.5) / 0.27) ** 4))
        angle = np.cumsum(1 - 0.8 * gap) / 2000 * turns * 2 * np.pi
        angle += 0.6 - angle[1000]
        at = lambda which, where: np.interp(where, t, which)

        def rail(where, side):  # the two rails sit 150 degrees apart, which gives DNA its wide and narrow grooves
            around = at(angle, where) + side * np.radians(150) / 2
            facing = at(angle, where)
            out = 0.27 * at(gap, where) * side
            return np.stack([0.4 * np.sin(around) + out * np.cos(facing), (where - 0.5) * height, 0.4 * np.cos(around) - out * np.sin(facing)], axis=-1)

        parts = []
        for part in range(STRANDS):
            where = (part + ALONG[:, 0]) / STRANDS
            loops = []
            for side in (-1, 1):
                line = rail(where, side)
                along = unit(np.gradient(line, axis=0))
                outward = unit(line * [1, 0, 1])
                loops += ribbon(line, unit(np.cross(along, outward)) * 0.075, 14)
            for k in range(part * pairs // STRANDS, (part + 1) * pairs // STRANDS):
                a, b = (rail(np.array([(k + 0.5) / pairs]), side)[0] for side in (-1, 1))
                for p, q in ((a, b), (b, a)):  # each base reaches from its own rail to the middle
                    loops += tube(p + unit(q - p) * (0.035 + 0.34 * ALONG), 0.026, 4)
            assert len(loops) <= LEVELS
            parts.append([loops[i * len(loops) // LEVELS] for i in range(LEVELS)])
        lean = np.radians(-24)
        turn = np.array([[np.cos(lean), -np.sin(lean), 0], [np.sin(lean), np.cos(lean), 0], [0, 0, 1]])
        return np.array([part[i] for i in range(LEVELS) for part in parts]) @ turn.T

    return helix(0), (0, 0, 0), helix(1)


def letters():
    """100 messages as envelopes. First a full wall of them, then what happened: 64 drop into a pile, and 36 arrive."""
    rng = np.random.default_rng(5)
    # Half an envelope, from the middle of the top edge, down the flap and back, then round to the middle of the bottom edge.
    corners = np.array([(0, 0.5), (0.5, 0.5), (0, -0.05), (0.5, 0.5), (0.5, -0.5), (0, -0.5)])
    half = np.concatenate([np.linspace(p, q, n, endpoint=False) for p, q, n in zip(corners, corners[1:], (12, 20, 19, 16, 13))])
    half[-1] = corners[-1]
    face = np.concatenate([half, half[::-1] * [-1, 1]]) * [0.215, 0.145]
    face = np.c_[face, np.zeros(POINTS)]

    def put(spot, size=1.0, turn=(0, 0, 0)):
        (a, b, c) = turn
        spin = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
        pitch = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
        yaw = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
        return face * size @ (yaw @ pitch @ spin).T + spot

    wall = [np.array([(i % 10 - 4.5) * 0.245, (4.5 - i // 10) * 0.19, -0.05 * ((i % 10 - 4.5) / 4.5) ** 2]) for i in range(100)]
    arrive = {(i * 36 + 50) // 100: i for i in range(100) if (i * 36 + 50) // 100 != ((i + 1) * 36 + 50) // 100}
    arrive = sorted(arrive.values(), key=lambda i: (i // 10, i % 10))
    assert len(arrive) == 36
    lands, falls = [], []
    for n, i in enumerate(arrive):
        col, row = n % 6 - 2.5, 2.5 - n // 6
        lands.append((put(wall[i]), put(np.array([col * 0.36, 0.42 + row * 0.25, 0.1 - 0.02 * col ** 2]), 1.45)))
    for n, i in enumerate(i for i in range(100) if i not in arrive):
        far, way = 1.08 * ((n + 0.5) / 64) ** 0.7, n * 2.39996  # a heap, deepest in the middle
        spot = np.array([far * np.cos(way), -0.95 + 0.3 * (1 - far / 1.08) ** 1.3 * rng.uniform(0.55, 1) + 0.01 * (n % 3), 0.62 * far * np.sin(way)])
        falls.append((put(wall[i]), put(spot, 1.05, (-np.pi / 2 + rng.normal(0, 0.3), rng.uniform(-0.6, 0.6), rng.uniform(-3, 3)))))
    pick = lambda group, i: group[i * len(group) // (2 * LEVELS)]
    # Two strands for each group. Every envelope is repeated, so small screens still show them all.
    order = [pick(group, 2 * level + s) for level in range(LEVELS) for group in (lands, falls) for s in (0, 1)]
    return np.array([a for a, _ in order]), (0, 0, 0), np.array([b for _, b in order])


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
    folds = np.clip((0.15 - map_coordinates(maze, where, order=1, mode='nearest')) / 0.9, 0, 1)
    folds *= np.clip((0.74 - y) / 0.3, 0.25, 1)  # shallower on top, where level lines would turn them into steps
    halves = np.maximum(ball((0.3, 0.12, 0), (0.4, 0.58, 0.98)), ball((0.3, 0.0, -0.5), (0.34, 0.42, 0.52)))
    halves = np.minimum(halves, y + 0.3 + 0.12 * z)
    temple = ball((0.44, -0.3, 0.12), (0.24, 0.23, 0.56))
    halves = np.minimum(np.maximum(halves, temple), 0.5 * (side - 0.018)) - 0.062 * folds
    cleft = np.abs(y + 0.13 - 0.28 * (0.45 - z)) + 9 * np.clip(np.abs(z - 0.2) - 0.42, 0, None)
    halves -= 0.09 * np.exp(-((cleft / 0.035) ** 2)) * (side > 0.4)
    small = ball((0.16, -0.47, -0.58), (0.37, 0.24, 0.32)) - 0.022 * (1 + np.sin(y * 90))
    stem = np.minimum(0.125 + 0.05 * np.clip(y + 0.55, -0.4, 0.3) - np.hypot(x, z + 0.2 - 0.2 * (y + 0.5)), np.minimum(y + 0.92, -0.2 - y))
    volume = gaussian_filter(np.maximum(np.maximum(halves, small), stem), 0.8)

    used = np.flatnonzero((volume > 0).sum((1, 2)) > 25)
    light = surface((volume > 0).astype('f4'), 5)
    loops = []
    for level in np.linspace(ys[used[-1]], ys[used[0]], LEVELS):
        k = int(np.argmin(np.abs(ys - level)))
        found = [Polygon(l).buffer(0) for l in contourpy.contour_generator(xs, zs, volume[k]).lines(0) if len(l) > 8]
        polys = [p for f in found for p in getattr(f, 'geoms', [f])]
        polys = sorted(polys, key=lambda p: -p.area)
        polys = [p for p in polys if p.area > 0.012][:STRANDS] or polys[:1]
        rings = [np.insert(resample(p.exterior.coords, 0.7, 0.3), 1, level, axis=1) for p in sorted(polys, key=lambda p: p.centroid.x)]
        rings = [shaded(l, *light([np.full(POINTS, k), (l[:, 2] - zs[0]) / 0.011, (l[:, 0] - xs[0]) / 0.011])) for l in rings]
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
    states = [p if p.shape[-1] == 4 else np.array([shaded(l) for l in p]) for p in (pts, *second)]
    assert all(p.shape == (LEVELS * STRANDS, POINTS, 4) for p in states)
    light, states = [p[..., 3:] for p in states], [p[..., :3] for p in states]
    both = np.concatenate(states)
    low, high = both.min((0, 1)), both.max((0, 1))
    mid, scale = (low + high) / 2, size / (high - low)[0 if across else 1]
    states = [(p - mid) * scale for p in states]
    assert np.abs(states).max() < 2
    for p, lit, suffix in zip(states, light, ('', '-2')):
        (OUT / f'{name}{suffix}.bin').write_bytes(np.concatenate([p * 16383, lit], axis=-1).astype('<i2').tobytes())
    heat = (np.array(heat) - mid) * scale
    if on_surface:
        points = states[-1].reshape(-1, 3)
        heat = points[np.argmin(np.linalg.norm(points - heat, axis=1))]
    print(name, 'extent', ((high - low) * scale).round(2))
    more = {'second': f'{name}-2', 'rest': rest} if second else {}
    return {'file': name, 'heat': heat.round(3).tolist(), 'radius': radius, 'stretch': stretch, 'tilt': tilt, 'yaw': yaw, 'flat': flat, **more}


def beat_map(loops, heart, node):
    """Which part of the heart each point is on, and when the beat reaches it. Written to beat.bin, four bytes a point:
    share that is atrium, artery, and vein (the rest is ventricle), then a delay in milliseconds.

    The delay counts from the sinoatrial node in the atria and veins, from the start of the QRS in the ventricles,
    and from the valves in the arteries. Returns the apex and the middle of the valves, in the page's units.
    """
    def cloud(*names):
        return np.concatenate([m.sample(40000, seed=1) for m, _ in heart if any(n in m.metadata['name'] for n in names)])

    points = loops[..., :3]
    low, high = points.min((0, 1)), points.max((0, 1))
    mid, scale = (low + high) / 2, 2.15 / (high - low)[1]
    flat = points.reshape(-1, 3)
    right, left = cloud('right_ventricle'), cloud('left_ventricle')
    clouds = [cloud('atrium'), cloud('aort', 'pulmonary', 'brachiocephalic', 'subclavian', 'carotid'), cloud('vena_cava'), np.concatenate([right, left, cloud('septum')])]
    away = np.array([cKDTree(c).query(flat)[0] for c in clouds])
    share = np.exp(-(away - away.min(0)) / 0.0025)
    # Smoothed along each line, so neighbors move together where two parts meet.
    share = gaussian_filter1d((share / share.sum(0)).reshape(4, -1, POINTS), 3, mode='wrap').reshape(4, -1)

    valves = (cKDTree(clouds[0]).query(right)[0] < 0.004), (cKDTree(clouds[0]).query(left)[0] < 0.004)
    base = (right[valves[0]].mean(0) + left[valves[1]].mean(0)) / 2
    apex = left[np.argmax(np.linalg.norm(left - base, axis=1))]
    # The signal first surfaces on the front of the right ventricle beside the septum, then near the apex.
    # It reaches the back of the left ventricle, by the valves, last.
    front = cloud('septum').mean(0) + (apex - base) * 0.1 + [-0.004, 0, 0.05]
    starts = right[np.argmin(np.linalg.norm(right - front, axis=1))], apex * 0.8 + base * 0.2 + [0, 0, 0.015]
    ventricle = np.minimum(np.linalg.norm(flat - starts[0], axis=1), 0.012 + np.linalg.norm(flat - starts[1], axis=1))
    ventricle = 12 + 68 * ventricle / ventricle[share[3] > 0.5].max()
    atrium = np.linalg.norm(flat - node, axis=1) / 0.9 * 1000  # 0.9 metres a second
    artery = np.linalg.norm(flat - base, axis=1) / 4 * 1000  # the pulse travels at about 4 metres a second
    delay = np.choose(share.argmax(0), [atrium, artery, atrium, ventricle])
    out = np.c_[share[:3].T * 255, delay.clip(0, 255)].round().astype('u1')
    (OUT / 'beat.bin').write_bytes(out.tobytes())
    print('beat', {n: (int((share.argmax(0) == i).sum()), delay[share.argmax(0) == i].min().round(), delay[share.argmax(0) == i].max().round()) for i, n in enumerate(['atria', 'arteries', 'veins', 'ventricles'])})
    return {'apex': ((apex - mid) * scale).round(3).tolist(), 'valves': ((base - mid) * scale).round(3).tolist()}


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
        if p.shape[-1] == 4:
            return np.concatenate([inhale(p[..., :3]), p[..., 3:]], axis=-1)
        full = (p - middle) * [1.13, 1.0, 1.24] + middle
        full[..., 1] -= 0.2 * np.clip(0.59 - p[..., 1], 0, None)  # the diaphragm drops
        # The windpipe stays put, and the lungs move more the further out they are.
        moves = np.clip((np.abs(p[..., :1]) - 0.013) / 0.02, 0, 1)
        return p + (full - p) * moves

    full = inhale(empty)
    chest = save('chest-x-rays', (empty, (0.085, 0.43, 0), full), 0.55, 2.05, 8, -0.1)
    air = airways()
    # The same centring as the lungs, so the air stays inside them. Air moves with the lung only below the windpipe.
    both = np.concatenate([empty, full])[..., :3]
    low, high = both.min((0, 1)), both.max((0, 1))
    scale = 2.05 / (high - low)[1]
    moved = air + inhale(air) - air
    states = np.array([(p - (low + high) / 2) * scale for p in (air, moved)])
    assert np.abs(states).max() < 2
    (OUT / 'air.bin').write_bytes((states * 16383).astype('<i2').tobytes())
    print('air', states.shape, states.max((0, 1, 2)).round(2))
    single = {k: v for k, v in chest.items() if k not in ('second', 'rest')}
    chest |= {'breathes': True, 'tint': 0.6}
    beating = solid(heart, coronaries)
    meta = {
        'ecg': {**save('ecg', (beating, node), 0.4, 2.15, 13, 0.12), 'tint': 0.6, **beat_map(beating, heart, node)},
        'breast-imaging': {**save('breast-imaging', mammogram(), 1, 2.05, 0, -0.25, on_surface=False, flat=True, rest=0), 'parts': 0, 'faces': True},
        'chest-x-rays': chest,
        'synthetic-x-rays': {**single, 'yaw': 0.0, 'dotted': True, 'rest': 0.5},
        'protein-docking': {**save('protein-docking', docking(), 0.62, 2.1, 12, -0.3, on_surface=False), 'tint': 0.8, 'strips': True},
        'heart-cells': {**save('heart-cells', dna(), 1, 2.3, 6, -0.25, on_surface=False), 'parts': 0, 'tint': 0.8, 'strips': True},
        'outreach': {**save('outreach', letters(), 1, 2.35, 9, -0.35, across=True, on_surface=False), 'parts': 0.5, 'tint': 0.7, 'strips': True},
        'brain': {**save('brain', brain(), 0.45, 1.72, 10, -1.0), 'tint': 0.6, 'spots': [[0.5, 0.35, 0.85], [0.75, -0.3, 0.1], [0.68, 0.4, -0.62]]},
        'coaching-app': {**save('coaching-app', conversation(), 1, 1.78, 20, 0.36, across=True, on_surface=False), 'parts': 1},
    }
    # Changes with the drawings, so browsers never pair a saved old drawing with new text.
    version = hashlib.sha1(b''.join(p.read_bytes() for p in sorted(OUT.glob('*.bin')))).hexdigest()[:8]
    (ROOT / 'src/shapes.json').write_text(json.dumps({'version': version, 'levels': LEVELS, 'strands': STRANDS, 'points': POINTS, 'shapes': meta}, indent=2) + '\n')


if __name__ == '__main__':
    main()
