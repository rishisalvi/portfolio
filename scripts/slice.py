"""Slices the source meshes in meshes/ into the contour files in public/shapes/.

Run: pip install trimesh shapely scipy networkx contourpy numpy && python scripts/slice.py
Every shape has LEVELS x STRANDS closed loops of POINTS points, so any shape can turn into any other.
"""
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
LEVELS, STRANDS, POINTS = 100, 4, 128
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
            raised = np.array(pool.map(partial(fill_level, details, xs, zs, 0.0011), ys, chunksize=8))
            volume = np.maximum(volume, gaussian_filter(raised, 0.9))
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
    """A flat side-view mammogram as a map of its parts. Each strand is one part: breast, glandular tissue, chest muscle, film edge."""
    wall = -0.72
    y = np.linspace(-0.86, 0.92, 200)
    t = np.clip((y + 0.14) / 0.74, -1, 1)
    curve = 1.12 * np.clip(1 - np.abs(t) ** 2.3, 0, 1) ** 0.62
    curve = np.maximum(curve, np.interp(y, [-0.1, 0.92], [0.95, 0.5]) * (y > -0.1))
    breast = Polygon([(wall, y[0]), *zip(wall + curve, y), (wall, y[-1])]).buffer(0.12).buffer(-0.24).buffer(0.12)
    film = Polygon([(wall, -1), (0.72, -1), (0.72, 1), (wall, 1)])
    breast = breast.intersection(film)
    bend = np.linspace(0, 1, 40)
    muscle = Polygon([(wall, 0.92), *zip(wall + 0.5 * (1 - bend) ** 0.8, 0.92 - 1.12 * bend)]).intersection(breast)

    gx, gy = np.meshgrid(np.linspace(wall, 0.72, 300), np.linspace(-1, 1, 400))
    field = np.zeros_like(gx)
    for cx, cy, sx, sy, h in ((-0.2, -0.12, 0.24, 0.2, 1), (0.02, -0.02, 0.17, 0.11, 0.6), (-0.02, -0.28, 0.17, 0.1, 0.55),
                              (-0.36, 0.1, 0.13, 0.16, 0.45), (-0.38, -0.36, 0.14, 0.12, 0.5), (-0.1, 0.16, 0.12, 0.1, 0.4)):
        field += h * np.exp(-((gx - cx) / sx) ** 2 - ((gy - cy) / sy) ** 2)
    field += 0.08 * np.sin(gx * 23 + gy * 9) * np.sin(gy * 19 - gx * 7) * np.clip(field, 0, 1)
    gen = contourpy.contour_generator(gx, gy, field)

    def outlines(shape):
        return [ring for p in getattr(shape, 'geoms', [shape]) if p.area > 0.002 for ring in (p.exterior, *p.interiors)]

    gland = unary_union([Polygon(l).buffer(0) for l in gen.lines(0.32) if len(l) > 12]).intersection(breast.difference(muscle.buffer(0.03)))
    fat = breast.difference(unary_union([muscle, gland]))
    parts = [
        [o for d in np.arange(0, 0.4, 0.021) for o in outlines(fat.buffer(-d))],
        [o for h in np.linspace(0.32, field.max() * 0.96, 24) for o in outlines(
            unary_union([Polygon(l).buffer(0) for l in gen.lines(h) if len(l) > 12]).intersection(gland))],
        [o for d in np.arange(0, 0.3, 0.015) for o in outlines(muscle.buffer(-d))],
        [film.exterior],
    ]
    print('mammogram loops', [len(p) for p in parts])
    parts = [[resample(o.coords, 0.8) for o in p] for p in parts]
    assert max(map(len, parts)) <= LEVELS
    flat = np.array([p[i * len(p) // LEVELS] for i in range(LEVELS) for p in parts])
    return np.stack([flat[..., 0], flat[..., 1], np.zeros(flat.shape[:2])], axis=2), (0, 0, 0)


ANGLES = np.linspace(0, 2 * np.pi, POINTS, endpoint=False)


def spread(loops):
    """Fills every slot. Extra slots repeat a loop, so they sit exactly on top of it."""
    n = LEVELS * STRANDS
    assert len(loops) <= n
    return np.array([loops[i * len(loops) // n] for i in range(n)])


def ring(x, y, z, rx, rz=None):
    return np.c_[x + rx * np.cos(ANGLES), np.full(POINTS, y), z + (rz or rx) * np.sin(ANGLES)]


def docking():
    """A cutaway rod-shaped bacterium with a protein inside. A drug starts outside the pocket, then slides in."""
    rng = np.random.default_rng(3)
    xs, zs = np.linspace(-1.35, 1.35, 270), np.linspace(-0.8, 1.5, 230)
    x, z = np.meshgrid(xs, zs)
    balls = [np.zeros(3)]
    while len(balls) < 34:  # a chain folded back on itself
        p = balls[-1] + 0.17 * (lambda v: v / np.linalg.norm(v))(rng.normal(size=3))
        if np.linalg.norm(p / [0.52, 0.44, 0.36]) < 1:
            balls.append(p)
    balls = np.array(balls) + [-0.08, 0, 0.02]
    pocket = np.array([0.08, 0.02, 0.42])
    drug = [np.array(p) + pocket + [0, 0, 0.03] for p in ((-0.1, 0.03, 0), (0.06, -0.05, 0.03), (0.13, 0.08, -0.02))]
    apart = np.array([0.42, 0, 0.72])

    def largest(field):
        lines = [l for l in contourpy.contour_generator(xs, zs, field).lines(0) if len(l) > 8]
        return resample(max(lines, key=lambda l: Polygon(l).area), 0.8) if lines else None

    before, after = [], []
    for y in np.linspace(0.66, -0.66, LEVELS):
        d = np.sqrt(np.maximum(np.abs(x) - 0.6, 0) ** 2 + y * y + z * z)
        shell = np.minimum(np.minimum(0.67 - d, d - 0.6), 0.04 - z)
        bumps = sum(np.exp(-((x - p[0]) ** 2 + (y - p[1]) ** 2 + (z - p[2]) ** 2) / 0.125 ** 2) for p in balls) - 0.5
        hole = np.sqrt(((x - pocket[0]) / 0.27) ** 2 + ((y - pocket[1]) / 0.2) ** 2 + ((z - pocket[2]) / 0.26) ** 2) - 1
        ligand = sum(np.exp(-((x - p[0]) ** 2 + (y - p[1]) ** 2 + (z - p[2]) ** 2) / 0.085 ** 2) for p in drug) - 0.45
        parts = [(largest(shell), 0), (largest(np.minimum(bumps, hole)), 0), (largest(ligand), 1)]
        parts = [(np.insert(l, 1, y, axis=1), moves) for l, moves in parts if l is not None]
        for i in range(STRANDS):
            loop, moves = parts[i * len(parts) // STRANDS]
            before.append(loop + apart * moves)
            after.append(loop)
    return np.array(before), pocket, np.array(after)


def cells():
    """Cells mixed together, then sorted into groups. Each cell is a small ball cut into eight rings."""
    rng = np.random.default_rng(4)
    groups = [(-0.66, 0.42, 0.1, 11), (0.15, 0.72, -0.3, 8), (0.72, 0.1, 0.1, 11), (-0.3, -0.5, 0.35, 11), (0.55, -0.82, -0.2, 9)]

    def place(count, centre, spread_by, taken):
        spots = []
        while len(spots) < count:
            p = rng.normal(centre, spread_by)
            r = 0.11 if taken is None else taken[len(spots)]
            if all(np.linalg.norm(p - q) > r + s for q, s in spots) and np.linalg.norm(p) < 1.25:
                spots.append((p, r))
        return spots

    sorted_, sizes = [], rng.uniform(0.115, 0.175, sum(g[3] for g in groups))
    for *centre, count in groups:
        sorted_ += place(count, centre, (0.24, 0.21, 0.26), sizes[len(sorted_):])
    mixed = place(len(sorted_), (0, 0, 0), (0.55, 0.5, 0.45), sizes)
    pairs = [[ring(p[0], p[1] + r * h, p[2], r * np.sqrt(1 - h * h)) for p, r in (m, g)]
             for h in np.cos((np.arange(8) + 0.5) * np.pi / 8) for m, g in zip(mixed, sorted_)]
    pairs.sort(key=lambda pair: -pair[1][0, 1])
    return spread([m for m, _ in pairs]), groups[3][:3], spread([g for _, g in pairs])


THERE_AND_BACK = np.r_[np.linspace(0, 1, POINTS // 2), np.linspace(1, 0, POINTS // 2)]


def messages():
    """Messages leave one sender. 36% land and 64% stop in the air. Then all of them land."""
    turn = np.pi * (3 - np.sqrt(5))
    before, after = [], []
    for i in range(LEVELS * STRANDS):
        a, reach = i * turn, 0.75 + 0.5 * np.sqrt((i + 0.5) / (LEVELS * STRANDS))
        lands = (i * 36) // 100 != ((i + 1) * 36) // 100
        for paths, end in ((before, 1 if lands else 0.4), (after, 1)):
            u = THERE_AND_BACK * end
            paths.append(np.c_[np.cos(a) * reach * u, 3.1 * u * (1 - u) * (1.45 - 0.45 * reach), np.sin(a) * reach * u])
    return spread(before), (0, 0.42, 0), spread(after)


def ripples():
    """Two sources of ripples, coach and client. Apart they barely touch; together they make one pattern."""
    states = []
    for gap, height in ((0.95, 0.1), (0.36, 0.17)):
        loops = []
        for z in np.linspace(-0.95, 0.95, LEVELS):
            for s in range(STRANDS):
                x = -1.35 + 2.7 * (s + THERE_AND_BACK) / STRANDS
                y = np.zeros(POINTS)
                for side in (-1, 1):
                    r = np.hypot(x - side * gap, z)
                    y += height * np.cos(r * 19) * np.exp(-((r / 0.62) ** 2)) + height * 1.6 * np.exp(-((r / 0.16) ** 2))
                loops.append(np.c_[x, y, np.full(POINTS, z)])
        states.append(np.array(loops))
    return states[0], (0, 0.1, 0), states[1]


def brain():
    """A drawn brain, not a scan: two folded halves, the cerebellum, and the stem. x is across, y is up, z is forward."""
    xs, ys, zs = np.arange(-0.85, 0.85, 0.011), np.arange(-0.95, 0.8, 0.011), np.arange(-1.15, 1.1, 0.011)
    y, z, x = np.meshgrid(ys, zs, xs, indexing='ij')
    side = np.abs(x)

    def ball(centre, r):
        d = np.sqrt(sum(((a - c) / s) ** 2 for a, c, s in zip((side, y, z), centre, r)))
        return (1 - d) * min(r)

    # Winding folds: the places where smoothed noise crosses zero.
    noise = np.random.default_rng(8).normal(size=x.shape)
    noise = gaussian_filter(noise, (7.5, 5.5, 5.5)) - gaussian_filter(noise, (10, 7.5, 7.5))
    folds = np.exp(-((noise / noise.std() / 0.45) ** 2))
    halves = np.maximum(ball((0.3, 0.12, 0), (0.4, 0.58, 0.98)), ball((0.3, 0.0, -0.5), (0.34, 0.42, 0.52)))
    halves = np.minimum(halves, y + 0.3 + 0.12 * z)
    temple = ball((0.44, -0.3, 0.12), (0.24, 0.23, 0.56))
    halves = np.minimum(np.maximum(halves, temple), 0.5 * (side - 0.018)) - 0.06 * folds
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
    chest |= {'breathes': True, 'tint': 0.8}
    meta = {
        'ecg': save('ecg', (solid(heart, coronaries), node), 0.4, 2.15, 13, 0.12),
        'breast-imaging': {**save('breast-imaging', mammogram(), 1, 2.05, 0, -0.25, on_surface=False, flat=True), 'parts': True},
        'chest-x-rays': chest,
        'synthetic-x-rays': {**single, 'yaw': 0.0, 'dotted': True, 'rest': 0.5},
        'protein-docking': save('protein-docking', docking(), 0.42, 2.5, 16, -0.3, across=True, on_surface=False),
        'heart-cells': save('heart-cells', cells(), 0.72, 2.1, 14, 0.0, on_surface=False),
        'outreach': save('outreach', messages(), 0.62, 2.45, 20, 0.0, across=True, on_surface=False, flat=True, rest=0),
        'brain': {**save('brain', brain(), 0.45, 1.72, 10, -1.0), 'tint': 0.8, 'spots': [[0.5, 0.35, 0.85], [0.75, -0.3, 0.1], [0.68, 0.4, -0.62]]},
        'coaching-app': save('coaching-app', ripples(), 0.42, 2.25, 34, 0.0, across=True, on_surface=False, flat=True),
    }
    (ROOT / 'src/shapes.json').write_text(json.dumps({'levels': LEVELS, 'strands': STRANDS, 'points': POINTS, 'shapes': meta}, indent=2) + '\n')


if __name__ == '__main__':
    main()
