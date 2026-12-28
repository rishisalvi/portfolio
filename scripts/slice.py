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
from scipy.ndimage import gaussian_filter, grey_closing
from shapely import MultiLineString, contains_xy, line_merge, prepare, set_precision, unary_union
from shapely.geometry import Polygon

ROOT = Path(__file__).parent.parent
OUT = ROOT / 'public/shapes'
LEVELS, STRANDS, POINTS = 100, 4, 128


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


def solid(meshes, details=()):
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


def resample(ring, smooth=1.2):
    """POINTS even steps, always the same direction and starting side, so loops do not twist as they change."""
    p = np.asarray(ring)[:-1]
    area = np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
    if area < 0:
        p = p[::-1]
    p = np.roll(p, -np.argmax(p[:, 0]), axis=0)
    q = np.vstack([p, p[:1]])
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    t = np.linspace(0, d[-1], POINTS, endpoint=False)
    r = np.c_[np.interp(t, d, q[:, 0]), np.interp(t, d, q[:, 1])]
    k = np.exp(-0.5 * (np.arange(-4, 5) / smooth) ** 2)
    k /= k.sum()
    return np.stack([np.convolve(np.r_[c[-4:], c, c[:4]], k, 'valid') for c in r.T], axis=1)


def tissue():
    """An abstract contour map: not an organ outline, just density with one denser region."""
    rng = np.random.default_rng(11)
    x, z = np.meshgrid(np.linspace(-1.75, 1.75, 420), np.linspace(-1.3, 1.3, 320))
    field = 0.5 * np.exp(-((np.abs(x) / 1.45) ** 5 + (np.abs(z) / 1.0) ** 5))
    for _ in range(34):
        cx, cz = rng.uniform(-1.25, 1.25), rng.uniform(-0.8, 0.8)
        a, sx, sz = rng.uniform(0, np.pi), rng.uniform(0.12, 0.42), rng.uniform(0.07, 0.17)
        u, v = (x - cx) * np.cos(a) + (z - cz) * np.sin(a), (z - cz) * np.cos(a) - (x - cx) * np.sin(a)
        field += rng.uniform(0.1, 0.34) * np.exp(-((u / sx) ** 2 + (v / sz) ** 2))
    spot = (0.55, -0.12)
    r = np.hypot(x - spot[0], z - spot[1])
    field += 0.75 * np.exp(-((r / 0.24) ** 2))
    field *= np.exp(-((np.abs(x) / 1.62) ** 9 + (np.abs(z) / 1.17) ** 9))
    gen = contourpy.contour_generator(x, z, field)
    loops = []
    for h in np.linspace(field.max() * 0.985, 0.07, 46):
        rings = [Polygon(l) for l in gen.lines(h) if len(l) > 12 and np.allclose(l[0], l[-1])]
        whole = unary_union([p.buffer(0) for p in rings]) if rings else None
        for p in getattr(whole, 'geoms', [whole] if whole else []):
            if p.area > 0.004:
                loops.append((h, np.insert(resample(p.exterior.coords, 1.6), 1, h * 0.55, axis=1)))
    loops = [l for _, l in loops]
    print('tissue loops', len(loops))
    n = LEVELS * STRANDS
    assert len(loops) <= LEVELS
    return np.array([loops[i // STRANDS * len(loops) // LEVELS] for i in range(n)]), [spot[0], field.max() * 0.53, spot[1]]


ANGLES = np.linspace(0, 2 * np.pi, POINTS, endpoint=False)


def spread(loops):
    """Fills every slot. Extra slots repeat a loop, so they sit exactly on top of it."""
    n = LEVELS * STRANDS
    assert len(loops) <= n
    return np.array([loops[i * len(loops) // n] for i in range(n)])


def ring(x, y, z, rx, rz=None):
    return np.c_[x + rx * np.cos(ANGLES), np.full(POINTS, y), z + (rz or rx) * np.sin(ANGLES)]


def stacks():
    """5 proteins by 18 models: five stacks of 18 rings, one pairing lit."""
    spots = [(0.8 * np.sin(a), 0.72 * np.cos(a)) for a in np.arange(5) * 2 * np.pi / 5 + 0.35]
    loops = [ring(x, y, z, 0.27) for y in np.linspace(0.85, -0.85, 18) for x, z in spots]
    x, z = max(spots, key=lambda p: p[1])
    return spread(loops), (x, 0.35, z + 0.27)


def cells():
    """Cells sorted into groups. Each cell is a small ball cut into five rings."""
    rng = np.random.default_rng(4)
    groups = [(-0.66, 0.42, 0.1, 17), (0.15, 0.7, -0.3, 13), (0.72, 0.1, 0.1, 17), (-0.3, -0.5, 0.35, 18), (0.55, -0.8, -0.2, 14)]
    balls = []
    for gx, gy, gz, count in groups:
        mine = []
        while len(mine) < count:
            p = rng.normal((gx, gy, gz), (0.2, 0.19, 0.22))
            r = rng.uniform(0.085, 0.13)
            if all(np.linalg.norm(p - q) > r + s for q, s in mine):
                mine.append((p, r))
        balls += mine
    loops = [ring(p[0], p[1] + r * h, p[2], r * np.sqrt(1 - h * h)) for h in (0.86, 0.45, 0, -0.45, -0.86) for p, r in balls]
    return spread(sorted(loops, key=lambda l: -l[0, 1])), groups[3][:3]


def messages():
    """100 messages. 36 cross; 64 stop short."""
    loops = []
    for i, y in enumerate(np.linspace(0.95, -0.95, 100)):
        left, right = -1.25, 1.25 if i < 36 else -0.1
        side = POINTS // 4
        x = np.r_[np.linspace(right, left, 2 * side - 4), np.full(4, left), np.linspace(left, right, 2 * side - 4), np.full(4, right)]
        z = np.r_[np.full(2 * side - 4, 0.3), np.linspace(0.3, -0.3, 4), np.full(2 * side - 4, -0.3), np.linspace(-0.3, 0.3, 4)]
        loops.append(np.c_[x, np.full(POINTS, y), z])
    return spread(loops), (-0.1, -0.34, 0.3)


def waves():
    """Coach and client: two sets of waves that meet in the middle."""
    loops = []
    half = np.linspace(0, 1, POINTS // 2)
    there_and_back = np.r_[half, half[::-1]]
    for i in range(50):
        z = (i / 49 - 0.5) * 1.5
        for side in (-1, 1):
            u = there_and_back
            y = 0.42 * np.sin(u * 7.5 + z * 1.6) * (1 - u) ** 0.6 * side + 0.28 * side * (1 - u)
            loops.append(np.c_[side * 1.35 * (1 - u), y, np.full(POINTS, z)])
    return spread(loops), (0, 0, 0)


def save(name, shape, radius, size, tilt, yaw=0.0, across=False, on_surface=True, stretch=(1, 1, 1), flat=False):
    """Centres and scales a shape, writes its points, and returns what the page needs to light and turn it."""
    pts, heat = shape
    assert pts.shape == (LEVELS * STRANDS, POINTS, 3), pts.shape
    low, high = pts.min((0, 1)), pts.max((0, 1))
    mid, scale = (low + high) / 2, size / (high - low)[0 if across else 1]
    pts = (pts - mid) * scale
    assert np.abs(pts).max() < 2
    (OUT / f'{name}.bin').write_bytes((pts * 16383).astype('<i2').tobytes())
    heat = (np.array(heat) - mid) * scale
    if on_surface:
        points = pts.reshape(-1, 3)
        heat = points[np.argmin(np.linalg.norm(points - heat, axis=1))]
    print(name, 'extent', np.ptp(pts, (0, 1)).round(2))
    return {'file': name, 'heat': heat.round(3).tolist(), 'radius': radius, 'stretch': stretch, 'tilt': tilt, 'yaw': yaw, 'flat': flat}


ANY = (-9, 9)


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

    chest = save('chest-x-rays', (solid(lungs), (0.085, 0.43, 0)), 0.55, 1.9, 10, -0.15)
    meta = {
        'ecg': save('ecg', (solid(heart, coronaries), node), 0.4, 2.15, 13, 0.12),
        'mammograms': save('mammograms', tissue(), 0.39, 2.05, 48, across=True),
        'chest-x-rays': chest,
        'synthetic-x-rays': {**chest, 'heat': [0.68, 0.05, 0.3], 'radius': 1.15, 'yaw': 0.0, 'dotted': True},
        'proteomics': save('proteomics', stacks(), 0.3, 1.75, 17, 0.0),
        'heart-cells': save('heart-cells', cells(), 0.72, 1.95, 8, 0.0, on_surface=False),
        'carehive': save('carehive', messages(), 0.36, 2.2, 14, -0.35, across=True, stretch=(1, 0.42, 0.6)),
        'respiris': save('respiris', waves(), 0.62, 2.05, 24, 0.25, across=True, on_surface=False, stretch=(1, 0.6, 0.55), flat=True),
    }
    (ROOT / 'src/shapes.json').write_text(json.dumps({'levels': LEVELS, 'strands': STRANDS, 'points': POINTS, 'shapes': meta}, indent=2) + '\n')


if __name__ == '__main__':
    main()
