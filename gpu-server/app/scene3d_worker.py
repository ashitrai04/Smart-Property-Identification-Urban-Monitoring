"""3D city model - the worker that builds each object's model.

Runs in the 3D model's OWN Python environment (see scene3d.py), never in this
server's, and imports nothing from this server. Two modes:

    scene3d_worker.py WORK REPO build SHARD NSHARDS
        Build models for objects.json entries marked "model", every NSHARDS-th
        one from SHARD. Skips any already built, so a rerun resumes.

    scene3d_worker.py WORK REPO enhance
        The colour pass over every finished model, once they are all in.

Each model is fitted to its own outline: the top view of the mesh is turned
(and if need be mirrored) to the angle that best overlaps the outline, scaled
to its area, and stood on the ground. It is written in the object's own frame
- metres east (x), up (y) and south (z) of the outline's centre, which is the
glTF convention - so the map places it at that centre's longitude/latitude.
"""
import json
import math
import os
import sys
import time
import traceback

import numpy as np

WORK, REPO, MODE = sys.argv[1], sys.argv[2], sys.argv[3]
MODELS = os.path.join(WORK, "models")
# Faces kept per model: enough for a roof's stair room and tank, light enough
# that a few hundred models render smoothly in a browser.
FACES = {"building": 20000, "tree": 6000, "vehicle": 3000}


def log(*a):
    print(*a, flush=True)


def as_mesh(g):
    import trimesh
    if isinstance(g, trimesh.Scene):
        g = g.to_mesh() if hasattr(g, "to_mesh") else g.dump(concatenate=True)
    return g


def lighten(m, n):
    import fast_simplification
    from scipy.spatial import cKDTree
    v, f = np.asarray(m.vertices, np.float32), np.asarray(m.faces)
    col = np.asarray(m.visual.vertex_colors)
    if len(f) > n:
        v2, f2 = fast_simplification.simplify(v, f, target_reduction=1.0 - n / len(f))
        _, idx = cKDTree(v).query(v2)
        return np.asarray(v2), np.asarray(f2), col[idx]
    return v, f, col


def place(v, f, poly):
    """Fit the mesh's top view onto `poly` (metres about the outline centre)."""
    from shapely import affinity
    from shapely.geometry import MultiPoint
    p2 = v[:, [0, 2]].astype(float)
    foot = MultiPoint(p2[::max(1, len(p2) // 4000)]).convex_hull
    s = math.sqrt(poly.convex_hull.area / max(foot.area, 1e-9))
    c = np.array(poly.centroid.coords[0])
    best = (-1.0, 0, 1)
    for mir in (1, -1):
        fm = affinity.scale(affinity.scale(foot, xfact=mir, yfact=-1, origin=(0, 0)), s, s, origin=(0, 0))
        for th in range(0, 360, 5):
            g = affinity.rotate(fm, th, origin=(0, 0))
            g = affinity.translate(g, c[0] - g.centroid.x, c[1] - g.centroid.y)
            i = g.intersection(poly).area / max(g.union(poly).area, 1e-9)
            if i > best[0]:
                best = (i, th, mir)
    iou, th, mir = best
    e = p2[:, 0] * mir * s
    n = -p2[:, 1] * s
    a = math.radians(th)
    E = e * math.cos(a) - n * math.sin(a)
    N = e * math.sin(a) + n * math.cos(a)
    fe = affinity.rotate(affinity.scale(affinity.scale(foot, xfact=mir, yfact=-1, origin=(0, 0)),
                                        s, s, origin=(0, 0)), th, origin=(0, 0))
    E += c[0] - fe.centroid.x
    N += c[1] - fe.centroid.y
    H = (v[:, 1] - v[:, 1].min()) * s
    out = np.stack([E, H, -N], 1).astype(np.float32)        # x east, y up, z south
    return out, (f[:, ::-1] if mir < 0 else f), float(iou), int(th), float(H.max())


# --- clean shapes ------------------------------------------------------------
#
# A model rebuilt from one photograph comes out lumpy - walls that wander, a
# roof that undulates. Snapping its vertices onto the outline was tried and
# folds the mesh over itself. So a BUILDING is rebuilt from what is known
# about it instead: its straightened outline as perfectly flat walls, a flat
# roof at the measured height (the elevation survey where there is one, the
# model's own reading otherwise) wearing the real photograph of that roof,
# and a parapet. From the model only what clearly stands above the roof is
# kept - stair rooms, water tanks - lightly smoothed. Trees and vehicles keep
# the model's shape, smoothed, at their measured height.
PARAPET_M = 0.7
PARAPET_W = 0.18
ABOVE_ROOF_M = 0.6       # model parts this far above the roof are rooftop structures
SMOOTH = {"building": 4, "tree": 14, "vehicle": 10}
WALL_RGB = np.array([214, 206, 192], np.float32)


def _smooth(v, f, n):
    import trimesh
    m = trimesh.Trimesh(v, f, process=False)
    try:
        # Taubin rather than plain Laplacian: smooths without shrinking.
        trimesh.smoothing.filter_taubin(m, lamb=0.5, nu=-0.53, iterations=n)
    except Exception:
        pass
    return np.asarray(m.vertices, np.float32)


def _despeckle(v, f, col, rounds=2):
    """Average each vertex colour with its neighbours'."""
    import trimesh
    from scipy import sparse
    c = np.asarray(col, np.float32).copy()
    try:
        e = trimesh.Trimesh(v, f, process=False).edges_unique
        n = len(v)
        A = sparse.coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
                              shape=(n, n)).tocsr() + sparse.identity(n, format="csr")
        deg = np.asarray(A.sum(axis=1)).ravel()[:, None]
        for _ in range(rounds):
            c[:, :3] = (A @ c[:, :3]) / deg
    except Exception:
        pass
    return np.clip(c, 0, 255).astype(np.uint8)


def roof_level(v, f):
    """The commonest height of upward-facing area in the model's upper half."""
    import trimesh
    m = trimesh.Trimesh(v, f, process=False)
    H = v[:, 1]
    fn, fa = np.asarray(m.face_normals), np.asarray(m.area_faces)
    fh = H[f].mean(axis=1)
    up = (fn[:, 1] > 0.85) & (fh > 0.5 * max(H.max(), 1e-6))
    if not up.any():
        return float(np.percentile(H, 90))
    hist, edges = np.histogram(fh[up], bins=np.arange(0, H.max() + 0.2, 0.2), weights=fa[up])
    return float(edges[int(np.argmax(hist))] + 0.1)


def _tris(poly):
    """Triangles filling a polygon -> (N, 3, 2)."""
    import shapely
    t = shapely.constrained_delaunay_triangles(poly)
    out = [np.asarray(g.exterior.coords)[:3] for g in getattr(t, "geoms", [t])
           if g.geom_type == "Polygon" and poly.contains(g.representative_point())]
    return np.asarray(out, np.float64).reshape(-1, 3, 2)


def _face_up(tri3):
    """Order a triangle so its normal points up (+y)."""
    a, b, c = tri3
    return tri3 if np.cross(b - a, c - a)[1] >= 0 else tri3[[0, 2, 1]]


def _walls(ring, z0, z1, outward_of):
    """Vertical quads along a ring, facing away from `outward_of` (a point)."""
    pts = np.asarray(ring.coords)[:, :2]
    V, F = [], []
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        k = len(V)
        V += [[x0, z0, -y0], [x1, z0, -y1], [x1, z1, -y1], [x0, z1, -y0]]
        quad = [[k, k + 1, k + 2], [k, k + 2, k + 3]]
        # face away from the reference point
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        nx, ny = (y1 - y0), -(x1 - x0)                      # right-hand normal in plan
        if (nx * (mx - outward_of[0]) + ny * (my - outward_of[1])) < 0:
            quad = [[a, c, b] for a, b, c in quad]
        F += quad
    return np.asarray(V, np.float32), np.asarray(F, np.int64)


WALL_STEP_M = 0.4        # wall grid spacing: each point takes the model's facade colour


def _walls_grid(ring, z0, z1, outward_of, step=WALL_STEP_M):
    """Like _walls, but each face cut into a grid so it can carry a facade."""
    pts = np.asarray(ring.coords)[:, :2]
    V, F = [], []
    nz = max(1, int(math.ceil((z1 - z0) / step)))
    zs = np.linspace(z0, z1, nz + 1)
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        L = math.hypot(x1 - x0, y1 - y0)
        if L < 1e-6:
            continue
        nu = max(1, int(math.ceil(L / step)))
        ts = np.linspace(0, 1, nu + 1)
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        nx, ny = (y1 - y0), -(x1 - x0)
        flip = (nx * (mx - outward_of[0]) + ny * (my - outward_of[1])) < 0
        k0 = len(V)
        for z in zs:
            for t in ts:
                V.append([x0 + (x1 - x0) * t, z, -(y0 + (y1 - y0) * t)])
        w = nu + 1
        for j in range(nz):
            for i in range(nu):
                a, b = k0 + j * w + i, k0 + j * w + i + 1
                c, d = k0 + (j + 1) * w + i + 1, k0 + (j + 1) * w + i
                F += ([[a, c, b], [a, d, c]] if flip else [[a, b, c], [a, c, d]])
    return np.asarray(V, np.float32), np.asarray(F, np.int64)


def _facade(WV, v, col, k, roof_m, roof):
    """Colour each wall point from the nearest facade point of the model.

    The model's side surfaces are what it generated for the walls - window
    bands, colour patches, the facade. Its shape wanders, but its colours are
    the facade; taken onto the clean wall they keep both."""
    from scipy.spatial import cKDTree
    c = np.asarray(col, np.float32)[:, :3]
    vv = v.astype(np.float64).copy()
    vv[:, 1] = vv[:, 1] * k                                  # model at the measured height
    ok = c.max(axis=1) > 25                                  # faces the photo never saw are black
    if ok.sum() < 50:
        return None
    _, idx = cKDTree(vv[ok]).query(WV.astype(np.float64), k=4)
    return c[ok][idx].mean(axis=1)


# --- generated facades ------------------------------------------------------
#
# The drone photograph is taken straight down: it holds no wall at all, and
# the model's own walls are plain. So a building's walls are DRAWN from what
# is known about it - its outline, its measured height and so its floors -
# in the manner of the houses of the region: painted plaster, a window row
# per floor with a sunshade over each, grilles on the ground floor, a door
# on the longest side, floor-slab bands, a parapet band. The windows are
# placed, not observed, and the run's notes say so.
FLOOR_M = 3.1
FACADE_PX_M = 48                # texture pixels per metre of wall
PAINTS = [  # (weight, rgb) - plaster and the common house colours here
    (6, (232, 226, 212)), (4, (226, 218, 196)), (3, (214, 214, 210)), (2, (238, 222, 178)),
    (2, (240, 206, 170)), (1, (214, 230, 206)), (1, (204, 222, 236)), (1, (236, 208, 206)),
    (1, (246, 236, 200)), (1, (220, 200, 180))]


def facade_texture(segs, perim, top, roof, seed):
    """-> PIL image for the outer wall strip. `segs` is [(s0, s1)] in metres
    along the outline; the image runs the outline left to right, roof top up."""
    from PIL import Image, ImageDraw, ImageFilter
    rng = np.random.default_rng(seed)
    px = min(FACADE_PX_M, 8192.0 / max(perim, 1e-6))
    W, H = max(64, int(perim * px)), max(64, int(top * px))
    wts = np.array([w for w, _ in PAINTS], float)
    paint = np.array(PAINTS[rng.choice(len(PAINTS), p=wts / wts.sum())][1], float)
    # plaster with a faint mottle and a weathered foot
    base = np.ones((H, W, 3)) * paint
    noise = rng.normal(0, 1, (max(2, H // 24), max(2, W // 24), 1))
    noise = np.asarray(Image.fromarray(((noise[..., 0] + 3) * 40).clip(0, 255).astype(np.uint8))
                       .resize((W, H), Image.BICUBIC), float)[..., None] / 40 - 3
    base += noise * 3.5
    yy = np.arange(H)[:, None, None]
    foot = np.clip((yy - (H - 0.7 * px)) / (0.7 * px), 0, 1)
    base *= 1 - 0.18 * foot
    img = Image.fromarray(base.clip(0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    Y = lambda z: int((top - z) * px)               # height in metres -> image row
    floors = max(1, int(round(roof / FLOOR_M)))
    fh = roof / floors
    slab = tuple(int(c) for c in (paint * 0.86))
    for i in range(1, floors + 1):                   # floor slabs and the roof slab
        z = i * fh
        d.rectangle([0, Y(z), W, Y(z - 0.16)], fill=slab)
    d.rectangle([0, Y(top), W, Y(top - 0.08)], fill=tuple(int(c) for c in (paint * 1.03).clip(0, 255)))
    frame = (245, 245, 240) if rng.random() < 0.6 else (110, 78, 52)
    glass_top, glass_bot = np.array([70, 86, 100]), np.array([40, 48, 58])
    longest = max(range(len(segs)), key=lambda k: segs[k][1] - segs[k][0]) if segs else -1
    for k, (s0, s1) in enumerate(segs):
        L = s1 - s0
        if L < 1.6:
            continue
        n = max(1, int((L - 0.8) / 2.9))
        for fl in range(floors):
            z0 = fl * fh
            for j in range(n):
                xc = (s0 + (j + 0.5) * L / n) * px
                if fl == 0 and k == longest and j == n // 2:
                    # the door: wood or a steel shutter
                    dw, dh = 1.0, 2.1
                    col = (96, 64, 40) if rng.random() < 0.6 else (120, 124, 128)
                    d.rectangle([xc - dw / 2 * px, Y(z0 + dh), xc + dw / 2 * px, Y(z0 + 0.02)], fill=col)
                    d.rectangle([xc - dw / 2 * px, Y(z0 + dh + 0.12), xc + dw / 2 * px + 2, Y(z0 + dh)],
                                fill=slab)
                    continue
                ww, wh, sill = 1.1, 1.2, 0.9
                x0w, x1w = xc - ww / 2 * px, xc + ww / 2 * px
                yt, yb = Y(z0 + sill + wh), Y(z0 + sill)
                d.rectangle([x0w - 3, yt - 3, x1w + 3, yb + 3], fill=frame)
                for r in range(int(yt), int(yb) + 1):       # glass, darker toward the sill
                    t = (r - yt) / max(yb - yt, 1)
                    c = (glass_top * (1 - t) + glass_bot * t).astype(int)
                    d.line([x0w, r, x1w, r], fill=tuple(c))
                d.line([xc, yt, xc, yb], fill=frame, width=2)       # mullion
                if fl == 0:                                          # ground-floor grille
                    for gx in np.linspace(x0w, x1w, 7)[1:-1]:
                        d.line([gx, yt, gx, yb], fill=(60, 60, 60), width=1)
                # sunshade (chajja) and its shadow
                d.rectangle([x0w - 0.15 * px, Y(z0 + sill + wh + 0.22), x1w + 0.15 * px,
                             Y(z0 + sill + wh + 0.12)], fill=slab)
                d.rectangle([x0w - 2, yt - 2, x1w + 2, yt + int(0.12 * px)],
                            fill=tuple(int(c) for c in (glass_bot * 0.8)))
    return img.filter(ImageFilter.SMOOTH)


def _walls_textured(ring, z0, z1, outward_of):
    """Outer walls as one quad per side, UV-mapped along the outline into the
    facade strip. -> (V, F, UV, segments, perimeter)."""
    pts = np.asarray(ring.coords)[:, :2]
    V, F, UV, segs = [], [], [], []
    s = 0.0
    perim = float(ring.length)
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        L = math.hypot(x1 - x0, y1 - y0)
        if L < 1e-6:
            continue
        k = len(V)
        V += [[x0, z0, -y0], [x1, z0, -y1], [x1, z1, -y1], [x0, z1, -y0]]
        u0, u1 = s / perim, (s + L) / perim
        UV += [[u0, 0.0], [u1, 0.0], [u1, 1.0], [u0, 1.0]]
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        nx, ny = (y1 - y0), -(x1 - x0)
        quad = [[k, k + 1, k + 2], [k, k + 2, k + 3]]
        if (nx * (mx - outward_of[0]) + ny * (my - outward_of[1])) < 0:
            quad = [[a, c, b] for a, b, c in quad]
        F += quad
        segs.append((s, s + L))
        s += L
    return np.asarray(V, np.float32), np.asarray(F, np.int64), np.asarray(UV, np.float64), segs, perim


def clean_building(v, f, col, o, measured):
    """-> trimesh.Scene: flat walls on the outline, flat photo-textured roof
    at the measured height, parapet, and the model's rooftop structures."""
    import trimesh
    from PIL import Image
    from shapely.geometry import Point, Polygon

    poly = Polygon(o["poly"]).buffer(0)
    if poly.geom_type == "MultiPolygon":
        poly = max(poly.geoms, key=lambda q: q.area)
    roof_m = roof_level(v, f)
    roof = float(measured) if measured and measured > 1.8 else max(roof_m, 2.8)
    k = roof / max(roof_m, 0.5)
    c0 = (poly.centroid.x, poly.centroid.y)
    scene = trimesh.Scene()

    # Roof: the outline filled at roof height, wearing the drone photograph.
    tri = _tris(poly)
    if len(tri):
        RV = np.concatenate([_face_up(np.c_[t[:, 0], np.full(3, roof), -t[:, 1]]) for t in tri])
        RF = np.arange(len(RV)).reshape(-1, 3)
        x0, y0, x1, y1 = o["crop"]
        uv = np.c_[(RV[:, 0] - x0) / (x1 - x0), (-RV[:, 2] - y0) / (y1 - y0)]
        d = os.path.join(WORK, "crops", "%05d" % o["id"])
        img = Image.open(os.path.join(d, "roof.jpg") if os.path.exists(os.path.join(d, "roof.jpg"))
                         else os.path.join(d, "image.png")).convert("RGB")
        mat = trimesh.visual.material.PBRMaterial(baseColorTexture=img, metallicFactor=0.0,
                                                  roughnessFactor=0.95, doubleSided=True)
        scene.add_geometry(trimesh.Trimesh(RV, RF, visual=trimesh.visual.TextureVisuals(uv=uv, material=mat),
                                           process=False), geom_name="roof")

    # Walls in one colour: the model's own wall colour, kept near a plaster tone.
    m = trimesh.Trimesh(v, f, process=False)
    vn = np.asarray(m.vertex_normals)
    cc = np.asarray(col, np.float32)[:, :3]
    side = (np.abs(vn[:, 1]) < 0.3) & (cc.max(axis=1) > 20)
    wall = 0.8 * WALL_RGB + 0.2 * (np.median(cc[side], axis=0) if side.sum() > 20 else WALL_RGB)
    top = roof + PARAPET_M
    # Outer walls: the generated facade, one strip around the building.
    WV, WF, WUV, segs, perim = _walls_textured(poly.exterior, 0.0, top, c0)
    fac = facade_texture(segs, perim, top, roof, seed=int(o["id"]) * 7919 + 13)
    paint = np.asarray(fac.resize((1, 1)).getpixel((0, 0))[:3], np.float32)
    fmat = trimesh.visual.material.PBRMaterial(baseColorTexture=fac, metallicFactor=0.0,
                                               roughnessFactor=0.9, doubleSided=True)
    scene.add_geometry(trimesh.Trimesh(WV, WF, visual=trimesh.visual.TextureVisuals(uv=WUV, material=fmat),
                                       process=False), geom_name="walls_facade")
    # Parapet inside and its coping, in the same paint.
    parts = []
    inner = poly.buffer(-PARAPET_W, join_style=2)
    if not inner.is_empty and inner.geom_type == "Polygon" and inner.area > 4:
        IV, IF = _walls(inner.exterior, roof, top, c0)
        parts.append((IV, IF[:, ::-1]))
        cap = _tris(poly.difference(inner))
        if len(cap):
            CV = np.concatenate([_face_up(np.c_[t[:, 0], np.full(3, top), -t[:, 1]]) for t in cap])
            parts.append((CV.astype(np.float32), np.arange(len(CV)).reshape(-1, 3)))
    if parts:
        V, F, off = [], [], 0
        for pv, pf in parts:
            V.append(pv); F.append(pf + off); off += len(pv)
        V, F = np.concatenate(V), np.concatenate(F)
        shade = np.clip(paint * 0.97, 0, 255).astype(np.uint8)
        scene.add_geometry(trimesh.Trimesh(V, F, vertex_colors=np.tile(np.r_[shade, 255], (len(V), 1)),
                                           process=False), geom_name="walls_parapet")

    # Rooftop structures from the model: faces wholly above the roof, inside
    # the parapet, raised to sit on the measured roof.
    H = v[:, 1]
    keep = np.all(H[f] > roof_m + ABOVE_ROOF_M, axis=1)
    if keep.any() and not inner.is_empty:
        cen = v[f[keep]].mean(axis=1)
        ins = np.array([inner.contains(Point(x, -z)) for x, _, z in cen])
        sel = np.where(keep)[0][ins]
        if len(sel) > 30:
            used, inv = np.unique(f[sel].ravel(), return_inverse=True)
            sv = v[used].astype(np.float64).copy()
            sv[:, 1] = roof + (sv[:, 1] - roof_m) * min(k, 1.5)
            sf = inv.reshape(-1, 3)
            sv = _smooth(sv, sf, 3)
            sc = _despeckle(sv, sf, np.asarray(col)[used])
            scene.add_geometry(trimesh.Trimesh(sv, sf, vertex_colors=sc, process=False),
                               geom_name="rooftop")
    return scene, roof


def clean_other(v, f, col, cls, measured):
    """Trees and vehicles: the model's shape, smoothed, at the measured height."""
    import trimesh
    v = _smooth(v, f, SMOOTH.get(cls, 8)).astype(np.float64)
    H = v[:, 1] - v[:, 1].min()
    if cls == "tree" and measured and measured > 1.5 and H.max() > 0.3:
        H = H * (float(measured) / H.max())
    v[:, 1] = H
    m = trimesh.Trimesh(v, f, vertex_colors=_despeckle(v, f, col), process=False)
    s = trimesh.Scene(); s.add_geometry(m, geom_name=cls)
    return s, float(H.max())


def as_modelled(v, f, col, o, measured):
    """The model's own shape and colours - the look of the first city test -
    smoothed a little, at the measured height, with every upward-facing
    surface wearing the drone photograph at full resolution so the top view
    is the real roof, canopy or vehicle rather than the model's reading of it."""
    import trimesh
    from PIL import Image
    cls = o["cls"]
    roof_m = roof_level(v, f) if cls == "building" else float(v[:, 1].max() - v[:, 1].min())
    k = (float(measured) / max(roof_m, 0.5)) if measured and measured > 1.5 else 1.0
    if cls == "vehicle":
        k = 1.0
    v = _smooth(v, f, SMOOTH.get(cls, 4) if cls != "building" else 3).astype(np.float64)
    v[:, 1] = (v[:, 1] - v[:, 1].min()) * min(max(k, 0.5), 6.0)
    col = _despeckle(v, f, col)
    m = trimesh.Trimesh(v, f, process=False)
    up = np.asarray(m.face_normals)[:, 1] > 0.55
    s = trimesh.Scene()
    d = os.path.join(WORK, "crops", "%05d" % o["id"])
    tex = os.path.join(d, "roof.jpg")
    if up.sum() > 10 and os.path.exists(tex) and o.get("crop"):
        # The top: planar UVs straight down into the full-resolution photo.
        used, inv = np.unique(f[up].ravel(), return_inverse=True)
        tv = v[used]
        x0, y0, x1, y1 = o["crop"]
        uv = np.c_[(tv[:, 0] - x0) / (x1 - x0), (-tv[:, 2] - y0) / (y1 - y0)]
        img = Image.open(tex).convert("RGB")
        mat = trimesh.visual.material.PBRMaterial(baseColorTexture=img, metallicFactor=0.0,
                                                  roughnessFactor=0.95, doubleSided=True)
        s.add_geometry(trimesh.Trimesh(tv, inv.reshape(-1, 3),
                                       visual=trimesh.visual.TextureVisuals(uv=uv, material=mat),
                                       process=False), geom_name="top")
        rest = ~up
    else:
        rest = np.ones(len(f), bool)
    if rest.any():
        used, inv = np.unique(f[rest].ravel(), return_inverse=True)
        s.add_geometry(trimesh.Trimesh(v[used], inv.reshape(-1, 3), vertex_colors=col[used],
                                       process=False), geom_name="sides")
    return s, float(v[:, 1].max())


# Sampling steps for the model's two stages. Its default is 25 each; fewer is
# faster at a small cost in detail. Falls back to the default call if the
# pipeline does not take the setting.
STEPS = int(os.environ.get("SCENE3D_STEPS", "15"))
_RUN_KW = None


def run_model(inf, image, mask):
    global _RUN_KW
    if STEPS and _RUN_KW is not False:
        try:
            import inspect
            if _RUN_KW is None:
                sig = inspect.signature(inf._pipeline.run).parameters
                kw = dict(stage1_only=False, with_mesh_postprocess=False, with_texture_baking=False,
                          with_layout_postprocess=False, use_vertex_color=True,
                          stage1_inference_steps=STEPS, pointmap=None)
                for name in ("stage2_inference_steps", "slat_inference_steps", "inference_steps"):
                    if name in sig:
                        kw[name] = STEPS
                _RUN_KW = {k: v for k, v in kw.items() if k in sig}
                log("sampling with %d steps: %s" % (STEPS, sorted(_RUN_KW)))
            return inf._pipeline.run(inf.merge_mask_to_rgba(image, mask), None, 42, **_RUN_KW)
        except Exception as e:
            log("fewer-steps call refused (%s); using the default" % e)
            _RUN_KW = False
    return inf(image, mask, seed=42)


CLAIM_STALE_S = 900      # a claim older than this belongs to a worker that died


def _claim(oid):
    """Take an object off the shared list. -> True if this worker has it."""
    lock = os.path.join(MODELS, "%05d.lock" % oid)
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode()); os.close(fd)
        return True
    except FileExistsError:
        try:
            if time.time() - os.path.getmtime(lock) > CLAIM_STALE_S:
                os.remove(lock)                      # its worker is gone; take it over
                return _claim(oid)
        except OSError:
            pass
        return False


def _is_oom(e):
    t = (type(e).__name__ + " " + str(e)).lower()
    return "out of memory" in t or "outofmemory" in t or "cuda error: out of memory" in t


def build():
    """Model objects from the shared list until none is left.

    The cards are shared with other people. Running out of memory part-way is
    therefore not a failure of the object: the worker frees what it holds,
    waits and tries the same object again. Only an error that is not about
    memory marks an object as not modellable.
    """
    import torch
    from shapely.geometry import Polygon
    os.chdir(REPO)
    sys.path.insert(0, os.path.join(REPO, "notebook"))
    from inference import Inference, load_image, load_single_mask

    objs = [o for o in json.load(open(os.path.join(WORK, "objects.json")))["objects"] if o.get("model")]
    try:
        inf = Inference(os.path.join(REPO, "checkpoints", "hf", "pipeline.yaml"), compile=False)
    except Exception as e:
        if _is_oom(e):
            log("NO_ROOM: the card filled up while loading - the job will start another worker later")
            sys.exit(3)
        raise
    log("worker ready, %d objects on the list" % len(objs))
    done, t0 = 0, time.time()
    for o in objs:
        dst = os.path.join(MODELS, "%05d.glb" % o["id"])
        if os.path.exists(dst[:-4] + ".json") or os.path.exists(dst[:-4] + ".err"):
            continue
        if not _claim(o["id"]):
            continue
        d = os.path.join(WORK, "crops", "%05d" % o["id"])
        t, wait = time.time(), 15
        while True:
            try:
                out = run_model(inf, load_image(os.path.join(d, "image.png")), load_single_mask(d, index=0))
                v, f, col = lighten(as_mesh(out["glb"]), FACES.get(o["cls"], 3000))
                poly = Polygon(o["poly"])
                w, ff, iou, th, h = place(v, f, poly)
                asm, h = as_modelled(w, ff, col, o, o.get("h_meas"))
                if o["cls"] == "building":
                    # Realistic by default; the model as it came out is kept
                    # beside it for the map's "As modelled" switch.
                    real, h = clean_building(w, ff, col, o, o.get("h_meas"))
                    real.export(dst, file_type="glb")
                    asm.export(dst[:-4] + "_m.glb", file_type="glb")
                else:
                    asm.export(dst, file_type="glb")
                # The .json is written last: the server counts a model as
                # made only when both files exist.
                with open(dst[:-4] + ".json", "w") as fh:
                    json.dump({"id": o["id"], "cls": o["cls"], "lon": o["lon"], "lat": o["lat"],
                               "height_m": round(h, 2),
                               "height_source": "survey" if o.get("h_meas") else "model",
                               "fit_iou": round(iou, 3), "rot_deg": th,
                               "faces": int(len(ff)), "secs": round(time.time() - t, 1)}, fh)
                done += 1
                if done == 1:
                    log("first model done, GPU peak %.1f GB" % (torch.cuda.max_memory_allocated() / 2**30))
                if done % 10 == 0:
                    log("%d done, %.1f s each" % (done, (time.time() - t0) / done))
                break
            except Exception as e:
                if _is_oom(e):
                    # Someone else is using the card. Give back what we hold
                    # and wait - longer each time, up to a minute.
                    try:
                        del out
                    except Exception:
                        pass
                    torch.cuda.empty_cache()
                    log("card full on object %d - waiting %d s and trying again" % (o["id"], wait))
                    with open(os.path.join(WORK, "waiting.flag"), "w") as fh:
                        fh.write(str(time.time()))
                    time.sleep(wait)
                    wait = min(60, wait * 2)
                    continue
                with open(dst[:-4] + ".err", "w") as fh:
                    fh.write(traceback.format_exc())
                log("object %d could not be modelled: %s" % (o["id"], e))
                break
        try:
            os.remove(os.path.join(MODELS, "%05d.lock" % o["id"]))
        except OSError:
            pass
    log("WORKER_DONE")


def _grade(x, lo, span):
    """The shared colour grade on 0..1 RGB: stretch, a little saturation, gamma."""
    x = np.clip((x - lo) / span, 0, 1)
    L = (x @ np.array([0.299, 0.587, 0.114], np.float32))[..., None]
    return np.clip(L + (x - L) * 1.25, 0, 1) ** 0.92


def enhance():
    """One colour grade across the whole scene, once every model is in:
    a shared contrast stretch, a little more saturation, a touch of gamma -
    on the models' own colours and on the roof photographs alike. Shared, so
    a roof does not change brightness from one building to the next."""
    import trimesh
    from PIL import Image
    files = sorted(n for n in os.listdir(MODELS) if n.endswith(".glb"))
    if not files:
        return
    scenes, sample = {}, []
    for n in files:
        sc = trimesh.load(os.path.join(MODELS, n), process=False)
        if not isinstance(sc, trimesh.Scene):
            sc = trimesh.Scene(sc)
        scenes[n] = sc
        for gname, g in sc.geometry.items():
            if "walls" in str(gname):
                continue                                      # drawn walls do not vote
            vis = g.visual
            if getattr(vis, "kind", None) == "vertex":
                c = np.asarray(vis.vertex_colors)[:, :3].astype(np.float32) / 255.0
                sample.append(c[np.any(c > 0.06, axis=1)][::9])
            elif getattr(vis, "kind", None) == "texture":
                img = getattr(vis.material, "baseColorTexture", None)
                if img is not None:
                    a = np.asarray(img.convert("RGB"), np.float32)[::16, ::16].reshape(-1, 3) / 255.0
                    sample.append(a)
    s = np.concatenate(sample) if sample else np.full((1, 3), 0.5, np.float32)
    lum = s @ np.array([0.299, 0.587, 0.114], np.float32)
    lo, hi = float(np.percentile(lum, 2)), float(np.percentile(lum, 98))
    span = max(hi - lo, 0.15)
    for n, sc in scenes.items():
        for gname, g in sc.geometry.items():
            vis = g.visual
            if getattr(vis, "kind", None) == "vertex":
                c = np.asarray(vis.vertex_colors)[:, :3].astype(np.float32) / 255.0
                x = _grade(c, lo, span)
                if "walls" in str(gname):
                    x = 0.4 * x + 0.6 * c                    # paint stays paint
                x[np.all(c < 0.03, axis=1)] = 0.78           # unseen faces -> wall plaster
                g.visual.vertex_colors = np.c_[(x * 255).astype(np.uint8),
                                               np.full(len(x), 255, np.uint8)]
            elif getattr(vis, "kind", None) == "texture":
                if "facade" in str(gname):
                    continue                                  # drawn, already in its colours
                mat = vis.material
                img = getattr(mat, "baseColorTexture", None)
                if img is not None:
                    a = np.asarray(img.convert("RGB"), np.float32) / 255.0
                    mat.baseColorTexture = Image.fromarray((_grade(a, lo, span) * 255).astype(np.uint8))
        tmp = os.path.join(MODELS, n + ".tmp")
        sc.export(tmp, file_type="glb")
        os.replace(tmp, os.path.join(MODELS, n))
    with open(os.path.join(MODELS, "enhanced.json"), "w") as fh:
        json.dump({"version": 2, "models": len(files), "stretch": [lo, hi]}, fh)
    log("ENHANCED", len(files))


if __name__ == "__main__":
    os.makedirs(MODELS, exist_ok=True)
    if MODE == "build":
        build()
    elif MODE == "enhance":
        enhance()
