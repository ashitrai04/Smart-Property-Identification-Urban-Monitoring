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

    def score(fm, th):
        g = affinity.rotate(fm, th, origin=(0, 0))
        g = affinity.translate(g, c[0] - g.centroid.x, c[1] - g.centroid.y)
        return g.intersection(poly).area / max(g.union(poly).area, 1e-9)

    # Coarse every 10 degrees, then every degree around the best: fewer
    # evaluations than a 5-degree sweep, and a finer angle.
    fms = {mir: affinity.scale(affinity.scale(foot, xfact=mir, yfact=-1, origin=(0, 0)), s, s,
                               origin=(0, 0)) for mir in (1, -1)}
    for mir, fm in fms.items():
        for th in range(0, 360, 10):
            i = score(fm, th)
            if i > best[0]:
                best = (i, th, mir)
    b_iou, b_th, b_mir = best
    for th in range(b_th - 6, b_th + 7):
        i = score(fms[b_mir], th % 360)
        if i > best[0]:
            best = (i, th % 360, b_mir)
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


# --- trees and vehicles, built from their measurements -----------------------
#
# From straight above, a tree is a canopy and a vehicle is a roof: a model
# rebuilt from that view gave flat mats for trees and floating blobs for
# cars. So they are built here instead - CPU only, in a second or so each -
# from what was detected and measured: the crown outline and the surveyed
# height for a tree, the footprint's size and long axis for a vehicle. Each
# still wears the drone photograph: a crown its real canopy, a vehicle the
# real colour of its paint.

def _top_photo(o):
    """-> (PIL image, crop box) or (None, None)."""
    from PIL import Image
    p = os.path.join(WORK, "crops", "%05d" % o["id"], "roof.jpg")
    if not os.path.exists(p) or not o.get("crop"):
        return None, None
    return Image.open(p).convert("RGB"), o["crop"]


def _photo_colour(o, poly, inset=0.25):
    """Median colour of the photograph inside the outline."""
    from PIL import Image, ImageDraw
    img, crop = _top_photo(o)
    if img is None:
        return None
    x0, y0, x1, y1 = crop
    W, H = img.size
    q = poly.buffer(-inset) if poly.buffer(-inset).area > 0.3 else poly
    ring = [((x - x0) / (x1 - x0) * W, (y1 - y) / (y1 - y0) * H) for x, y in q.exterior.coords]
    m = Image.new("L", (W, H), 0)
    ImageDraw.Draw(m).polygon(ring, fill=255)
    a = np.asarray(img)[np.asarray(m) > 0]
    return np.median(a, axis=0) if len(a) > 20 else None


def _planar_uv(V, crop):
    x0, y0, x1, y1 = crop
    return np.c_[(V[:, 0] - x0) / (x1 - x0), (-V[:, 2] - y0) / (y1 - y0)]


def make_tree(o):
    """Trunk and a clumpy crown shaped by the detected outline, at the
    surveyed height where there is one, wearing the photographed canopy."""
    import trimesh
    from shapely.geometry import Polygon
    poly = Polygon(o["poly"]).buffer(0)
    r = max(0.8, math.sqrt(poly.area / math.pi))
    H = float(o["h_meas"]) if o.get("h_meas") and o["h_meas"] > 1.8 else float(np.clip(2.2 + 1.5 * r, 3.0, 14.0))
    base = max(1.2, H * 0.32)
    rect = poly.minimum_rotated_rectangle
    xy = np.asarray(rect.exterior.coords)[:4]
    e1, e2 = xy[1] - xy[0], xy[2] - xy[1]
    a, b = max(np.linalg.norm(e1), 0.6), max(np.linalg.norm(e2), 0.6)
    ang = math.atan2(e1[1], e1[0])
    rng = np.random.default_rng(int(o["id"]) * 31 + 7)
    lumps = []
    cz = base + (H - base) / 2
    for k in range(1 + min(4, int(r / 1.5))):
        sp = trimesh.creation.icosphere(subdivisions=3)
        rr = 1.0 if k == 0 else rng.uniform(0.45, 0.7)
        off = np.zeros(3) if k == 0 else np.r_[rng.uniform(-0.45, 0.45), rng.uniform(-0.25, 0.25),
                                               rng.uniform(-0.45, 0.45)]
        v = sp.vertices.copy()
        # a leafy surface: low-frequency bumps along the normal
        dirs = rng.normal(size=(6, 3)); dirs /= np.linalg.norm(dirs, axis=1)[:, None]
        bump = sum(np.sin(v @ d * rng.uniform(3, 6) + rng.uniform(0, 6)) for d in dirs) / 6
        v = v * (1 + 0.10 * bump)[:, None]
        v = v * rr + off
        lumps.append(trimesh.Trimesh(v, sp.faces, process=False))
    crown = trimesh.util.concatenate(lumps)
    V = crown.vertices.copy()
    V[:, 0] *= a / 2; V[:, 2] *= b / 2; V[:, 1] *= (H - base) / 2
    ca, sa = math.cos(ang), math.sin(ang)
    E, N = V[:, 0] * ca - V[:, 2] * sa, V[:, 0] * sa + V[:, 2] * ca   # plan rotation (x=east, z=north here)
    c = poly.centroid
    V = np.c_[E + c.x, V[:, 1] + cz, -(N + c.y)]
    scene = trimesh.Scene()
    img, crop = _top_photo(o)
    if img is not None:
        # Only the canopy itself: outside the crown outline the photograph is
        # ground, so it is replaced by the canopy's own median colour and the
        # crown's flanks do not pick up the road beside the tree.
        from PIL import Image, ImageDraw
        Wp, Hp = img.size
        x0, y0, x1, y1 = crop
        ring = [((x - x0) / (x1 - x0) * Wp, (y1 - y) / (y1 - y0) * Hp)
                for x, y in poly.buffer(0.3).exterior.coords]
        m = Image.new("L", (Wp, Hp), 0)
        ImageDraw.Draw(m).polygon(ring, fill=255)
        a = np.asarray(img).copy()
        inside = np.asarray(m) > 0
        if inside.sum() > 20:
            leaf = np.median(a[inside], axis=0)
            a[~inside] = leaf.astype(np.uint8)
            img = Image.fromarray(a)
        mat = trimesh.visual.material.PBRMaterial(baseColorTexture=img, metallicFactor=0.0,
                                                  roughnessFactor=1.0, doubleSided=True)
        scene.add_geometry(trimesh.Trimesh(V, crown.faces, visual=trimesh.visual.TextureVisuals(
            uv=_planar_uv(V, crop), material=mat), process=False), geom_name="crown")
    else:
        scene.add_geometry(trimesh.Trimesh(V, crown.faces, vertex_colors=[70, 120, 60, 255],
                                           process=False), geom_name="crown")
    tr = 0.10 + 0.035 * r
    trunk = trimesh.creation.cylinder(radius=tr, height=base + 0.4, sections=10)
    tv = trunk.vertices.copy()
    tv = np.c_[tv[:, 0] + c.x, tv[:, 2] + (base + 0.4) / 2, -(tv[:, 1] + c.y)]
    scene.add_geometry(trimesh.Trimesh(tv, trunk.faces, vertex_colors=[96, 72, 52, 255], process=False),
                       geom_name="trunk")
    return scene, H


def _box(cx, cy, cz, L, W, Hh, ang, rgb, taper=0.0):
    """A box (or with `taper`, a trapezoid in profile) in plan rotation `ang`,
    returned in the viewer frame (east, up, south)."""
    import trimesh
    hl, hw = L / 2, W / 2
    t = taper * hl
    bot = [(-hl, -hw), (hl, -hw), (hl, hw), (-hl, hw)]
    top = [(-hl + t, -hw), (hl - t, -hw), (hl - t, hw), (-hl + t, hw)]
    P = [(x, y, 0.0) for x, y in bot] + [(x, y, Hh) for x, y in top]
    ca, sa = math.cos(ang), math.sin(ang)
    V = np.array([[cx + x * ca - y * sa, cz + z, -(cy + x * sa + y * ca)] for x, y, z in P], np.float64)
    F = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                  [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
    m = trimesh.Trimesh(V, F, process=False)
    m.fix_normals()
    m.visual.vertex_colors = np.tile(np.r_[np.clip(rgb, 0, 255), 255], (8, 1)).astype(np.uint8)
    return m


def make_vehicle(o):
    """A car or a truck on the detected footprint, along its long axis, in
    the colour of the vehicle in the photograph."""
    import trimesh
    from shapely.geometry import Polygon
    poly = Polygon(o["poly"]).buffer(0)
    rect = poly.minimum_rotated_rectangle
    xy = np.asarray(rect.exterior.coords)[:4]
    e1, e2 = xy[1] - xy[0], xy[2] - xy[1]
    if np.linalg.norm(e2) > np.linalg.norm(e1):
        e1, e2 = e2, e1
    L = float(np.clip(np.linalg.norm(e1), 3.0, 12.0))
    W = float(np.clip(np.linalg.norm(e2), 1.4, 2.6))
    ang = math.atan2(e1[1], e1[0])
    c = rect.centroid
    paint = _photo_colour(o, poly)
    paint = np.array([150, 150, 155], float) if paint is None else np.asarray(paint, float)
    glass = np.array([38, 46, 56], float)
    dark = np.array([28, 28, 30], float)
    ca, sa = math.cos(ang), math.sin(ang)
    at = lambda u: (c.x + u * ca, c.y + u * sa)            # a point along the long axis
    parts = []
    if L <= 5.6:                                           # a car
        wr, body_lo, body_h, cab_h = 0.32, 0.28, 0.55, 0.52
        parts.append(_box(c.x, c.y, body_lo, L, W, body_h, ang, paint, taper=0.06))
        cx, cy = at(-0.06 * L)
        parts.append(_box(cx, cy, body_lo + body_h, 0.52 * L, 0.88 * W, cab_h, ang, glass, taper=0.28))
        cx, cy = at(-0.06 * L)
        parts.append(_box(cx, cy, body_lo + body_h + cab_h - 0.04, 0.30 * L, 0.80 * W, 0.05, ang, paint))
        axles = (0.33 * L, -0.33 * L)
    else:                                                  # a truck or a bus
        wr = 0.48
        cab_l = min(2.2, 0.28 * L)
        hx, hy = at(L / 2 - cab_l / 2)
        parts.append(_box(hx, hy, 0.45, cab_l, W, 2.0, ang, paint, taper=0.05))
        wx, wy = at(L / 2 - 0.05)
        parts.append(_box(wx, wy, 1.4, 0.1, 0.85 * W, 0.8, ang, glass))
        bx, by = at(-cab_l / 2)
        parts.append(_box(bx, by, 0.5, L - cab_l - 0.15, W, 2.5, ang, paint * 0.92))
        axles = (L / 2 - 0.7, -L / 2 + 1.0)
    for u in axles:                                        # four wheels
        for side in (-1, 1):
            wx, wy = at(u)
            wx, wy = wx - side * (W / 2 - 0.12) * sa, wy + side * (W / 2 - 0.12) * ca
            cyl = trimesh.creation.cylinder(radius=wr, height=0.24, sections=16)
            v = cyl.vertices.copy()                        # axis along the vehicle's width
            v = np.c_[v[:, 0], v[:, 2], v[:, 1]]           # cylinder axis z -> plan y
            px, py = v[:, 0], v[:, 1]
            E, N = px * ca - py * sa, px * sa + py * ca
            V = np.c_[E + wx, v[:, 2] + wr, -(N + wy)]
            m = trimesh.Trimesh(V, cyl.faces, process=False)
            m.visual.vertex_colors = np.tile(np.r_[dark, 255], (len(V), 1)).astype(np.uint8)
            parts.append(m)
    scene = trimesh.Scene()
    scene.add_geometry(trimesh.util.concatenate(parts), geom_name="vehicle")
    return scene, max(p.vertices[:, 1].max() for p in parts)


def plain_model(v, f, col):
    """The 3D model exactly as it came out, fitted to its outline."""
    import trimesh
    s = trimesh.Scene()
    s.add_geometry(trimesh.Trimesh(v, f, vertex_colors=col, process=False), geom_name="model")
    return s, float(v[:, 1].max())


FENCE_POST_GAP = 2.5
FENCE_H = 1.5


def make_fence(o):
    """An open plot's boundary fence: concrete posts every 2.5 m and three
    strands of wire between them, as these plots are usually fenced."""
    import trimesh
    from shapely.geometry import Polygon
    poly = Polygon(o["poly"]).buffer(0)
    if poly.geom_type == "MultiPolygon":
        poly = max(poly.geoms, key=lambda q: q.area)
    ring = poly.exterior
    L = ring.length
    n = max(4, int(math.ceil(L / FENCE_POST_GAP)))
    post_rgb = np.array([186, 182, 172], float)
    wire_rgb = np.array([88, 86, 82], float)
    parts = []
    pts = [ring.interpolate(L * k / n) for k in range(n)]
    for p in pts:                                          # posts
        parts.append(_box(p.x, p.y, 0.0, 0.14, 0.14, FENCE_H + 0.1, 0.0, post_rgb))
    for k in range(n):                                     # three strands per bay
        a, b = pts[k], pts[(k + 1) % n]
        seg = math.hypot(b.x - a.x, b.y - a.y)
        if seg < 0.05:
            continue
        ang = math.atan2(b.y - a.y, b.x - a.x)
        mx, my = (a.x + b.x) / 2, (a.y + b.y) / 2
        for z in (0.45, 0.95, 1.45):
            parts.append(_box(mx, my, z, seg, 0.025, 0.025, ang, wire_rgb))
    s = trimesh.Scene()
    s.add_geometry(trimesh.util.concatenate(parts), geom_name="fence")
    return s, FENCE_H + 0.1


GROUND_RELIEF = {"grass": 0.28, "field": 0.5}     # metres of uneven vegetation


def make_ground(o):
    """Grassland or a field as living ground cover: the outline filled with a
    gently uneven surface - higher in the middle, down to the ground at the
    edge - wearing the photograph of that very ground, a touch greener."""
    import shapely
    import trimesh
    from PIL import Image, ImageEnhance
    from shapely.geometry import MultiPoint, Polygon
    poly = Polygon(o["poly"]).buffer(0)
    if poly.geom_type == "MultiPolygon":
        poly = max(poly.geoms, key=lambda q: q.area)
    step = max(0.75, math.sqrt(poly.area / 6000.0))
    rng = np.random.default_rng(int(o["id"]) * 13 + 5)
    x0, y0, x1, y1 = poly.bounds
    gx, gy = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step))
    gx = gx.ravel() + rng.uniform(-0.3, 0.3, gx.size) * step
    gy = gy.ravel() + rng.uniform(-0.3, 0.3, gy.size) * step
    inside = shapely.contains_xy(poly, gx, gy)
    ring = poly.exterior
    nb = max(8, int(ring.length / step))
    edge = np.array([ring.interpolate(ring.length * k / nb).coords[0] for k in range(nb)])
    pts = np.r_[np.c_[gx[inside], gy[inside]], edge]
    tris = shapely.delaunay_triangles(MultiPoint(pts))
    T = [np.asarray(t.exterior.coords)[:3] for t in getattr(tris, "geoms", [])
         if poly.contains(t.representative_point())]
    if not T:
        raise ValueError("ground outline too small to fill")
    T = np.asarray(T)                                    # (n, 3, 2)
    flat = np.round(T.reshape(-1, 2), 4)
    uniq, inv = np.unique(flat, axis=0, return_inverse=True)
    F = inv.reshape(-1, 3)
    E, N = uniq[:, 0], uniq[:, 1]
    d = shapely.distance(shapely.points(E, N), ring)
    amp = GROUND_RELIEF.get(o["cls"], 0.3)
    dirs = rng.normal(size=(5, 2))
    noise = sum(np.sin(E * a + N * b + rng.uniform(0, 6)) for a, b in dirs * 0.9) / 5
    H = amp * (0.55 + 0.45 * noise) * np.clip(d / 1.5, 0, 1) + 0.03
    V = np.c_[E, H, -N]
    # faces up
    m = trimesh.Trimesh(V, F, process=False)
    if np.mean(m.face_normals[:, 1]) < 0:
        F = F[:, ::-1]
    scene = trimesh.Scene()
    img, crop = _top_photo(o)
    if img is not None:
        img = ImageEnhance.Color(img).enhance(1.25)
        mat = trimesh.visual.material.PBRMaterial(baseColorTexture=img, metallicFactor=0.0,
                                                  roughnessFactor=1.0, doubleSided=True)
        scene.add_geometry(trimesh.Trimesh(V, F, visual=trimesh.visual.TextureVisuals(
            uv=_planar_uv(V, crop), material=mat), process=False), geom_name="ground")
    else:
        scene.add_geometry(trimesh.Trimesh(V, F, vertex_colors=[96, 140, 70, 255], process=False),
                           geom_name="ground")
    return scene, float(H.max())


def props():
    """Build every tree and vehicle. No GPU, no wait."""
    objs = [o for o in json.load(open(os.path.join(WORK, "objects.json")))["objects"]
            if o.get("how") in ("measured", "fence", "ground")]
    log("building %d fences, ground covers, trees and vehicles" % len(objs))
    for o in objs:
        dst = os.path.join(MODELS, "%05d.glb" % o["id"])
        if os.path.exists(dst[:-4] + ".json"):
            continue
        t = time.time()
        try:
            if o.get("how") == "fence":
                scene, h = make_fence(o)
            elif o.get("how") == "ground":
                scene, h = make_ground(o)
            elif o["cls"] == "tree":
                scene, h = make_tree(o)
            else:
                scene, h = make_vehicle(o)
            scene.export(dst, file_type="glb")
            with open(dst[:-4] + ".json", "w") as fh:
                json.dump({"id": o["id"], "cls": o["cls"], "lon": o["lon"], "lat": o["lat"],
                           "height_m": round(float(h), 2),
                           "height_source": "survey" if o.get("h_meas") else "estimate",
                           "built": "measured", "secs": round(time.time() - t, 2)}, fh)
        except Exception as e:
            with open(dst[:-4] + ".err", "w") as fh:
                fh.write(traceback.format_exc())
            log("object %d could not be built: %s" % (o["id"], e))
    log("PROPS_DONE")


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
    """Model objects from the shared list until it is finished and empty.

    The list grows while the job's other detectors run, so the worker keeps
    the model loaded and looks again rather than exiting. The GPU and the CPU
    work in parallel: while the next object is generated, the previous one is
    fitted, cleaned and saved in a side thread.

    The cards are shared with other people. Running out of memory part-way is
    not a failure of the object: the worker frees what it holds, waits and
    tries the same object again. Only an error that is not about memory
    marks an object as not modellable.
    """
    import torch
    from concurrent.futures import ThreadPoolExecutor
    from shapely.geometry import Polygon
    os.chdir(REPO)
    sys.path.insert(0, os.path.join(REPO, "notebook"))
    from inference import Inference, load_image, load_single_mask

    final = os.path.join(WORK, "objects.final")

    def listing():
        try:
            return [o for o in json.load(open(os.path.join(WORK, "objects.json")))["objects"]
                    if o.get("how") == "sam3d"]
        except (OSError, ValueError):
            return []

    if not listing() and os.path.exists(final):
        log("WORKER_DONE")
        return
    try:
        inf = Inference(os.path.join(REPO, "checkpoints", "hf", "pipeline.yaml"), compile=False)
    except Exception as e:
        if _is_oom(e):
            log("NO_ROOM: the card filled up while loading - the job will start another worker later")
            sys.exit(3)
        raise
    log("worker ready")
    stats = {"done": 0, "t0": time.time()}

    def finish(o, out, t):
        """CPU half: fit, clean, save. Runs beside the next generation."""
        dst = os.path.join(MODELS, "%05d.glb" % o["id"])
        try:
            v, f, col = lighten(as_mesh(out["glb"]), FACES.get(o["cls"], 3000))
            w, ff, iou, th, h = place(v, f, Polygon(o["poly"]))
            scene, h = plain_model(w, ff, col)
            scene.export(dst, file_type="glb")
            if o["cls"] == "building":
                real, _ = clean_building(w, ff, col, o, o.get("h_meas"))
                real.export(dst[:-4] + "_r.glb", file_type="glb")
            with open(dst[:-4] + ".json", "w") as fh:
                json.dump({"id": o["id"], "cls": o["cls"], "lon": o["lon"], "lat": o["lat"],
                           "height_m": round(h, 2),
                           "height_source": "survey" if o.get("h_meas") else "model",
                           "fit_iou": round(iou, 3), "rot_deg": th,
                           "faces": int(len(ff)), "secs": round(time.time() - t, 1)}, fh)
            stats["done"] += 1
            if stats["done"] % 10 == 0:
                log("%d done, %.1f s each" % (stats["done"], (time.time() - stats["t0"]) / stats["done"]))
        except Exception as e:
            with open(dst[:-4] + ".err", "w") as fh:
                fh.write(traceback.format_exc())
            log("object %d could not be finished: %s" % (o["id"], e))
        finally:
            try:
                os.remove(os.path.join(MODELS, "%05d.lock" % o["id"]))
            except OSError:
                pass

    pool = ThreadPoolExecutor(max_workers=1)
    pending = None
    while True:
        took = False
        for o in listing():
            dst = os.path.join(MODELS, "%05d.glb" % o["id"])
            if os.path.exists(dst[:-4] + ".json") or os.path.exists(dst[:-4] + ".err"):
                continue
            if not _claim(o["id"]):
                continue
            took = True
            d = os.path.join(WORK, "crops", "%05d" % o["id"])
            t, wait = time.time(), 15
            while True:
                try:
                    out = run_model(inf, load_image(os.path.join(d, "image.png")),
                                    load_single_mask(d, index=0))
                    break
                except Exception as e:
                    if _is_oom(e):
                        try:
                            del out
                        except Exception:
                            pass
                        torch.cuda.empty_cache()
                        log("card full on object %d - waiting %d s and trying again" % (o["id"], wait))
                        time.sleep(wait)
                        wait = min(60, wait * 2)
                        continue
                    out = None
                    with open(dst[:-4] + ".err", "w") as fh:
                        fh.write(traceback.format_exc())
                    log("object %d could not be modelled: %s" % (o["id"], e))
                    try:
                        os.remove(os.path.join(MODELS, "%05d.lock" % o["id"]))
                    except OSError:
                        pass
                    break
            if out is None:
                continue
            if stats["done"] == 0 and pending is None:
                log("first model generated, GPU peak %.1f GB" % (torch.cuda.max_memory_allocated() / 2**30))
            if pending is not None:
                pending.result()                         # at most one object in hand
            pending = pool.submit(finish, o, out, t)
        if not took:
            if os.path.exists(final):
                break
            time.sleep(5)                                # the job is still adding objects
    if pending is not None:
        pending.result()
    pool.shutdown(wait=True)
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
    elif MODE == "props":
        props()
    elif MODE == "enhance":
        enhance()
