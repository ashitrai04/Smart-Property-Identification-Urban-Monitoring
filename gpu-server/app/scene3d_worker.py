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
    WV, WF = _walls(poly.exterior, 0.0, top, c0)
    parts = [(WV, WF)]
    inner = poly.buffer(-PARAPET_W, join_style=2)
    if not inner.is_empty and inner.geom_type == "Polygon" and inner.area > 4:
        IV, IF = _walls(inner.exterior, roof, top, c0)
        IF = IF[:, ::-1]                                    # the parapet's inside faces inward
        parts.append((IV, IF))
        cap = _tris(poly.difference(inner))
        if len(cap):
            CV = np.concatenate([_face_up(np.c_[t[:, 0], np.full(3, top), -t[:, 1]]) for t in cap])
            parts.append((CV.astype(np.float32), np.arange(len(CV)).reshape(-1, 3)))
    V, F, off = [], [], 0
    for pv, pf in parts:
        V.append(pv); F.append(pf + off); off += len(pv)
    V, F = np.concatenate(V), np.concatenate(F)
    # A little darker at the foot of the wall than at the top, as daylight
    # falls on a real one - it is what keeps a plain wall from reading flat.
    t = np.clip(V[:, 1] / max(top, 1e-6), 0, 1)[:, None]
    shade = np.clip(wall[None, :] * (0.8 + 0.2 * t), 0, 255).astype(np.uint8)
    scene.add_geometry(trimesh.Trimesh(V, F, vertex_colors=np.c_[shade, np.full(len(V), 255, np.uint8)],
                                       process=False), geom_name="walls")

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


def build(shard, nshard):
    import torch
    import trimesh
    from shapely.geometry import Polygon
    os.chdir(REPO)
    sys.path.insert(0, os.path.join(REPO, "notebook"))
    from inference import Inference, load_image, load_single_mask

    objs = [o for o in json.load(open(os.path.join(WORK, "objects.json")))["objects"] if o.get("model")]
    mine = [o for k, o in enumerate(objs) if k % nshard == shard]
    inf = Inference(os.path.join(REPO, "checkpoints", "hf", "pipeline.yaml"), compile=False)
    log("worker %d/%d ready, %d objects" % (shard, nshard, len(mine)))
    done, t0 = 0, time.time()
    for o in mine:
        dst = os.path.join(MODELS, "%05d.glb" % o["id"])
        if os.path.exists(dst) or os.path.exists(dst[:-4] + ".err"):
            continue
        d = os.path.join(WORK, "crops", "%05d" % o["id"])
        t = time.time()
        try:
            out = inf(load_image(os.path.join(d, "image.png")), load_single_mask(d, index=0), seed=42)
            v, f, col = lighten(as_mesh(out["glb"]), FACES.get(o["cls"], 3000))
            poly = Polygon(o["poly"])
            w, ff, iou, th, h = place(v, f, poly)
            if o["cls"] == "building":
                scene, h = clean_building(w, ff, col, o, o.get("h_meas"))
            else:
                scene, h = clean_other(w, ff, col, o["cls"], o.get("h_meas"))
            scene.export(dst, file_type="glb")
            # The .json is written last: the server counts a model as made
            # only when both files exist.
            with open(dst[:-4] + ".json", "w") as fh:
                json.dump({"id": o["id"], "cls": o["cls"], "lon": o["lon"], "lat": o["lat"],
                           "height_m": round(h, 2), "height_source": "survey" if o.get("h_meas") else "model",
                           "fit_iou": round(iou, 3), "rot_deg": th,
                           "faces": int(len(ff)), "secs": round(time.time() - t, 1)}, fh)
            done += 1
            if done == 1:
                log("first model done, GPU peak %.1f GB" % (torch.cuda.max_memory_allocated() / 2**30))
            if done % 10 == 0:
                log("worker %d: %d done, %.1f s each" % (shard, done, (time.time() - t0) / done))
        except Exception as e:
            with open(dst[:-4] + ".err", "w") as fh:
                fh.write(traceback.format_exc())
            log("object %d failed: %s" % (o["id"], e))
    log("WORKER_DONE", shard)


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
        for g in sc.geometry.values():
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
                    x = 0.5 * x + 0.5 * c                    # plaster stays plaster
                x[np.all(c < 0.03, axis=1)] = 0.78           # unseen faces -> wall plaster
                g.visual.vertex_colors = np.c_[(x * 255).astype(np.uint8),
                                               np.full(len(x), 255, np.uint8)]
            elif getattr(vis, "kind", None) == "texture":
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
        build(int(sys.argv[4]), int(sys.argv[5]))
    elif MODE == "enhance":
        enhance()
