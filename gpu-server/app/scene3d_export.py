"""A finished 3D city model run, packed for QGIS and for sharing.

    city3d_<job>.zip
      city3d.qgz              open this: everything below, styled, ready for a 3D view
      scene_3dtiles/          Cesium 3D Tiles 1.1 - every textured model in place
        tileset.json
        models/NNNNN.glb
      objects.gpkg            buildings / trees / vehicles / open_plots, with heights
      imagery.tif             the drone or satellite image under the area
      scene.glb               the whole scene as one model (Windows 3D Viewer,
                              PowerPoint, Blender) - for people without QGIS
      README.txt

Reads only the run's finished files; nothing here touches a running job, so it
can be run from a notebook cell on a run that finished before this existed.

The models are written by scene3d_worker.py in metres east (x), up (y) and
south (z) of their object's centre, which is exactly glTF's y-up frame as 3D
Tiles reads it: each tile only needs the east-north-up -> earth-centred matrix
of its own centre. A model's vertex colours are turned into material colours
on the way in (qgis_colours_glb), as QGIS does not read vertex colours.
"""
import json
import math
import os
import shutil
import tempfile
import zipfile

import numpy as np

A_WGS84 = 6378137.0
E2_WGS84 = 6.69437999014e-3
CLS_LAYER = {"building": "buildings", "tree": "trees", "car": "vehicles",
             "truck": "vehicles", "bus": "vehicles", "openplot": "open_plots"}
TEMPLATE = os.path.join(os.path.dirname(__file__), "assets", "city3d_template.qgs")


def _ecef(lon, lat, h=0.0):
    lo, la = math.radians(lon), math.radians(lat)
    n = A_WGS84 / math.sqrt(1 - E2_WGS84 * math.sin(la) ** 2)
    return ((n + h) * math.cos(la) * math.cos(lo),
            (n + h) * math.cos(la) * math.sin(lo),
            (n * (1 - E2_WGS84) + h) * math.sin(la))


def enu_to_ecef(lon, lat, h=0.0):
    """Column-major 4x4: local east-north-up metres at (lon, lat) -> ECEF."""
    lo, la = math.radians(lon), math.radians(lat)
    e = (-math.sin(lo), math.cos(lo), 0.0)
    n = (-math.sin(la) * math.cos(lo), -math.sin(la) * math.sin(lo), math.cos(la))
    u = (math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la))
    p = _ecef(lon, lat, h)
    return [e[0], e[1], e[2], 0.0, n[0], n[1], n[2], 0.0,
            u[0], u[1], u[2], 0.0, p[0], p[1], p[2], 1.0]


def _region(w, s, e, n, h0, h1):
    return [math.radians(w), math.radians(s), math.radians(e), math.radians(n), h0, h1]


def _load(work):
    objs = json.load(open(os.path.join(work, "objects.json"))).get("objects", [])
    md = os.path.join(work, "models")
    models = {}
    for f in sorted(os.listdir(md)) if os.path.isdir(md) else []:
        if f.endswith(".json") and f[:5].isdigit() and os.path.exists(os.path.join(md, f[:5] + ".glb")):
            try:
                m = json.load(open(os.path.join(md, f)))
                models[int(m["id"])] = m
            except (ValueError, KeyError):
                pass
    return objs, models, md


# --- colours QGIS can show -------------------------------------------------
# QGIS (3.44 checked, src/3d/qgsgltf3dutils.cpp) reads POSITION, NORMAL,
# TEXCOORD_0 and the material of a glTF primitive, never COLOR_0. The trees,
# vehicles and model parts carry their colour per vertex, so in QGIS they came
# out plain white. For the package only, each such primitive is split into up
# to QGIS_COLOURS primitives of one material colour each. They reuse the same
# vertex data (only new index lists are added), so a file grows by its index
# size at most, and QGIS lights them as ordinary coloured surfaces.
QGIS_COLOURS = 16
_GL_DT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16,
          5125: np.uint32, 5126: np.float32}
_GL_N = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def _accessor(j, binb, i):
    a = j["accessors"][i]
    dt, n = np.dtype(_GL_DT[a["componentType"]]), _GL_N[a["type"]]
    if "bufferView" not in a or a.get("sparse"):
        raise ValueError("unsupported accessor")
    bv = j["bufferViews"][a["bufferView"]]
    off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    stride = bv.get("byteStride") or dt.itemsize * n
    cnt = a["count"]
    raw = np.frombuffer(binb, np.uint8, count=stride * (cnt - 1) + dt.itemsize * n, offset=off)
    rows = np.lib.stride_tricks.as_strided(raw, (cnt, dt.itemsize * n), (stride, 1))
    out = np.ascontiguousarray(rows).view(dt).reshape(cnt, n)
    if a.get("normalized") and dt.kind in "ui":
        out = out.astype(np.float32) / float(np.iinfo(dt).max)
    return out


def _palette(cols, k, seed=0):
    """Weighted k-means on face colours -> (centres (k,3), label per face)."""
    q = np.round(cols * 31).astype(np.int32)
    key = (q[:, 0] << 10) | (q[:, 1] << 5) | q[:, 2]
    uniq, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    pts = np.stack([(uniq >> 10) & 31, (uniq >> 5) & 31, uniq & 31], 1) / 31.0
    w = cnt.astype(np.float64)
    k = min(k, len(pts))
    rng = np.random.default_rng(seed)
    cen = [pts[np.argmax(w)]]
    for _ in range(1, k):                                   # k-means++ start
        d = np.min(((pts[:, None, :] - np.array(cen)[None]) ** 2).sum(-1), 1) * w
        if d.sum() <= 0:
            break
        cen.append(pts[rng.choice(len(pts), p=d / d.sum())])
    cen = np.array(cen)
    for _ in range(10):
        lab = np.argmin(((pts[:, None, :] - cen[None]) ** 2).sum(-1), 1)
        for c in range(len(cen)):
            m = lab == c
            if m.any():
                cen[c] = (pts[m] * w[m, None]).sum(0) / w[m].sum()
    lab = np.argmin(((pts[:, None, :] - cen[None]) ** 2).sum(-1), 1)
    return cen, lab[inv]


def qgis_colours_glb(src, dst, k=QGIS_COLOURS):
    """Copy the glb at `src` to `dst`, its vertex colours turned into material
    colours QGIS can show. Returns how many primitives were converted."""
    import struct
    b = open(src, "rb").read()
    if b[:4] != b"glTF":
        shutil.copy2(src, dst)
        return 0
    jlen = struct.unpack_from("<I", b, 12)[0]
    j = json.loads(b[20:20 + jlen].decode("utf-8"))
    binb = b""
    p = 20 + jlen
    if p + 8 <= len(b):
        blen, btype = struct.unpack_from("<II", b, p)
        if btype == 0x004E4942:
            binb = b[p + 8:p + 8 + blen]
    mats = j.get("materials") or []
    extra, done = bytearray(), 0
    base = (len(binb) + 3) & ~3
    for mesh in j.get("meshes", []):
        new_prims = []
        for prim in mesh.get("primitives", []):
            at = prim.get("attributes", {})
            mi = prim.get("material")
            textured = mi is not None and mi < len(mats) and \
                "baseColorTexture" in (mats[mi].get("pbrMetallicRoughness") or {})
            if "COLOR_0" not in at or textured or prim.get("mode", 4) != 4:
                new_prims.append(prim)
                continue
            try:
                col = _accessor(j, binb, at["COLOR_0"])[:, :3].astype(np.float32)
                nv = len(col)
                idx = (_accessor(j, binb, prim["indices"]).ravel().astype(np.int64)
                       if prim.get("indices") is not None else np.arange(nv))
                faces = idx[: len(idx) // 3 * 3].reshape(-1, 3)
                if not len(faces):
                    new_prims.append(prim)
                    continue
                cen, lab = _palette(col[faces].mean(1).clip(0, 1), k)
            except Exception:                               # noqa: BLE001
                new_prims.append(prim)
                continue
            for c in range(len(cen)):
                f = faces[lab == c]
                if not len(f):
                    continue
                small = nv < 65536
                arr = f.astype(np.uint16 if small else np.uint32).ravel()
                while (base + len(extra)) % 4:
                    extra += b"\0"
                j.setdefault("bufferViews", []).append(
                    {"buffer": 0, "byteOffset": base + len(extra), "byteLength": arr.nbytes,
                     "target": 34963})
                extra += arr.tobytes()
                j["accessors"].append({"bufferView": len(j["bufferViews"]) - 1,
                                       "componentType": 5123 if small else 5125,
                                       "count": int(arr.size), "type": "SCALAR",
                                       "min": [int(arr.min())], "max": [int(arr.max())]})
                mats.append({"pbrMetallicRoughness": {
                    "baseColorFactor": [float(cen[c][0]), float(cen[c][1]), float(cen[c][2]), 1.0],
                    "metallicFactor": 0.0, "roughnessFactor": 1.0}, "doubleSided": True})
                attrs = {kk: v for kk, v in at.items() if kk != "COLOR_0"}
                new_prims.append({"attributes": attrs, "indices": len(j["accessors"]) - 1,
                                  "material": len(mats) - 1, "mode": 4})
            done += 1
        mesh["primitives"] = new_prims
    if not done:
        shutil.copy2(src, dst)
        return 0
    j["materials"] = mats
    newbin = binb + b"\0" * (base - len(binb)) + bytes(extra)
    newbin += b"\0" * ((-len(newbin)) % 4)
    if j.get("buffers"):
        j["buffers"][0]["byteLength"] = len(newbin)
    else:
        j["buffers"] = [{"byteLength": len(newbin)}]
    js = json.dumps(j, separators=(",", ":")).encode("utf-8")
    js += b" " * ((-len(js)) % 4)
    total = 12 + 8 + len(js) + 8 + len(newbin)
    with open(dst, "wb") as fh:
        fh.write(struct.pack("<4sII", b"glTF", 2, total))
        fh.write(struct.pack("<II", len(js), 0x4E4F534A)); fh.write(js)
        fh.write(struct.pack("<II", len(newbin), 0x004E4942)); fh.write(newbin)
    return done


def write_tileset(objs, models, md, out_dir):
    """scene_3dtiles/: tileset.json + a copy of every model."""
    os.makedirs(os.path.join(out_dir, "models"), exist_ok=True)
    by_id = {int(o["id"]): o for o in objs if o.get("id") is not None}
    kids, W, S, E, N, H = [], 180, 90, -180, -90, 0.0
    for mid, m in sorted(models.items()):
        lon, lat = float(m["lon"]), float(m["lat"])
        ring = (by_id.get(mid) or {}).get("ring") or []
        if len(ring) >= 3:
            xs, ys = [p[0] for p in ring], [p[1] for p in ring]
            w, s, e, n = min(xs), min(ys), max(xs), max(ys)
        else:
            d = 20.0 / 111320.0
            w, s, e, n = lon - d, lat - d, lon + d, lat + d
        pad = 3.0 / 111320.0                       # models can lean past the outline
        w, s, e, n = w - pad, s - pad, e + pad, n + pad
        top = float(m.get("height_m") or 15.0) + 5.0
        name = "%05d.glb" % mid
        try:
            qgis_colours_glb(os.path.join(md, name), os.path.join(out_dir, "models", name))
        except Exception as e:                           # noqa: BLE001
            print("[export3d] %s copied without the QGIS colours: %s" % (name, e), flush=True)
            shutil.copy2(os.path.join(md, name), os.path.join(out_dir, "models", name))
        kids.append({"boundingVolume": {"region": _region(w, s, e, n, -5.0, top)},
                     "geometricError": 0.0,
                     "transform": enu_to_ecef(lon, lat, 0.0),
                     "content": {"uri": "models/" + name}})
        W, S, E, N, H = min(W, w), min(S, s), max(E, e), max(N, n), max(H, top)
    if not kids:
        raise ValueError("this run has no finished 3D models to export")
    tileset = {"asset": {"version": "1.1", "generator": "Urbanly 3D city model"},
               "geometricError": 500.0,
               "root": {"boundingVolume": {"region": _region(W, S, E, N, -5.0, H)},
                        "geometricError": 100.0, "refine": "ADD", "children": kids}}
    with open(os.path.join(out_dir, "tileset.json"), "w") as fh:
        json.dump(tileset, fh)
    return (W, S, E, N), len(kids)


def write_gpkg(objs, models, results_gpkg, out_path):
    """objects.gpkg: one layer per kind, every object with its height."""
    import geopandas as gpd
    from shapely.geometry import Polygon

    rows = {}
    for o in objs:
        ring = o.get("ring") or []
        if len(ring) < 4:
            continue
        m = models.get(int(o["id"])) if o.get("id") is not None else None
        h = (m or {}).get("height_m") or o.get("h_meas")
        rows.setdefault(CLS_LAYER.get(o.get("cls"), "other"), []).append({
            "object_id": int(o["id"]), "kind": o.get("cls"),
            "area_m2": round(float(o.get("area_m2") or 0), 1),
            "height_m": round(float(h), 2) if h else None,
            "has_3d_model": bool(m), "geometry": Polygon(ring)})
    if os.path.exists(out_path):
        os.remove(out_path)
    counts = {}
    # Buildings carry the delineation run's own attributes where the run has
    # them; the 3D height is added to each by its outline.
    base = None
    if results_gpkg and os.path.exists(results_gpkg):
        try:
            base = gpd.read_file(results_gpkg, layer="buildings").to_crs(4326)
        except Exception:
            base = None
    for layer, rs in rows.items():
        g = gpd.GeoDataFrame(rs, geometry="geometry", crs=4326)
        if layer == "buildings" and base is not None and len(base):
            j = gpd.sjoin(base, g[["height_m", "has_3d_model", "object_id", "geometry"]],
                          how="left", predicate="intersects")
            j = j[~j.index.duplicated(keep="first")].drop(columns=["index_right"], errors="ignore")
            g = gpd.GeoDataFrame(j, geometry="geometry", crs=4326)
        g.to_file(out_path, layer=layer, driver="GPKG")
        counts[layer] = len(g)
    return counts


def write_imagery(image_path, bounds, out_path, max_res=0.03):
    """The image under the area, at no finer than `max_res` m (JPEG GeoTIFF).
    3 cm keeps a drone image at full detail, as the webapp shows it."""
    import rasterio
    from rasterio.warp import transform_bounds
    from rasterio.windows import from_bounds
    from rasterio.enums import Resampling
    with rasterio.open(image_path) as src:
        w, s, e, n = transform_bounds("EPSG:4326", src.crs, *bounds)
        pad = 15.0
        win = from_bounds(w - pad, s - pad, e + pad, n + pad, src.transform).round_offsets().round_lengths()
        res = abs(src.transform.a) if src.crs.is_projected else max_res
        f = max(1.0, max_res / res)
        oh, ow = max(1, int(win.height / f)), max(1, int(win.width / f))
        a = src.read([1, 2, 3], window=win, out_shape=(3, oh, ow), boundless=True,
                     fill_value=0, resampling=Resampling.average)
        tr = src.window_transform(win) * rasterio.Affine.scale(win.width / ow, win.height / oh)
        prof = dict(driver="GTiff", width=ow, height=oh, count=3, dtype=a.dtype, crs=src.crs,
                    transform=tr, tiled=True, blockxsize=512, blockysize=512,
                    compress="JPEG", jpeg_quality=90, photometric="YCBCR")
        with rasterio.open(out_path, "w", **prof) as dst:
            dst.write(a)
            dst.build_overviews([2, 4, 8, 16], Resampling.average)


def write_scene_glb(objs, models, md, out_path, lon0, lat0):
    """Every model in one glb, placed in metres around the area's centre."""
    import trimesh
    sc = trimesh.Scene()
    k_e = 111320.0 * math.cos(math.radians(lat0))
    k_n = 110540.0
    for mid, m in sorted(models.items()):
        try:
            part = trimesh.load(os.path.join(md, "%05d.glb" % mid), force="scene")
        except Exception:
            continue
        T = np.eye(4)
        T[0, 3] = (float(m["lon"]) - lon0) * k_e              # east
        T[2, 3] = -(float(m["lat"]) - lat0) * k_n             # south (glTF y-up, -z north)
        for name, geom in part.geometry.items():
            for node in part.graph.geometry_nodes.get(name, [name]):
                try:
                    M = part.graph.get(node)[0]
                except Exception:
                    M = np.eye(4)
                sc.add_geometry(geom, transform=T @ M)
    sc.export(out_path, file_type="glb")


def scene_glb_from(work, out_path):
    """write_scene_glb for a run folder - the entry point another Python calls."""
    objs, models, md = _load(work)
    lons = [float(m["lon"]) for m in models.values()]
    lats = [float(m["lat"]) for m in models.values()]
    write_scene_glb(objs, models, md, out_path,
                    (min(lons) + max(lons)) / 2, (min(lats) + max(lats)) / 2)


def _scene_glb_elsewhere(work, out_path):
    """The server's Python has no trimesh; the 3D step's own environment does."""
    import subprocess
    home = os.environ.get("SP_SAM3D_HOME", "").rstrip("/")
    py = os.path.join(home, "env", "bin", "python") if home else ""
    if not py or not os.path.exists(py):
        raise RuntimeError("no Python with trimesh found (SP_SAM3D_HOME unset)")
    code = ("import sys; sys.path.insert(0, %r); import scene3d_export as X; "
            "X.scene_glb_from(%r, %r)" % (os.path.dirname(os.path.abspath(__file__)), work, out_path))
    r = subprocess.run([py, "-c", code], capture_output=True, text=True, timeout=3600)
    if r.returncode != 0 or not os.path.exists(out_path):
        raise RuntimeError((r.stderr or r.stdout or "failed")[-300:])


def write_project(out_dir, bounds, title):
    """city3d.qgz from the template, its extent set to this area."""
    if not os.path.exists(TEMPLATE):
        return False
    from pyproj import Transformer
    tx = Transformer.from_crs(4326, 3857, always_xy=True)
    x0, y0 = tx.transform(bounds[0], bounds[1])
    x1, y1 = tx.transform(bounds[2], bounds[3])
    q = open(TEMPLATE, encoding="utf-8").read()
    for k, v in {"@XMIN@": x0, "@YMIN@": y0, "@XMAX@": x1, "@YMAX@": y1}.items():
        q = q.replace(k, "%.3f" % v)
    q = q.replace("@TITLE@", title.replace("&", "and").replace("<", "").replace(">", ""))
    qgs = os.path.join(out_dir, "city3d.qgs")
    with open(qgs, "w", encoding="utf-8") as fh:
        fh.write(q)
    with zipfile.ZipFile(os.path.join(out_dir, "city3d.qgz"), "w", zipfile.ZIP_DEFLATED) as z:
        z.write(qgs, "city3d.qgs")
    os.remove(qgs)
    return True


README = """3D city model - {title}

Open city3d.qgz in QGIS 3.34 or newer (double-click it, or drag it into QGIS).
Then View > 3D Map Views > New 3D Map View to see the textured models;
drag to turn, scroll to zoom, hold Shift and drag to tilt.

  scene_3dtiles/   every 3D model ({n_models}), as Cesium 3D Tiles
  objects.gpkg     {counts}
  imagery.tif      the image under the area
  scene.glb        the whole scene as one model, for Windows 3D Viewer,
                   PowerPoint (Insert > 3D Models) or Blender

Heights come from the 3D model's reading of a top-down photograph, so treat
them as approximate.
"""


def build(work, out_zip, title, results_gpkg=None, image_path=None, with_scene_glb=True):
    """Pack the run whose 3D files are in `work` into `out_zip`. Returns a summary."""
    objs, models, md = _load(work)
    tmp = tempfile.mkdtemp(prefix="city3d_")
    try:
        bounds, n = write_tileset(objs, models, md, os.path.join(tmp, "scene_3dtiles"))
        counts = write_gpkg(objs, models, results_gpkg, os.path.join(tmp, "objects.gpkg"))
        if image_path and os.path.exists(image_path):
            try:
                write_imagery(image_path, bounds, os.path.join(tmp, "imagery.tif"))
            except Exception as e:                       # noqa: BLE001
                print("[export3d] imagery skipped:", e, flush=True)
        if with_scene_glb:
            sg = os.path.join(tmp, "scene.glb")
            try:
                try:
                    import trimesh  # noqa: F401
                    write_scene_glb(objs, models, md, sg,
                                    (bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2)
                except ImportError:
                    _scene_glb_elsewhere(work, sg)
            except Exception as e:                       # noqa: BLE001
                print("[export3d] scene.glb skipped:", e, flush=True)
        has_project = write_project(tmp, bounds, title)
        with open(os.path.join(tmp, "README.txt"), "w") as fh:
            fh.write(README.format(title=title, n_models=n,
                                   counts=", ".join("%d %s" % (v, k) for k, v in counts.items())))
        part = out_zip + ".part"
        with zipfile.ZipFile(part, "w", zipfile.ZIP_STORED) as z:   # glb and JPEG are compressed already
            for root, _d, files in os.walk(tmp):
                for f in files:
                    p = os.path.join(root, f)
                    z.write(p, os.path.relpath(p, tmp))
        os.replace(part, out_zip)
        return {"models": n, "layers": counts, "project": has_project,
                "bytes": os.path.getsize(out_zip), "bounds": bounds}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
