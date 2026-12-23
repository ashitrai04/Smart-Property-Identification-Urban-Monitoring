"""3D city model of a drawn area.

Two halves, run one after the other by `jobs._run_scene3d`:

1. FIND every object with this platform's own detectors - nothing new is
   trained or downloaded for this:

     buildings  the building delineation run itself (`_run_hisup`), so the
                footprints are exactly the ones that task draws, streamed to
                the map window by window the same way
     trees      the land-use model's tree class (`_run_landcover` limited to
                that class, as water detection is limited to water), its
                canopy split into individual crowns here
     vehicles   the vehicle detector inside the parking bundle, which returns
                each vehicle as an oriented box

2. BUILD a 3D model of each object from the drone or satellite image, in a
   separate process (`scene3d_worker.py`) that runs in the 3D model's own
   Python environment - its PyTorch build is not this server's, so it cannot
   be imported here. Each model is fitted onto its own outline: rotated to
   match it, scaled to its real size in metres and stood on the ground. When
   every model is in, one colour pass is applied across the whole scene.

The webapp reads `/area/{job}/scene3d` for the objects and the models made so
far, and places each model on the basemap at its outline's centre.

Where the 3D environment is - `SP_SAM3D_HOME`, a directory holding `env/` and
`sam-3d-objects/` - is configuration, never a path in this repository.
"""
from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import sys
import time

import numpy as np

HOME = os.environ.get("SP_SAM3D_HOME", "").rstrip("/")
# Objects modelled per run, largest buildings first. A model costs about ten
# seconds on an A100, so 300 is a run of roughly 25 minutes on two cards;
# everything past it stays on the map as a stand-in on its outline.
MAX_MODELS = int(os.environ.get("SCENE3D_MAX_MODELS", "300"))
# What one worker needs: measured peak 17.7 GB.
GPU_FREE_MB = int(os.environ.get("SCENE3D_GPU_FREE_MB", "20000"))
MAX_WORKERS = int(os.environ.get("SCENE3D_WORKERS", "2"))

# A crown under this is a shrub or a noise pixel, not a tree worth a model;
# one over the upper bound is a canopy the splitter could not separate.
TREE_MIN_M2 = 4.0
TREE_MAX_M2 = 400.0
# Two crown centres closer than this are one tree.
CROWN_SEP_M = 2.5
VEH_MIN_M2, VEH_MAX_M2 = 2.5, 60.0
# Roof photographs are cut at the survey's own resolution, up to this many
# pixels a side (a 60 m roof at 3 cm).
ROOF_TEX_PX = int(os.environ.get("SCENE3D_ROOF_TEX_PX", "2048"))
# Vehicles are read at the parking bundle's own vehicle resolution.
VEH_TILE = 1280
VEH_OVERLAP = 96


def available():
    """-> (ok, why). The detectors are always there; the 3D step is not."""
    if not HOME:
        return False, "the 3D model environment is not configured on this server"
    py = os.path.join(HOME, "env", "bin", "python")
    cfg = os.path.join(HOME, "sam-3d-objects", "checkpoints", "hf", "pipeline.yaml")
    if not os.path.exists(py):
        return False, "the 3D model environment is missing on this server"
    if not os.path.exists(cfg):
        return False, "the 3D model weights are missing on this server"
    return True, ""


# --- trees: canopy from the land-use model, split into crowns -----------------

def _smooth(p, r=0.6):
    """A crown with a rounded edge instead of a pixel staircase: grown and
    shrunk by the same round buffer, which fills notches and rounds corners
    without changing its size, then lightly simplified."""
    q = p.buffer(r, quad_segs=6).buffer(-r, quad_segs=6)
    if q.is_empty:
        return p
    if q.geom_type == "MultiPolygon":
        q = max(q.geoms, key=lambda x: x.area)
    return q.simplify(0.1)


def split_crowns(canopy, res=0.25):
    """Canopy polygons (metre CRS) -> one polygon per crown.

    Distance-transform peaks at least CROWN_SEP_M apart seed a watershed over
    each canopy blob, so a row of touching trees comes back as trees rather
    than as one long hedge.
    """
    import cv2
    from rasterio.features import rasterize, shapes
    from rasterio.transform import Affine
    from scipy import ndimage as ndi
    from shapely.geometry import shape

    out = []
    for poly in canopy:
        if poly is None or poly.is_empty or poly.area < TREE_MIN_M2:
            continue
        if poly.area <= 40:
            out.append(_smooth(poly))
            continue
        x0, y0, x1, y1 = poly.bounds
        w = max(1, int(math.ceil((x1 - x0) / res)) + 2)
        h = max(1, int(math.ceil((y1 - y0) / res)) + 2)
        tr = Affine(res, 0, x0 - res, 0, -res, y1 + res)
        m = rasterize([(poly, 1)], out_shape=(h, w), transform=tr, dtype="uint8")
        dist = ndi.distance_transform_edt(m)
        sep = max(1, int(CROWN_SEP_M / res))
        peaks = (dist == ndi.maximum_filter(dist, size=2 * sep + 1)) & (dist > 1.0 / res)
        lab, n = ndi.label(peaks)
        if n <= 1:
            out.append(_smooth(poly))
            continue
        # Markers must be a contiguous int32 image: crowns 1..n, the ground
        # outside the canopy n+1, and 0 for the canopy still to be claimed.
        markers = np.where(m > 0, lab, n + 1).astype(np.int32)
        markers[(m > 0) & (lab == 0)] = 0
        markers = np.ascontiguousarray(markers)
        ws = cv2.watershed(cv2.cvtColor((m * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR), markers)
        for g, v in shapes(ws.astype(np.int32), mask=(ws > 0) & (ws <= n), transform=tr):
            p = shape(g).buffer(0)
            if p.geom_type == "MultiPolygon":
                p = max(p.geoms, key=lambda q: q.area)
            if TREE_MIN_M2 <= p.area <= TREE_MAX_M2:
                out.append(_smooth(p))
    return out


# --- vehicles: the parking bundle's vehicle detector --------------------------

def vehicles(src, aoi, cancelled=lambda: False, progress=lambda f: None):
    """Each vehicle in `aoi` as an oriented rectangle in src's CRS, or None
    if cancelled. Empty, with a reason, on imagery too coarse to see one."""
    import torch
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds
    from shapely.geometry import Polygon
    import parking as PK

    gsd = abs(src.transform.a)
    if gsd > PK.MAX_GSD:
        return [], ("vehicles need imagery of %.2f m or finer; this image is %.2f m"
                    % (PK.MAX_GSD, gsd))
    if not PK.available():
        return [], "the vehicle detector's weights are not on this server"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, yolo, veh = PK._load(device)
    res = PK.V3_RES
    x0, y0, x1, y1 = aoi.bounds
    side = VEH_TILE * res
    step = (VEH_TILE - VEH_OVERLAP) * res
    xs = np.arange(x0, max(x0 + 1e-6, x1 - side) + step, step)
    ys = np.arange(y0, max(y0 + 1e-6, y1 - side) + step, step)
    total, k, found = len(xs) * len(ys), 0, []
    for ty in ys:
        for tx in xs:
            k += 1
            if cancelled():
                return None, ""
            bb = (tx, ty, tx + side, ty + side)
            a = src.read([1, 2, 3], window=from_bounds(*bb, src.transform),
                         out_shape=(3, VEH_TILE, VEH_TILE), boundless=True,
                         fill_value=0, resampling=Resampling.bilinear)
            if a.max() == 0:
                continue
            tile = np.ascontiguousarray(np.transpose(a, (1, 2, 0))).astype(np.uint8)
            r = yolo.predict(tile, imgsz=VEH_TILE, conf=PK.V3_CONF, verbose=False)[0]
            if r.obb is None or not len(r.obb):
                continue
            pts = r.obb.xyxyxyxy.cpu().numpy()
            cls = r.obb.cls.cpu().numpy().astype(int)
            conf = r.obb.conf.cpu().numpy()
            for quad, c, s in zip(pts, cls, conf):
                if c not in veh:
                    continue
                ring = [(bb[0] + float(px) * res, bb[3] - float(py) * res) for px, py in quad]
                p = Polygon(ring).buffer(0)
                if VEH_MIN_M2 <= p.area <= VEH_MAX_M2 and aoi.contains(p.centroid):
                    found.append((p, float(s)))
            progress(k / max(total, 1))
    # One box per vehicle across tile overlaps.
    found.sort(key=lambda t: -t[1])
    keep = []
    for p, s in found:
        if any(q.intersects(p) and q.intersection(p).area / min(q.area, p.area) > 0.5
               for q, _ in keep):
            continue
        keep.append((p, s))
    return keep, ""


# --- crops for the 3D step -----------------------------------------------------

def write_crops(src, objects, work):
    """One image crop and mask per object, plus objects.json for the worker.

    `objects` is [{id, cls, geom (src CRS), score}]; every object, modelled
    or not, goes into objects.json so the map can stand the rest in.
    """
    import geopandas as gpd
    from PIL import Image
    from rasterio.enums import Resampling
    from rasterio.features import rasterize
    from rasterio.transform import Affine
    from rasterio.windows import from_bounds

    os.makedirs(os.path.join(work, "crops"), exist_ok=True)
    gsd = abs(src.transform.a)
    ll = gpd.GeoSeries([o["geom"] for o in objects], crs=src.crs).to_crs(4326)
    out = []
    for o, g4326 in zip(objects, ll):
        g = o["geom"]
        a0, b0, a1, b1 = g.bounds
        side = max(a1 - a0, b1 - b0)
        pad = max(0.4 * side, 2.0)
        cx, cy = (a0 + a1) / 2, (b0 + b1) / 2
        hs = side / 2 + pad
        c = g.centroid
        rec = {"id": o["id"], "cls": o["cls"], "score": round(float(o.get("score", 1.0)), 3),
               "area_m2": round(g.area, 1),
               # outline relative to its own centre, metres east / north:
               # the model is built in that frame and placed at lon/lat
               "poly": [[round(x - c.x, 3), round(y - c.y, 3)] for x, y in g.exterior.coords],
               "lon": round(g4326.centroid.x, 8), "lat": round(g4326.centroid.y, 8),
               "ring": [[round(x, 7), round(y, 7)] for x, y in g4326.exterior.coords],
               # the crop's square, metres about the outline centre: the
               # roof photograph is draped from it
               "crop": [round(cx - hs - c.x, 3), round(cy - hs - c.y, 3),
                        round(cx + hs - c.x, 3), round(cy + hs - c.y, 3)],
               # measured from the elevation survey where one covers it
               "h_meas": o.get("h_meas"),
               "model": bool(o.get("model")),
               # how it is made: "sam3d" (the 3D model, GPU), "measured" (built
               # from its outline and height, CPU), "fence" (an open plot's)
               "how": o.get("how")}
        if o.get("how") in ("sam3d", "measured", "ground"):
            bb = (cx - hs, cy - hs, cx + hs, cy + hs)
            d = os.path.join(work, "crops", "%05d" % o["id"])
            os.makedirs(d, exist_ok=True)
            if o.get("how") == "sam3d":
                # What the 3D model reads: a 768 px crop and the mask.
                npx = int(min(768, max(256, 2 * hs / gsd)))
                a = src.read([1, 2, 3], window=from_bounds(*bb, src.transform),
                             out_shape=(3, npx, npx), boundless=True, fill_value=0,
                             resampling=Resampling.bilinear)
                rgb = np.transpose(a, (1, 2, 0))
                if rgb.dtype != np.uint8:
                    rgb = np.clip(rgb / max(np.percentile(rgb, 99), 1) * 255, 0, 255).astype(np.uint8)
                px = 2 * hs / npx
                mk = rasterize([(g, 255)], out_shape=(npx, npx),
                               transform=Affine(px, 0, bb[0], 0, -px, bb[3]), dtype="uint8")
                Image.fromarray(np.ascontiguousarray(rgb)).save(os.path.join(d, "image.png"))
                Image.fromarray(mk, "L").save(os.path.join(d, "0.png"))
            # Every modelled object wears its own top: the photograph at the
            # image's own resolution - a roof, a canopy, a vehicle's paint.
            ntx = int(min(ROOF_TEX_PX if o.get("how") != "ground" else 1536, max(128, 2 * hs / gsd)))
            a = src.read([1, 2, 3], window=from_bounds(*bb, src.transform),
                         out_shape=(3, ntx, ntx), boundless=True, fill_value=0,
                         resampling=Resampling.lanczos)
            tx = np.transpose(a, (1, 2, 0))
            if tx.dtype != np.uint8:
                tx = np.clip(tx / max(np.percentile(tx, 99), 1) * 255, 0, 255).astype(np.uint8)
            Image.fromarray(np.ascontiguousarray(tx)).save(os.path.join(d, "roof.jpg"), quality=92)
        out.append(rec)
    with open(os.path.join(work, "objects.json"), "w") as fh:
        json.dump({"objects": out}, fh)
    return out


# --- the 3D step: worker processes in the 3D model's own environment ----------

def _free_gpus():
    try:
        q = subprocess.run("nvidia-smi --query-gpu=index,memory.free "
                           "--format=csv,noheader,nounits", shell=True,
                           capture_output=True, text=True, timeout=20).stdout
        rows = [tuple(int(v) for v in l.split(",")) for l in q.splitlines() if l.strip()]
    except Exception:
        return []
    return [g for g, f in sorted(rows, key=lambda t: -t[1]) if f >= GPU_FREE_MB][:MAX_WORKERS]


def status(work):
    """What the 3D step has done so far: models finished and failed."""
    md = os.path.join(work, "models")
    if not os.path.isdir(md):
        return {"done": 0, "failed": 0}
    names = os.listdir(md)
    return {"done": sum(1 for n in names if n.endswith(".json") and n[:5].isdigit()),
            "failed": sum(1 for n in names if n.endswith(".err"))}


def build_models(work, n_models, cancelled=lambda: False, progress=lambda f: None,
                 phase=lambda t: None):
    """Run workers until every object is modelled. -> dict for the job's stats.

    The cards are shared, so a lack of room is waited out, never failed:
    - no card with room: wait, saying so, and start when one frees;
    - a worker that exits with objects left (it died, or the card filled
      while it loaded): another is started when there is room;
    - a second card freeing up mid-run gets a second worker.
    Workers take objects from one shared list, so none is lost or done twice.
    When every object is in, one short run applies the colour grade.
    """
    ok, why = available()
    if not ok:
        return {"state": "unavailable", "detail": why}
    if n_models == 0:
        return {"state": "nothing_to_model"}
    os.makedirs(os.path.join(work, "models"), exist_ok=True)
    py = os.path.join(HOME, "env", "bin", "python")
    repo = os.path.join(HOME, "sam-3d-objects")
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scene3d_worker.py")
    env = dict(os.environ, CONDA_PREFIX=os.path.join(HOME, "env"),
               CUDA_HOME=os.path.join(HOME, "env"),
               PATH=os.path.join(HOME, "env", "bin") + ":" + os.environ.get("PATH", ""))
    env.pop("PYTHONPATH", None)
    n_launch = 0

    def launch(args, gpu):
        nonlocal n_launch
        n_launch += 1
        log = open(os.path.join(work, "worker_%d.log" % n_launch), "a")
        return subprocess.Popen([py, script, work, repo] + args, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True,
                                env=dict(env, CUDA_VISIBLE_DEVICES=str(gpu)))

    def kill(p):
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGTERM)
        except Exception:
            pass

    # Fences, and trees and vehicles past the model limit: built from their
    # measurements, on the CPU, now.
    props = launch(["props"], "")
    objs = json.load(open(os.path.join(work, "objects.json"))).get("objects", [])
    n_bld = sum(1 for o in objs if o.get("how") == "sam3d")

    def bld_left():
        md = os.path.join(work, "models")
        names = set(os.listdir(md))
        return sum(1 for o in objs if o.get("how") == "sam3d"
                   and "%05d.json" % o["id"] not in names and "%05d.err" % o["id"] not in names)

    running = {}                                   # gpu -> process
    t0, waited, last_look = time.time(), 0.0, 0.0
    try:
        while True:
            if cancelled():
                for p in list(running.values()) + [props]:
                    kill(p)
                return {"state": "cancelled", **status(work)}
            running = {g: p for g, p in running.items() if p.poll() is None}
            st = status(work)
            left = bld_left() if n_bld else 0
            progress(min(0.98, (st["done"] + st["failed"]) / max(n_models, 1)))
            if left <= 0 and not running and props.poll() is not None:
                break
            # More hands while there is work: a card with room and no worker.
            if left > 0 and len(running) < MAX_WORKERS and time.time() - last_look > 20:
                last_look = time.time()
                for g in _free_gpus():
                    if g not in running and len(running) < MAX_WORKERS and left > len(running):
                        running[g] = launch(["build"], g)
            if left > 0 and not running:
                phase("waiting for a free graphics card for the 3D models - the cards are in use "
                      "by other work; the run continues by itself when one frees up")
                waited += 4
            elif running or props.poll() is None:
                phase("building 3D models (%d of %d)" % (st["done"], n_models))
            time.sleep(4)
        st = status(work)
        if st["done"]:
            phase("colour grading the scene")
            g = (_free_gpus() or [0])[0]
            p = launch(["enhance"], g)
            try:
                p.wait(timeout=900)
            except subprocess.TimeoutExpired:
                kill(p)
        return {"state": "done", "workers_started": n_launch, "secs": round(time.time() - t0),
                "waited_for_card_s": round(waited),
                "enhanced": os.path.exists(os.path.join(work, "models", "enhanced.json")), **st}
    finally:
        for p in list(running.values()) + [props]:
            if p.poll() is None:
                kill(p)


def scene_payload(work):
    """The objects and finished models, for /area/{job}/scene3d."""
    path = os.path.join(work, "objects.json")
    if not os.path.exists(path):
        return {"objects": [], "models": [], "version": 1}
    objs = json.load(open(path)).get("objects", [])
    md = os.path.join(work, "models")
    models = []
    if os.path.isdir(md):
        for n in sorted(os.listdir(md)):
            if n.endswith(".json") and n[:5].isdigit() and \
                    os.path.exists(os.path.join(md, n[:5] + ".glb")):
                try:
                    models.append(json.load(open(os.path.join(md, n))))
                except ValueError:
                    pass
    enh = os.path.join(md, "enhanced.json")
    version = json.load(open(enh)).get("version", 2) if os.path.exists(enh) else 1
    return {"objects": [{k: o.get(k) for k in ("id", "cls", "area_m2", "ring", "lon", "lat",
                                              "model", "h_meas", "how")}
                        for o in objs],
            "models": models, "version": version}
