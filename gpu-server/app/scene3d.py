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
# Objects modelled per run, largest buildings first. 0 = no limit: every
# building, tree and vehicle found gets its own 3D model (the operator's
# choice, 2026-12-23 - a run takes as long as it takes). A model costs about
# 3.6 s of wall time with three workers, so Repalle's ~1,250 objects are a run
# of roughly 75-80 minutes. Set SCENE3D_MAX_MODELS to cap it again.
MAX_MODELS = int(os.environ.get("SCENE3D_MAX_MODELS", "0"))
# A worker peaks at 17.7 GB. With running out of memory now waited out and
# retried rather than failed, a card with 18.5 GB free is worth starting on.
GPU_FREE_MB = int(os.environ.get("SCENE3D_GPU_FREE_MB", "18500"))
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


# --- trees and vehicles found by name ------------------------------------------
#
# The object finder (the one the satellite building pass already ships) is
# asked for each kind by name over the drawn area, read at 10 cm in chips
# with a 30 m overlap; a mask cut by an inner chip edge is left to the
# neighbouring chip that holds it whole. Loaded for this step and freed after.
THING_RES = 0.10
THING_CHIP, THING_STRIDE = 1008, 700
THING_PROMPTS = {"tree": (4, 400), "car": (4, 30), "truck": (10, 80), "bus": (15, 80)}
# 0 = keep every tree and vehicle found (Repalle hit the old 600-tree cap
# exactly, so trees were being dropped). Set either to cap them again.
MAX_TREES = int(os.environ.get("SCENE3D_MAX_TREES", "0"))
MAX_VEHICLES = int(os.environ.get("SCENE3D_MAX_VEHICLES", "0"))
# The object finder has a fixed 200 object slots: at most 200 of one kind per
# image it is shown. A chip that comes within 10 of it is looked at again as
# nine half-size chips at twice the resolution, recursively, so a dense area
# is never cut off; every such chip is listed here and in the run's stats
# ("resolved": false only if the image's own resolution stopped the split).
SAM_SLOTS = 200
SATURATED = []


def things(src, aoi, buildings=(), cancelled=lambda: False, progress=lambda f: None):
    """-> [(cls, polygon in src CRS, score)] or None if cancelled."""
    import cv2
    import torch
    import safetensors.torch
    from PIL import Image
    from rasterio.enums import Resampling
    from rasterio.transform import Affine
    from rasterio.windows import from_bounds
    from shapely.geometry import Polygon
    from shapely.strtree import STRtree
    import bldgchange_arch as BA
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = build_sam3_image_model(load_from_HF=False, device="cpu", enable_inst_interactivity=False,
                               bpe_path=BA.BPE_VOCAB if os.path.exists(BA.BPE_VOCAB) else None)
    sd = safetensors.torch.load_file(BA.SAM3_WEIGHTS, device="cpu")
    m.load_state_dict({k.replace("detector.", ""): v for k, v in sd.items() if "detector" in k}, strict=False)
    del sd
    m = m.to(dev).eval()
    proc = Sam3Processor(m, resolution=1008, device=dev, confidence_threshold=0.30)
    src_res = abs(src.transform.a) if src.crs and src.crs.is_projected else THING_RES / 4
    C = THING_CHIP

    def look(bb, res, kinds, edges, depth):
        """Run the finder on one chip for `kinds`. A kind that fills the
        finder's 200 slots is looked at again as 9 overlapping half-size
        chips read at twice the resolution (real detail from the source, not
        an upscale), replacing this chip's answer for that kind. Repeats
        until no chip is full or the source's own resolution is reached.

        edges: (left, top, right, bottom) - drop a mask touching that side,
        because the neighbouring chip holds it whole."""
        a = src.read([1, 2, 3], window=from_bounds(*bb, src.transform),
                     out_shape=(3, C, C), boundless=True, fill_value=0,
                     resampling=Resampling.average)
        if a.max() == 0:
            return []
        rgb = np.moveaxis(a, 0, -1)
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb / max(np.percentile(rgb, 99), 1) * 255, 0, 255).astype(np.uint8)
        tr = Affine(res, 0, bb[0], 0, -res, bb[3])
        out, full = [], []
        with torch.no_grad():
            st = proc.set_image(Image.fromarray(np.ascontiguousarray(rgb)))
            for cls in kinds:
                amin, amax = THING_PROMPTS[cls]
                if hasattr(proc, "reset_all_prompts"):
                    proc.reset_all_prompts(st)
                st = proc.set_text_prompt(cls, st)
                ms = st["masks"]
                sc = st["scores"].detach().cpu().numpy()
                if len(sc) >= SAM_SLOTS - 10:
                    can = res / 2 >= src_res * 0.8 and depth < 4
                    SATURATED.append({"kind": cls, "found": int(len(sc)), "res_m": round(res, 3),
                                      "chip_xy": [round(bb[0], 1), round(bb[3], 1)],
                                      "resolved": bool(can)})
                    print("[scene3d] %s: %d of %d slots in a %.0f m chip at %.0f cm - %s"
                          % (cls, len(sc), SAM_SLOTS, C * res, res * 100,
                             "looking again in finer chips" if can else
                             "already at the image's own resolution"), flush=True)
                    if can:
                        full.append(cls)
                        continue
                for j in range(len(sc)):
                    mk = ms[j, 0].detach().cpu().numpy().astype(np.uint8)
                    cs, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    if not cs:
                        continue
                    cc = max(cs, key=cv2.contourArea)
                    if len(cc) < 4:
                        continue
                    bx, by, bw, bh = cv2.boundingRect(cc)
                    if ((bx <= 2 and edges[0]) or (by <= 2 and edges[1]) or
                            (bx + bw >= C - 2 and edges[2]) or (by + bh >= C - 2 and edges[3])):
                        continue
                    pts = [tr * (float(q[0][0]) + .5, float(q[0][1]) + .5) for q in cc]
                    pg = Polygon(pts).buffer(0).simplify(0.15)
                    if pg.geom_type == "MultiPolygon":
                        pg = max(pg.geoms, key=lambda g: g.area)
                    if pg.is_empty or pg.geom_type != "Polygon" or not (amin <= pg.area <= amax):
                        continue
                    if not aoi.contains(pg.centroid):
                        continue
                    out.append((cls, pg, float(sc[j])))
        if full:
            # 3 x 3 half-size chips, half overlapping, covering this chip.
            half = C * res / 2
            for i in range(3):
                for jj in range(3):
                    if cancelled():
                        return out
                    sx0 = bb[0] + i * half / 2
                    sy1 = bb[3] - jj * half / 2
                    sub = (sx0, sy1 - half, sx0 + half, sy1)
                    se = (i > 0 or edges[0], jj > 0 or edges[1],
                          i < 2 or edges[2], jj < 2 or edges[3])
                    out += look(sub, res / 2, full, se, depth + 1)
        return out

    try:
        x0, y0, x1, y1 = aoi.bounds
        W = int((x1 - x0) / THING_RES)
        H = int((y1 - y0) / THING_RES)
        rows = list(range(0, max(H - C, 0) + THING_STRIDE, THING_STRIDE))
        cols = list(range(0, max(W - C, 0) + THING_STRIDE, THING_STRIDE))
        total, k, found = len(rows) * len(cols), 0, []
        SATURATED.clear()
        for r0 in rows:
            for c0 in cols:
                k += 1
                if cancelled():
                    return None
                bx0 = x0 + c0 * THING_RES
                by1 = y1 - r0 * THING_RES
                bb = (bx0, by1 - C * THING_RES, bx0 + C * THING_RES, by1)
                edges = (c0 > 0, r0 > 0, c0 + C < W, r0 + C < H)
                found += look(bb, THING_RES, list(THING_PROMPTS), edges, 0)
                progress(k / max(total, 1))
        if cancelled():
            return None
    finally:
        del proc, m
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
    # One object per thing, across chip overlaps and across the kinds; what
    # mostly lies on a building is part of that building's model. Indexed, so
    # thousands of objects stay quick.
    found.sort(key=lambda t: -t[2])
    btree = STRtree(list(buildings)) if buildings else None
    ftree = STRtree([g for _, g, _ in found]) if found else None
    kept_ix, keep = set(), []
    for i, (cls, g, scr) in enumerate(found):
        if btree is not None:
            on_b = sum(g.intersection(buildings[j]).area for j in btree.query(g))
            if on_b > 0.5 * g.area:
                continue
        dup = False
        for j in ftree.query(g):
            if j in kept_ix:
                q = found[j][1]
                if q.intersects(g) and q.intersection(g).area / min(q.area, g.area) > 0.6:
                    dup = True
                    break
        if dup:
            continue
        kept_ix.add(i)
        keep.append((cls, g, scr))
    trees = sorted([t for t in keep if t[0] == "tree"], key=lambda t: -t[1].area)[:MAX_TREES or None]
    veh = [t for t in keep if t[0] != "tree"][:MAX_VEHICLES or None]
    return veh + trees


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
        d = os.path.join(work, "crops", "%05d" % o["id"])
        if o.get("how") in ("sam3d", "measured", "ground") and not os.path.exists(os.path.join(d, "roof.jpg")):
            bb = (cx - hs, cy - hs, cx + hs, cy + hs)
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
    # Written whole and swapped in, so a worker reading the list while the
    # job adds to it never sees half of it.
    tmp = os.path.join(work, "objects.json.tmp")
    with open(tmp, "w") as fh:
        json.dump({"objects": out}, fh)
    os.replace(tmp, os.path.join(work, "objects.json"))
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


def build_models(work, cancelled=lambda: False, progress=lambda f: None,
                 phase=lambda t: None):
    """Run workers until every listed object is modelled. -> stats dict.

    Started as soon as the buildings are listed, while the job's other
    detectors are still running; the rest of the objects join the list when
    they are found and the job writes `objects.final`. Until then this keeps
    quiet on the job's bar and phase line, which belong to the detectors.

    The cards are shared, so a lack of room is waited out, never failed:
    no card with room -> wait; a worker that exits with work left -> another
    when there is room; a second card freeing up -> a second worker. Workers
    take objects from one shared list, so none is lost or done twice. Fences,
    ground cover and trees/vehicles past the model limit are built on the
    CPU in parallel with all of that. Then one colour grade for the scene.
    """
    ok, why = available()
    if not ok:
        return {"state": "unavailable", "detail": why}
    md = os.path.join(work, "models")
    os.makedirs(md, exist_ok=True)
    final = os.path.join(work, "objects.final")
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

    def listing():
        try:
            objs = json.load(open(os.path.join(work, "objects.json"))).get("objects", [])
        except (OSError, ValueError):
            objs = []
        names = set(os.listdir(md))
        done = lambda o: ("%05d.json" % o["id"]) in names or ("%05d.err" % o["id"]) in names
        sam_left = sum(1 for o in objs if o.get("how") == "sam3d" and not done(o))
        n_models = sum(1 for o in objs if o.get("model"))
        return objs, sam_left, n_models

    running, props = {}, None
    t0, waited, last_look = time.time(), 0.0, 0.0
    try:
        while True:
            if cancelled():
                for p in list(running.values()) + ([props] if props else []):
                    kill(p)
                return {"state": "cancelled", **status(work)}
            running = {g: p for g, p in running.items() if p.poll() is None}
            is_final = os.path.exists(final)
            objs, left, n_models = listing()
            if is_final and props is None:
                props = launch(["props"], "")           # CPU only
            st = status(work)
            if is_final:
                progress(min(0.98, (st["done"] + st["failed"]) / max(n_models, 1)))
            if is_final and left <= 0 and not running and props is not None and props.poll() is not None:
                break
            if left > 0 and len(running) < MAX_WORKERS and time.time() - last_look > 20:
                last_look = time.time()
                for g in _free_gpus():
                    if g not in running and len(running) < MAX_WORKERS and left > len(running):
                        running[g] = launch(["build"], g)
            if is_final:
                if left > 0 and not running:
                    phase("waiting for a free graphics card for the 3D models - the cards are in "
                          "use by other work; the run continues by itself when one frees up")
                    waited += 4
                else:
                    phase("building 3D models (%d of %d)" % (st["done"], n_models))
            elif left > 0 and not running:
                waited += 4
            time.sleep(4)
        st = status(work)
        return {"state": "done", "workers_started": n_launch, "secs": round(time.time() - t0),
                "waited_for_card_s": round(waited),
                "enhanced": os.path.exists(os.path.join(md, "enhanced.json")), **st}
    finally:
        for p in list(running.values()) + ([props] if props else []):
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
