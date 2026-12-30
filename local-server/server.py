"""Local data server: one folder in, map layers out.

Speaks the SAME API as gpu-server/ (/api/health, /imagery, /jobs,
/imagery/{id}/tiles/..., /results/{job}/{layer}.geojson), so the existing webapp
works against it unchanged — no frontend edits, no redeploy.

Drop files into the data folder and they are mapped automatically:
  *.tif *.tiff *.vrt            -> imagery (drone or satellite)
  *.gpkg *.geojson *.json *.shp -> result layers, attached to the imagery they
                                   overlap (buildings / roads / waterbodies /
                                   openareas / road_damage / change layers)
District, kind and capture year are read from the file name; resolution, size and
bounds are read from the raster itself. The folder is re-scanned automatically,
so new files appear without a restart.

No GPU and no database: the catalog is rebuilt in memory from the folder.
"""
import json
import os
import re
import threading
import time
from pathlib import Path

import numpy as np
import pyogrio
import rasterio
import shapely
import shapely.ops
from fastapi import Body, FastAPI, HTTPException, Query, Request
from starlette.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from rasterio.warp import transform_bounds
from rio_tiler.io import Reader
from rio_tiler.models import ImageData

DATA_DIR = Path(os.environ.get("GEO_DATA_DIR", r"D:\GEO_SERVE"))

# The model server, reverse-proxied under this one (see _proxy below).
#
# Both servers used to publish their tunnel address to the same R2 key, so
# whichever started last won and the webapp sent model requests to whoever
# answered - usually this one, which has no /hisup route, so delineation came
# back "Not Found". One public address that serves both removes the race
# instead of ordering around it.
GPU_SERVER = os.environ.get("GPU_SERVER_URL", "http://127.0.0.1:8800").rstrip("/")
# The inland-water module needs no GPU, no weights and no model code: it is
# Sentinel-2 retrieval, a SQLite store and arithmetic. So it can be served by
# its own process on another port while the model servers are busy with long
# jobs that must not be restarted - which is the case this was added for.
# Unset, inland water goes to the model server like every other prefix.
IW_SERVER = os.environ.get("INLAND_WATER_URL", "").rstrip("/") or GPU_SERVER

# The 3D digital twin, served from this machine at /twin.
#
# It is 2.3 GB of baked tiles, meshes and textures, so it can never ship in
# the Vercel bundle - the webapp embeds it from whichever serving host won
# the registry, which is this one. Pointed at the folder by environment so
# the other laptop can hold its copy anywhere; unset or missing, /twin
# answers 404 and the webapp's Digital Twin page says the twin is not
# mounted on this host rather than showing a blank frame.
TWIN_DIR = Path(os.environ.get(
    "TWIN_DIR",
    r"D:\DSM\Ongole_Drone_3D_Digital_Twin-20261213T125845Z-1-001\Ongole_Drone_3D_Digital_Twin"))
# Prefixes the model server owns outright. Deliberately not /imagery or /jobs:
# both servers answer those from their own stores, and this one's answer is the
# correct one for the map.
#
# This tuple is documentation. What actually routes a request to the model
# server is the explicit @app.api_route list further down - adding a prefix
# here and nowhere else gets a 404, which is exactly what happened to /height.
GPU_PREFIXES = ("/hisup/", "/roadnet/", "/landcover/", "/waterchange/",
                "/area", "/pothole/", "/predict", "/change-detection",
                "/r2/", "/height", "/inland-water/")
# A four-resolution pass over a large image is minutes, not seconds.
GPU_TIMEOUT = float(os.environ.get("GPU_PROXY_TIMEOUT", "900"))

RASTER_EXT = {".tif", ".tiff", ".vrt"}
VECTOR_EXT = {".gpkg", ".geojson", ".json", ".shp"}
RESCAN_SEC = 5.0
SETTLE = 20.0          # ignore files written less than this long ago
CACHE_DIR = Path(os.environ.get("GEO_CACHE_DIR", str(DATA_DIR) + "_cache"))
# 88, not 72: at 3-4 cm a tile is mostly fine detail, which is exactly what low
# WEBP quality destroys — kerbs, markings and potholes smear. The extra bytes are
# worth it, and cached tiles are served straight from disk anyway.
TILE_Q = int(os.environ.get("GEO_TILE_QUALITY", 88))
# Districts that get their own section in the webapp's layer rail.
DISTRICTS = ["ongole", "guntur", "vijayawada", "nellore", "kurnool", "tirupati",
             "kakinada", "rajahmundry", "anantapur", "kadapa", "eluru", "chittoor",
             "visakhapatnam", "narasaraopet", "tenali", "bapatla", "chirala"]
DEFAULT_DISTRICT = os.environ.get("GEO_DEFAULT_DISTRICT", "ongole").lower()

# Layer name -> pattern, most specific first (a "new buildings" file must not
# become plain "buildings", and "road damage" must not become "roads").
LAYER_RULES = [
    # District runs (gpu-server/run_ongole_centre.sh). Checked first because
    # their file names also contain generic words - "buildings", "water" -
    # that the rules below would claim. publish_district_change.py writes
    # one verdict per file under these names.
    #
    # The model's building detections get their own kind: under the 2017
    # image a plain "buildings" layer is the 48,968-building municipal
    # survey, and two files offering one kind show only the larger.
    # Also a building run published from the webapp's Recent runs (tag "det").
    ("detected_buildings", r"^ongole_(2017|2026_sat_aligned|ori_drone|drone)_buildings$|_run_[a-z0-9]+_det$"),
    ("parking",            r"parking|_run_[a-z0-9]+_prk$"),
    ("altered_buildings",  r"bchg[_\- ]*(expanded|reduced|redeveloped)"),
    ("veg_gained",         r"vegchg[_\- ]*gained"),
    ("veg_built_over",     r"vegchg[_\- ]*built[_\- ]*over"),
    ("veg_bare",           r"vegchg[_\- ]*(x|bare)$"),
    ("veg_lost",           r"vegchg[_\- ]*lost"),
    ("floor_growth",       r"floorchg[_\- ]*vertical[_\- ]*growth"),
    ("floor_removal",      r"floorchg[_\- ]*possible[_\- ]*removal"),
    ("water_quality",      r"_wq_\d{8}"),
    ("pothole_depth",     r"potholedepth|pothole_depth|depth"),
    ("waterlog",          r"waterlog|ponding|flooding"),
    ("encroachment",      r"encroach"),
    ("road_damage",       r"damage|pothole|crack"),
    ("new_buildings",     r"(new|added)[_\- ]*(building|bldg|footprint)|building[_\- ]*new"),
    ("removed_buildings", r"(removed|demolish|lost)[_\- ]*(building|bldg)|building[_\- ]*(removed|lost)"),
    ("new_roads",         r"(new|added)[_\- ]*road|road[_\- ]*new"),
    # Road change publishes three verdicts and only one of them had a slot.
    # Without these two, "removed_roads" fell through to the plain `roads`
    # rule - every road that is GONE drawn on the map as a road that is
    # there, which is worse than not publishing it.
    ("demolished_roads",  r"(removed|lost|gone|closed|demolish\w*)[_\- ]*road|road[_\- ]*(removed|lost|gone|demolish\w*)"),
    ("extended_roads",    r"(extend\w*|lengthen\w*)[_\- ]*road|road[_\- ]*(extend\w*|lengthen\w*)"),
    ("widened_roads",     r"(widened|widen|wider)[_\- ]*road|road[_\- ]*(widened|widen|wider)"),
    ("water_gained",      r"water[_\- ]*(gain|gained|increase)"),
    ("water_lost",        r"water[_\- ]*(lost|loss|decrease)"),
    # The land-cover classes that are not already a layer kind here.
    #
    # Land use writes one layer per class, and only building, road and water
    # had anywhere to go - tree, agriculture, bareland, rangeland and
    # developed all fell through to "cannot tell which layer this is" and
    # never appeared under any image. Placed ABOVE the generic rules so
    # "developed" is not read as a building and "rangeland" not as an open
    # area; both are land-cover classes in their own right, with their own
    # meaning in a land-use return.
    ("trees",             r"^tree|tree[_\- ]*cover|canopy|vegetation"),
    ("agriculture",       r"agricultur|cropland|farmland"),
    ("bareland",          r"bareland|bare[_\- ]*land|bare[_\- ]*soil"),
    ("rangeland",         r"rangeland|range[_\- ]*land|grassland|scrub"),
    ("developed",         r"^developed|built[_\- ]*up|builtup|impervious"),
    ("buildings",         r"build|bldg|footprint|structure"),
    ("roads",             r"road|street|centre?line|carriageway|lane"),
    ("waterbodies",       r"water|lake|tank|pond|canal|river"),
    ("openareas",         r"open|vacant|plot|barren|empty"),
]
# Land-use classes that share a name with a detection layer get their own.
LANDUSE_KIND = {"building": "lu_built", "road": "lu_road", "water": "lu_water"}
CHANGE_LAYERS = {"altered_buildings", "veg_gained", "veg_built_over", "veg_bare",
                 "veg_lost", "floor_growth", "floor_removal",
                 "new_buildings", "removed_buildings", "new_roads",
                 "demolished_roads", "extended_roads", "widened_roads",
                 "water_gained", "water_lost"}
# Task each layer is published under, so the webapp's task filters match.
TASK_FOR = {"road_damage": "pothole", "pothole_depth": "pothole",
            "waterlog": "segment", "encroachment": "segment",
            **{k: "change" for k in CHANGE_LAYERS}}
GENERIC_TOKENS = {"ongole", "guntur", "final", "clip", "clipped", "output", "result",
                  "results", "data", "layer", "merged", "copy", "new", "old", "v1", "v2", "v3"}

_lock = threading.Lock()
_cat = {"imagery": [], "jobs": [], "unmapped": [], "scanned": 0, "sig": None}


# ── metadata from file names ─────────────────────────────────────
def _tokens(name):
    return {t for t in re.split(r"[^A-Za-z0-9]+", name.lower()) if len(t) > 1}


def _year(name):
    m = re.search(r"(?<!\d)(19[89]\d|20[0-4]\d)(?!\d)", name)
    return m.group(1) if m else None


def _district(path):
    hay = " ".join([path.stem, *[p.name for p in path.parents if p != DATA_DIR.parent]]).lower()
    for d in DISTRICTS:
        if d in hay:
            return d
    return DEFAULT_DISTRICT


def _kind(name):
    # Token match, not \b: "_" is a word character, so r"\bsat\b" never fires on
    # "ongole_2017_sat".
    if _tokens(name) & {"sat", "satellite", "sentinel", "worldview", "planet",
                        "pleiades", "wv2", "wv3", "spot", "esri", "bing"}:
        return "satellite"
    if re.search(r"satellite|sentinel|worldview|pleiades", name.lower()):
        return "satellite"
    return "drone"


def _layer_of(name):
    n = name.lower()
    for layer, pat in LAYER_RULES:
        if re.search(pat, n):
            return layer
    return None


# ── rasters ──────────────────────────────────────────────────────
def _gsd_m(src):
    gsd = abs(src.transform.a)
    if src.crs and src.crs.to_epsg() == 4326:        # degrees -> metres
        lat = (src.bounds.top + src.bounds.bottom) / 2
        gsd = gsd * 111320 * max(0.1, abs(np.cos(np.deg2rad(lat))))
    return gsd


def _describe_raster(p):
    with rasterio.open(p) as src:
        if not src.crs:
            raise ValueError("raster has no CRS")
        b = transform_bounds(src.crs, "EPSG:4326", *src.bounds, densify_pts=21)
        ov = src.overviews(1)
        return {
            "bounds": [round(v, 7) for v in b], "crs": src.crs.to_string(),
            "gsd_m": round(float(_gsd_m(src)), 4), "width": src.width, "height": src.height,
            "bands": src.count, "dtype": src.dtypes[0], "overviews": list(ov),
        }


# ── vectors ──────────────────────────────────────────────────────
def _vector_layers(p):
    """One dict per readable layer: name, normalised layer, 4326 bounds, CRS, fields."""
    out = []
    try:
        names = pyogrio.list_layers(p)
    except Exception:
        return out
    for row in np.atleast_2d(names):
        ln = str(row[0])
        try:
            info = pyogrio.read_info(p, layer=ln)
        except Exception:
            continue
        tb = info.get("total_bounds")
        if tb is None or any(v is None or not np.isfinite(v) for v in tb):
            continue
        crs = info.get("crs") or "EPSG:4326"
        try:
            b = transform_bounds(crs, "EPSG:4326", *tb, densify_pts=21)
        except Exception:
            continue
        if not all(np.isfinite(b)):
            continue
        # name the layer from the file name first, falling back to the layer name
        norm = _layer_of(Path(p).stem) or _layer_of(ln)
        # A land-use file's building, road and water classes are areas of a
        # classified raster, not the footprints, carriageways and water
        # bodies those layer kinds mean. Filed as "buildings" they replaced
        # the empty footprint layer under the 2026 image with land-use blobs.
        if re.search(r"land[_\- ]?(use|cover)", Path(p).stem, re.I):
            norm = LANDUSE_KIND.get(ln.lower(), norm)
        out.append({"src_layer": ln, "layer": norm, "bounds": [float(v) for v in b],
                    "features": int(info.get("features") or 0),
                    "gtype": str(info.get("geometry_type") or ""),
                    "crs": str(crs),
                    # fields comes back as a numpy array: test for None, not truthiness
                    "fields": [str(f) for f in (info.get("fields")
                                                if info.get("fields") is not None else [])]})
    return out


def _overlap(vb, ib):
    """fraction of the vector's bbox that falls inside the imagery bbox"""
    w = max(0.0, min(vb[2], ib[2]) - max(vb[0], ib[0]))
    h = max(0.0, min(vb[3], ib[3]) - max(vb[1], ib[1]))
    va = max((vb[2] - vb[0]) * (vb[3] - vb[1]), 1e-12)
    return (w * h) / va


def _best_imagery(imgs, vpath, vbounds, vlayer):
    """Score every image and return the best host for this vector layer."""
    vt = _tokens(Path(vpath).stem) - GENERIC_TOKENS
    vy = _year(Path(vpath).stem)
    best, bestscore = None, 0.0
    for im in imgs:
        frac = _overlap(vbounds, im["bounds"])
        if frac < 0.05:
            continue
        s = 3.0 * frac
        iy = im.get("captured")
        if vy and iy:
            s += 5.0 if vy == iy else -6.0
        s += 2.0 * len(vt & (_tokens(im["name"]) - GENERIC_TOKENS))
        if im.get("district") and im["district"] in Path(vpath).stem.lower():
            s += 1.0
        # a change layer belongs on the newer image of a pair
        if vlayer in CHANGE_LAYERS and iy:
            s += 0.5
        if s > bestscore:
            best, bestscore = im, s
    return best, bestscore


# ── folder scan ──────────────────────────────────────────────────
def _usable(p):
    # Anything under a folder starting with "_" is working data, not a layer to
    # publish: _kb holds the road signal, raw model output and knowledge bases,
    # and they were being served as imagery and as a damage layer.
    if any(part.startswith("_") for part in p.relative_to(DATA_DIR).parts[:-1]):
        return False
    """A data file that is not still being written.

    GDAL writes .tmp/partial files while converting; picking one up mid-write
    publishes a broken 12 MB "image" to the map, so anything touched in the last
    SETTLE seconds is ignored until it stops changing.
    """
    if not p.is_file() or p.name.startswith("."):
        return False
    if p.suffix.lower() not in (RASTER_EXT | VECTOR_EXT):
        return False
    if any(p.name.lower().endswith(x) for x in (".tmp", ".aux.xml", ".part", ".download")):
        return False
    try:
        return time.time() - p.stat().st_mtime > SETTLE
    except OSError:
        return False


def _signature():
    sig = []
    if not DATA_DIR.is_dir():
        return None
    for p in sorted(DATA_DIR.rglob("*")):
        if _usable(p):
            try:
                st = p.stat()
            except OSError:
                continue
            sig.append((str(p), int(st.st_mtime), st.st_size))
    return tuple(sig)


def _scan():
    """Rebuild the catalog from the data folder."""
    imgs, unmapped = [], []
    if not DATA_DIR.is_dir():
        return {"imagery": [], "jobs": [], "unmapped": [f"data folder not found: {DATA_DIR}"],
                "scanned": time.time(), "sig": None}

    files = [p for p in sorted(DATA_DIR.rglob("*")) if _usable(p)]
    # optional overrides: meta.json = {"<file name or stem>": {district, kind, captured, name}}
    over = {}
    mp = DATA_DIR / "meta.json"
    if mp.is_file():
        try:
            over = {k.lower(): v for k, v in json.loads(mp.read_text(encoding="utf-8")).items()}
        except Exception as e:
            unmapped.append(f"meta.json unreadable: {e}")

    for p in [f for f in files if f.suffix.lower() in RASTER_EXT]:
        try:
            meta = _describe_raster(p)
        except Exception as e:
            unmapped.append(f"{p.name}: unreadable raster ({str(e)[:70]})")
            continue
        o = over.get(p.name.lower()) or over.get(p.stem.lower()) or {}
        st = p.stat()
        img = {
            "id": re.sub(r"[^a-z0-9]+", "-", p.stem.lower()).strip("-") or "img",
            "name": o.get("name") or p.stem,
            "kind": (o.get("kind") or _kind(p.stem)).lower(),
            "district": (o.get("district") or _district(p)).lower(),
            "captured": o.get("captured") or _year(p.stem),
            "status": "ready", "error": None,
            # Sent from the webapp (imagery_upload.py): listed under "Uploaded
            # imagery" in the rail, not among the district's own surveys.
            "uploaded": "uploads" in p.relative_to(DATA_DIR).parts[:-1],
            "source_bytes": st.st_size, "cog_bytes": st.st_size,
            "created": st.st_mtime, "_path": str(p),
            **meta,
        }
        if not meta["overviews"] and max(meta["width"], meta["height"]) > 8000:
            img["error"] = "no internal overviews — low zoom levels will be slow"
        imgs.append(img)

    # unique ids even if two folders hold the same stem
    seen = {}
    for im in imgs:
        n = seen.get(im["id"], 0)
        seen[im["id"]] = n + 1
        if n:
            im["id"] = f"{im['id']}-{n + 1}"

    # vectors -> synthetic jobs on their host imagery
    byjob = {}
    for p in [f for f in files if f.suffix.lower() in VECTOR_EXT]:
        lays = _vector_layers(str(p))
        if not lays:
            unmapped.append(f"{p.name}: no readable vector layers")
            continue
        for L in lays:
            ln, norm, vb, nfeat, gtype = (L["src_layer"], L["layer"], L["bounds"],
                                          L["features"], L["gtype"])
            if not norm:
                unmapped.append(f"{p.name}:{ln}: cannot tell which layer this is "
                                f"(name it *buildings*, *roads*, *water*, *open* or *damage*)")
                continue
            host, sc = _best_imagery(imgs, str(p), vb, norm)
            if not host:
                unmapped.append(f"{p.name}:{ln} ({norm}): no imagery overlaps it")
                continue
            task = TASK_FOR.get(norm, "segment")
            jid = f"{host['id']}-{task}"
            j = byjob.setdefault(jid, {
                "id": jid, "imagery_id": host["id"], "task": task, "status": "done",
                "progress": 1.0, "message": "from local folder", "device": "local",
                "layers": {}, "stats": {}, "params": {},
                "created": time.time(), "started": time.time(), "finished": time.time(),
                "_sources": {},
            })
            # Two layers can normalise to the same name (road_centerlines and
            # road_polygons both -> "roads"). The webapp draws a fill, so the
            # polygon layer wins; otherwise the richer one does.
            #
            # "Richer" is a proxy for "better" and it is the wrong proxy when
            # the two layers are a raw model dump and a checked version of the
            # same thing. The 2026 water segmentation draws 475 polygons over
            # 1,059 ha of Ongole; the near-infrared check confirms 112 of them
            # over 185 ha and throws out the rest as dry ground - mostly pale
            # rooftops and building shadow. Counting features, the wrong layer
            # wins by 4 to 1, and the map shows water over the middle of the
            # city.
            #
            # So an explicit marker in the layer name outranks the count. A
            # file an operator published as *_confirmed or *_verified is a
            # statement that someone checked it, and that beats volume.
            if norm in j["_sources"]:
                checked = r"confirm|verified|validated"
                new_chk = bool(re.search(checked, ln, re.I))
                old_chk = bool(re.search(checked, j["_sources"][norm]["layer"], re.I))
                new_poly = "polygon" in gtype.lower()
                old_poly = "polygon" in j["_sources"][norm]["gtype"].lower()
                if new_chk != old_chk:
                    keep_new = new_chk
                elif new_poly != old_poly:
                    keep_new = new_poly
                else:
                    keep_new = nfeat > j["layers"][norm]
                if not keep_new:
                    continue
            j["layers"][norm] = nfeat
            j["_sources"][norm] = {"path": str(p), "layer": ln, "gtype": gtype,
                                   "crs": L["crs"], "fields": L["fields"]}

    return {"imagery": imgs, "jobs": list(byjob.values()), "unmapped": unmapped,
            "scanned": time.time(), "sig": _signature()}


def refresh(force=False):
    with _lock:
        if not force and time.time() - _cat["scanned"] < RESCAN_SEC:
            return _cat
        sig = _signature()
        if not force and sig == _cat["sig"]:
            _cat["scanned"] = time.time()
            return _cat
        new = _scan()
        _cat.update(new)
        print(f"[scan] {len(new['imagery'])} imagery, "
              f"{sum(len(j['layers']) for j in new['jobs'])} result layers"
              + (f", {len(new['unmapped'])} unmapped" if new["unmapped"] else ""), flush=True)
        return _cat


def _watcher():
    while True:
        time.sleep(RESCAN_SEC)
        try:
            refresh()
        except Exception as e:
            print("[scan] failed:", e, flush=True)


# ── tiles ────────────────────────────────────────────────────────
# One open dataset PER THREAD. A GDAL dataset is not thread-safe: sharing a
# single Reader across the server's worker threads crashes the process outright
# (no traceback — it dies mid-request), and the map asks for 10-20 tiles at once,
# so it was only a matter of time. Thread-local readers keep the speed of a warm
# handle without the sharing.
_tls = threading.local()


def _reader(path):
    cache = getattr(_tls, "readers", None)
    if cache is None:
        cache = _tls.readers = {}
    r = cache.get(path)
    if r is None:
        r = cache[path] = Reader(path)
    return r


def _tile(path, z, x, y, fmt="webp", size=256):
    img = _reader(path).tile(x, y, z, tilesize=size)
    arr = img.data
    if arr.shape[0] >= 4:                      # RGBA drone imagery: band 4 is alpha
        img = ImageData(arr[:3], mask=arr[3], crs=img.crs, bounds=img.bounds)
    elif arr.dtype != np.uint8:                # DSM / index rasters: stretch to 8-bit
        v = arr[0][img.mask > 0] if img.mask is not None and (img.mask > 0).any() else arr[0].ravel()
        if v.size:
            lo, hi = np.percentile(v, [2, 98])
            img = img.rescale(in_range=((float(lo), float(hi) if hi > lo else float(lo) + 1),))
    if fmt == "png":
        return img.render(img_format="PNG")
    return img.render(img_format="WEBP", quality=TILE_Q)


def _cached_tile(img_id, path, z, x, y, fmt, size):
    """Render once, then serve from disk. Panning back over an area is instant."""
    # quality is part of the key: changing it must not serve tiles rendered at
    # the old setting, and old ones simply fall out of use rather than needing
    # the cache to be wiped.
    key = CACHE_DIR / f"{img_id}@q{TILE_Q}" / str(size) / str(z) / str(x) / f"{y}.{fmt}"
    try:
        if key.is_file() and key.stat().st_mtime >= os.path.getmtime(path):
            return key.read_bytes()
    except OSError:
        pass
    data = _tile(path, z, x, y, fmt=fmt, size=size)
    if data:
        try:
            key.parent.mkdir(parents=True, exist_ok=True)
            tmp = key.with_suffix(key.suffix + ".part")
            tmp.write_bytes(data)
            os.replace(tmp, key)
        except OSError:
            pass
    return data


# ── app ──────────────────────────────────────────────────────────
app = FastAPI(title="local geo server")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o for o in os.environ.get("CORS_ORIGINS", "").split(",") if o] or ["*"],
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=False, allow_methods=["*"], allow_headers=["*"],
)


@app.middleware("http")
async def private_network(request, call_next):
    """Chrome needs this to let an https:// page call a server on the local network."""
    resp = await call_next(request)
    resp.headers["Access-Control-Allow-Private-Network"] = "true"
    return resp


# ── the 3D digital twin ──────────────────────────────────────────
# Mounted rather than proxied: it is ordinary static files, and StaticFiles
# answers range requests, which is what lets the browser stream one 0.12 m
# LOD tile at a time out of a 2.1 GB directory instead of pulling the lot.
#
# Mounted only if the folder is actually here. A machine without the twin
# should say so through /api/health, not raise at import and take the whole
# data server down with it - the imagery and the models have nothing to do
# with the twin.
TWIN_OK = TWIN_DIR.is_dir() and (TWIN_DIR / "index.html").exists()
if TWIN_OK:
    from fastapi.staticfiles import StaticFiles

    app.mount("/twin", StaticFiles(directory=str(TWIN_DIR), html=True), name="twin")
    print("[twin] serving %s at /twin" % TWIN_DIR, flush=True)
else:
    print("[twin] not mounted - no index.html under %s (set TWIN_DIR)" % TWIN_DIR, flush=True)


def _public(d):
    return {k: v for k, v in d.items() if not k.startswith("_")}


_GPU_LAST = {"at": 0.0, "data": None, "ok": False}
# How long a last-known-good health answer stays usable when a probe times
# out. Long enough to ride out a busy model server, short enough that a real
# crash still shows up promptly.
GPU_HEALTH_GRACE = float(os.environ.get("GPU_HEALTH_GRACE", "45"))


# How long an answer counts as fresh enough to hand straight back without
# asking the model server again. One probe per this many seconds, no matter
# how many clients ask.
GPU_HEALTH_FRESH = float(os.environ.get("GPU_HEALTH_FRESH", "10"))
_GPU_PROBING = threading.Lock()


def _gpu_probe_now(timeout=8.0):
    """Ask the model server, and remember the answer. Blocks."""
    import httpx
    try:
        r = httpx.get(f"{GPU_SERVER}/api/health", timeout=timeout)
        if r.status_code == 200:
            d = r.json()
            _GPU_LAST.update(at=time.time(), data=d, ok=True)
            return d
    except Exception:
        pass
    _GPU_LAST["ok"] = False
    return None


def _gpu_health(timeout=8.0):
    """What the model server reports, or None when it is not up.

    This must never block. It used to wait up to 8 s for the model server,
    which is fine when that server is idle and wrong when it is working: a
    land-cover or water-change run keeps the GIL busy in long stretches, so
    its /api/health can take seconds. The webapp gives up on a health probe
    after 4 s and then marks the whole stack down for a minute - so running a
    job made the server appear to go offline, which is exactly backwards.

    So the answer is served from the last probe, and a new probe is taken on a
    background thread. A caller never waits on the model server; the worst
    case is an answer a few seconds old. A server that is genuinely down stops
    answering for longer than GPU_HEALTH_GRACE and still reads as offline.
    """
    age = time.time() - _GPU_LAST["at"]
    if _GPU_LAST["data"] is None and _GPU_LAST["at"] == 0.0:
        # Nothing known yet - the very first call has to wait, once.
        return _gpu_probe_now(timeout)

    if age >= GPU_HEALTH_FRESH and not _GPU_PROBING.locked():
        def refresh_bg():
            with _GPU_PROBING:
                _gpu_probe_now(timeout)
        threading.Thread(target=refresh_bg, daemon=True).start()

    if _GPU_LAST["data"] is not None and age < GPU_HEALTH_GRACE:
        if age <= GPU_HEALTH_FRESH:
            return _GPU_LAST["data"]
        # Mark it, so a caller that cares can tell a cached answer from a
        # fresh one rather than being quietly misled.
        return dict(_GPU_LAST["data"], stale=True, stale_for_s=round(age, 1))
    return None


@app.get("/")
@app.get("/health")
@app.get("/api/health")
def health():
    c = refresh()
    g = _gpu_health()
    # The webapp decides what to offer from this list, so it has to describe
    # the pair as the caller sees it: everything reachable through this address.
    caps = ["imagery", "jobs"]
    for cap in (g or {}).get("capabilities", []):
        if cap not in caps:
            caps.append(cap)
    return {
        "status": "ok", "server": "local",
        "device": (g or {}).get("device", "cpu"),
        "data_dir": str(DATA_DIR),
        "imagery": len(c["imagery"]),
        "layers": sum(len(j["layers"]) for j in c["jobs"]),
        "unmapped": c["unmapped"],
        "capabilities": caps,
        "twin": TWIN_OK,
        "gpu": (g or {}).get("gpu"),
        "models": {"url": GPU_SERVER, "online": g is not None,
                   "hisup": (g or {}).get("hisup")},
    }


async def _proxy(request, path, upstream=None):
    """Forward a model request to the GPU server and stream the reply back.

    Streamed rather than buffered in both directions: an upload can be 200 MB
    and a reply can be a large GeoJSON, and holding either whole costs memory
    on a machine that is already running a 1.2 GB model.
    """
    import httpx
    url = f"{upstream or GPU_SERVER}{path}"
    if request.url.query:
        url += f"?{request.url.query}"
    # Host would point at this server, and hop-by-hop headers must not be
    # forwarded; content-length is recomputed by httpx for a streamed body.
    skip = {"host", "content-length", "connection", "keep-alive", "transfer-encoding"}
    headers = {k: v for k, v in request.headers.items() if k.lower() not in skip}
    # The body is passed through still encoded, so the upstream must not be
    # allowed to choose an encoding the caller never asked for: httpx adds its
    # own accept-encoding when the header is absent, and the reply then comes
    # back gzipped to a client that cannot read it.
    headers.setdefault("accept-encoding", "identity")

    # connect=30, not 5: while the model server is inside a multi-scale pass it
    # is doing synchronous CUDA work, and its accept queue can take longer than
    # five seconds to answer. At 5s a poll during a heavy run came back 503
    # "model server is not reachable" when the server was fine and answering in
    # milliseconds either side of it - which reads to the user as a failed job.
    client = httpx.AsyncClient(timeout=httpx.Timeout(GPU_TIMEOUT, connect=30.0))
    try:
        req = client.build_request(request.method, url, headers=headers,
                                   content=request.stream())
        resp = await client.send(req, stream=True)
    except Exception as e:
        await client.aclose()
        # 503, not 502: the webapp treats >=502 as "this server is down for
        # now" and falls back to Hugging Face, which is the right behaviour
        # when only the model half is missing.
        return JSONResponse(
            {"detail": f"The model server is not reachable at {GPU_SERVER}. "
                       f"Start it with start_everything.bat. ({type(e).__name__})"},
            status_code=503)

    async def body():
        try:
            async for chunk in resp.aiter_raw():
                yield chunk
        finally:
            await resp.aclose()
            await client.aclose()

    # aiter_raw yields the body exactly as it arrived, still gzipped if the
    # upstream compressed it - so content-encoding and content-length describe
    # it correctly and must survive. Dropping content-encoding here handed the
    # browser gzip bytes labelled as JSON. Only the hop-by-hop headers go.
    drop = {"transfer-encoding", "connection", "keep-alive"}
    out = {k: v for k, v in resp.headers.items() if k.lower() not in drop}
    return StreamingResponse(body(), status_code=resp.status_code, headers=out,
                             media_type=resp.headers.get("content-type"))


# ── large areas: split across every model server, rejoined ───────
# See split_jobs.py. An area above SPLIT_KM2 is run as pieces and answered
# here as one job; anything smaller goes to the model server untouched.
import split_jobs as _SJ                                     # noqa: E402

# New imagery from the webapp: upload, on the map, registered for the models.
import imagery_upload as _UP                                 # noqa: E402
_UP.setup(DATA_DIR, GPU_SERVER, refresh)
app.include_router(_UP.router)

_SPLIT = {"m": None}


def _splits():
    if _SPLIT["m"] is None:
        _SPLIT["m"] = _SJ.SplitRuns(DATA_DIR, GPU_SERVER)
    return _SPLIT["m"]


async def _proxy_body(request, path, raw):
    """_proxy, for a request whose body has already been read."""
    import httpx
    url = f"{GPU_SERVER}{path}"
    if request.url.query:
        url += f"?{request.url.query}"
    skip = {"host", "content-length", "connection", "keep-alive", "transfer-encoding"}
    headers = {k: v for k, v in request.headers.items() if k.lower() not in skip}
    headers.setdefault("accept-encoding", "identity")
    async with httpx.AsyncClient(timeout=httpx.Timeout(GPU_TIMEOUT, connect=30.0)) as client:
        try:
            resp = await client.request(request.method, url, headers=headers, content=raw)
        except Exception as e:
            return JSONResponse({"detail": f"The model server is not reachable at {GPU_SERVER}. "
                                           f"({type(e).__name__})"}, status_code=503)
    drop = {"transfer-encoding", "connection", "keep-alive", "content-encoding", "content-length"}
    return Response(resp.content, status_code=resp.status_code,
                    headers={k: v for k, v in resp.headers.items() if k.lower() not in drop},
                    media_type=resp.headers.get("content-type"))


@app.api_route("/area", methods=["POST", "OPTIONS"])
async def _area_submit(request: Request):
    if request.method != "POST":
        return await _proxy(request, request.url.path)
    raw = await request.body()
    try:
        payload = json.loads(raw or b"{}")
    except ValueError:
        payload = None
    if isinstance(payload, dict):
        try:
            started = await run_in_threadpool(_splits().maybe_split, payload)
        except ValueError as e:
            raise HTTPException(400, str(e))
        except Exception as e:
            raise HTTPException(502, f"could not start the pieces of that area: {str(e)[:200]}")
        if started:
            return started
    return await _proxy_body(request, request.url.path, raw)


@app.api_route("/area/{rest:path}", methods=["GET", "POST", "DELETE", "OPTIONS"])
async def _area_routes(request: Request, rest: str = ""):
    head = rest.split("/", 1)[0]
    if _SJ.SplitRuns.is_split(head):
        sj = _splits()
        tail = rest[len(head):].strip("/")
        if tail == "" and request.method == "DELETE":
            # Dispatch here is by path, so the method has to be asked for
            # explicitly: without this a DELETE of a split run answered with
            # its status and deleted nothing.
            st = await run_in_threadpool(sj.remove, head)
        elif tail == "":
            st = sj.status(head)
        elif tail == "live":
            st = sj.live(head)
        elif tail == "cancel":
            st = sj.cancel(head)
        elif tail == "resume":
            st = await run_in_threadpool(sj.resume, head)
        elif tail == "result.geojson":
            if not sj.get(head) or sj.get(head)["status"] != "done":
                raise HTTPException(409, "that run is not finished")
            return JSONResponse(await run_in_threadpool(sj.geojson, head))
        else:
            raise HTTPException(404, "not a route of a split run")
        if st is None:
            raise HTTPException(404, "no such job")
        return JSONResponse(st)
    return await _proxy(request, request.url.path)


@app.api_route("/hisup/{rest:path}", methods=["GET", "POST", "OPTIONS"])
@app.api_route("/roadnet/{rest:path}", methods=["GET", "POST", "OPTIONS"])
@app.api_route("/pothole/{rest:path}", methods=["GET", "POST", "OPTIONS"])
@app.api_route("/r2/{rest:path}", methods=["GET", "POST", "OPTIONS"])
# Building heights: the model server forwards these on to the machine holding
# the DSM and DTM. Only this server is reachable from the webapp, so without a
# route here the height calls 404 before they ever leave this process.
@app.api_route("/height/{rest:path}", methods=["GET", "POST", "OPTIONS"])
# Land cover: /landcover/health and /legend feed the map's key, and
# /landcover/predict is the Analysis page. Exactly the /height story repeated -
# the prefix was in GPU_PREFIXES but there was no route here, so every call
# 404'd in this process and the webapp concluded the model did not exist.
@app.api_route("/landcover/{rest:path}", methods=["GET", "POST", "OPTIONS"])
# Water change: /waterchange/legend is the key on both pages and
# /waterchange/predict is the two-upload comparison on the Analysis page. Same
# route needed for the same reason - see the two comments above.
@app.api_route("/waterchange/{rest:path}", methods=["GET", "POST", "OPTIONS"])
# Building and vegetation change. Same story as every prefix above: without a
# route here the call 404s inside this process and never reaches the model
# server, which the webapp reads as "the model does not exist".
@app.api_route("/classchange/{rest:path}", methods=["GET", "POST", "OPTIONS"])
async def _proxy_prefixed(request: Request, rest: str = ""):
    return await _proxy(request, request.url.path)


# Inland water: the whole section - inventory, retrieval, suitability, the
# field form and the floater readings - lives on the model server. Same story
# as every prefix above, and it is the reason the webapp's Inland Water page
# showed "Not Found" for the water-body list: the call 404'd in this process
# and never reached the model server at all.
#
# Its own handler rather than one more decorator on the stack above, so that
# it can aim at IW_SERVER: see the note there on serving it from a spare port
# while the model servers are mid-job.
@app.api_route("/inland-water/{rest:path}", methods=["GET", "POST", "OPTIONS"])
async def _proxy_inland_water(request: Request, rest: str = ""):
    return await _proxy(request, request.url.path, upstream=IW_SERVER)


# A model job's raster outputs. These must be proxied, NOT answered here: the
# /results handlers below serve this server's own GPKG store, keyed by its own
# scanned job ids, so a model-server job id finds nothing and returns 404. That
# is why a land-cover run that produced a perfectly good classes.tif drew
# nothing on the map - the tiles were never reachable from the browser.
#
# Registered before the local /results routes, and narrow on purpose: only the
# paths the model server owns. /results/{jid}/{layer}.geojson and
# /results/{jid}/download stay local.
@app.api_route("/results/{jid}/classes/{z}/{x}/{y}.png", methods=["GET", "OPTIONS"])
@app.api_route("/results/{jid}/classes.tif", methods=["GET", "OPTIONS"])
@app.api_route("/results/{jid}/legend", methods=["GET", "OPTIONS"])
# The department-format exports. Only the model server can build these - they
# are assembled from the job's own result GeoPackage against datamodel.py -
# and they were reachable on it directly while 404ing through this proxy,
# which is the address the webapp actually uses. Every Shapefile and
# GeoPackage download from a model result therefore failed with "not found".
@app.api_route("/results/{jid}/datamodel.gpkg", methods=["GET", "OPTIONS"])
@app.api_route("/results/{jid}/datamodel.zip", methods=["GET", "OPTIONS"])
@app.api_route("/results/{jid}/datamodel/report", methods=["GET", "OPTIONS"])
async def _proxy_results(request: Request, jid: str = "", z: str = "", x: str = "", y: str = ""):
    if _SJ.SplitRuns.is_split(jid):
        sj, path = _splits(), request.url.path
        if path.endswith("/legend"):
            d = await run_in_threadpool(sj.legend, jid)
            return JSONResponse(d) if d is not None else JSONResponse({"detail": "no such job"}, 404)
        if path.endswith(".png"):
            data = await run_in_threadpool(sj.tile, jid, int(z), int(x), int(y))
            return Response(data, media_type="image/png") if data else Response(status_code=204)
        if path.endswith("classes.tif"):
            p = await run_in_threadpool(sj.classes_tif, jid)
            if not p:
                raise HTTPException(404, "this run has no class raster")
            return FileResponse(p, filename=f"{jid}_classes.tif", media_type="image/tiff")
        if path.endswith("datamodel.zip"):
            data = await run_in_threadpool(sj.shapefile_zip, jid)
            if not data:
                raise HTTPException(404, "no results yet")
            return Response(data, media_type="application/zip",
                            headers={"Content-Disposition": f'attachment; filename="{jid}_shapefile.zip"'})
        if path.endswith("datamodel.gpkg"):
            p = sj.gpkg(jid)
            if not p:
                raise HTTPException(404, "no results yet")
            return FileResponse(p, filename=f"{jid}.gpkg")
        raise HTTPException(404, "not available for a split run")
    return await _proxy(request, request.url.path)


# Which commit the MODEL server is running. Proxied rather than answered
# here, because this process and that one are restarted separately and the
# whole point of the route is to say what the thing doing the detecting
# actually loaded. Answering it locally would report this server's code and
# look right while the model server ran something else - the exact
# confusion the route exists to end.
@app.api_route("/api/version", methods=["GET", "OPTIONS"])
@app.api_route("/predict", methods=["POST", "OPTIONS"])
@app.api_route("/predict-url", methods=["POST", "OPTIONS"])
@app.api_route("/predict-fusion", methods=["POST", "OPTIONS"])
@app.api_route("/predict-fusion-url", methods=["POST", "OPTIONS"])
@app.api_route("/change-detection", methods=["POST", "OPTIONS"])
@app.api_route("/change-detection-url", methods=["POST", "OPTIONS"])
async def _proxy_exact(request: Request):
    return await _proxy(request, request.url.path)


@app.get("/catalog")
def catalog():
    """What was found in the folder and how it was mapped — the thing to check first."""
    c = refresh()
    return {
        "data_dir": str(DATA_DIR),
        "imagery": [{
            "id": i["id"], "name": i["name"], "kind": i["kind"], "district": i["district"],
            "captured": i["captured"], "gsd_cm": round(i["gsd_m"] * 100, 1),
            "size": f"{i['width']}x{i['height']}", "bands": i["bands"],
            "gb": round(i["source_bytes"] / 2 ** 30, 2), "overviews": i["overviews"],
            "note": i["error"], "file": Path(i["_path"]).name,
        } for i in c["imagery"]],
        "results": [{
            "job": j["id"], "imagery_id": j["imagery_id"], "task": j["task"],
            "layers": {k: {"features": v, "file": Path(j["_sources"][k]["path"]).name,
                           "src_layer": j["_sources"][k]["layer"]} for k, v in j["layers"].items()},
        } for j in c["jobs"]],
        "unmapped": c["unmapped"],
    }


@app.get("/imagery")
def imagery_list():
    return [_public(i) for i in refresh()["imagery"]]


@app.get("/imagery/{img_id}")
def imagery_get(img_id: str):
    for i in refresh()["imagery"]:
        if i["id"] == img_id:
            return _public(i)
    raise HTTPException(404, "imagery not found")


@app.get("/imagery/{img_id}/tiles/{z}/{x}/{y}.{fmt}")
def imagery_tile(img_id: str, z: int, x: int, y: int, fmt: str, size: int = Query(256)):
    img = next((i for i in refresh()["imagery"] if i["id"] == img_id), None)
    if not img:
        raise HTTPException(404, "imagery not found")
    try:
        data = _cached_tile(img_id, img["_path"], z, x, y, fmt, 512 if size >= 512 else 256)
    except Exception:
        # outside coverage, or a bad read: an empty tile, never a CORS-less 500
        return Response(status_code=204, headers={"Cache-Control": "no-store"})
    if data is None:
        return Response(status_code=204)
    return Response(data, media_type="image/webp" if fmt == "webp" else "image/png",
                    headers={"Cache-Control": "public, max-age=86400"})


@app.get("/jobs")
def jobs_list():
    return [_public(j) for j in refresh()["jobs"]]


@app.get("/jobs/{jid}")
def job_get(jid: str):
    for j in refresh()["jobs"]:
        if j["id"] == jid:
            return _public(j)
    raise HTTPException(404, "job not found")


EMPTY = {"type": "FeatureCollection", "features": []}


def _knows_layer(jid, layer):
    job = next((j for j in refresh()["jobs"] if j["id"] == jid), None)
    return bool(job and layer in job["_sources"])


@app.get("/results/{jid}/{layer}.geojson")
async def result_layer_route(request: Request, jid: str, layer: str,
                             bbox: str = Query(None), limit: int = Query(20000),
                             zoom: float = Query(None), on_road: int = Query(None)):
    """A saved layer from this server's store, or the model server's own.

    The raster half of this was fixed above; the vector half was not, and it
    failed worse, because it returned an EMPTY collection with a 200 instead
    of a 404. A building change run would finish, the legend would proxy
    through and show real areas for every class, and the map would draw
    nothing at all - the polygons existed on the model server, and the only
    route the browser could reach answered "there are none" with a success
    code. Nothing in the UI could tell that apart from a run that genuinely
    found nothing.

    The jobs this server knows are synthesised by scanning GEO_SERVE, so a
    live model job is never among them. When it is not, the answer belongs
    to the model server.

    Async only to be able to await the proxy: the local read is pyogrio and
    blocks, so it goes to the threadpool it would have run in anyway had
    this stayed a sync route.
    """
    if _SJ.SplitRuns.is_split(jid):
        return JSONResponse(await run_in_threadpool(_splits().geojson, jid, layer))
    if not await run_in_threadpool(_knows_layer, jid, layer):
        return await _proxy(request, request.url.path)
    return await run_in_threadpool(_result_layer_local, jid, layer,
                                   bbox, limit, zoom, on_road)


def _result_layer_local(jid: str, layer: str, bbox: str = None, limit: int = 20000,
                        zoom: float = None, on_road: int = None):
    job = next((j for j in refresh()["jobs"] if j["id"] == jid), None)
    if not job or layer not in job["_sources"]:
        return JSONResponse(EMPTY)
    src = job["_sources"][layer]
    bb = tuple(float(v) for v in bbox.split(",")) if bbox else None
    # The map sends WGS84, but pyogrio reads bbox in the LAYER's CRS — and these
    # files are usually UTM. Without this the query silently returns nothing.
    if bb and src["crs"] and "4326" not in src["crs"]:
        try:
            bb = tuple(transform_bounds("EPSG:4326", src["crs"], *bb, densify_pts=21))
        except Exception:
            bb = None
    try:
        where = None
        if on_road is not None and layer == "road_damage" and "on_road" in src["fields"]:
            where = f"on_road = {1 if on_road else 0}"
        df = pyogrio.read_dataframe(src["path"], layer=src["layer"], bbox=bb, where=where,
                                    max_features=max(1, min(limit, 200000)))
    except Exception:
        return JSONResponse(EMPTY)
    if not len(df):
        return JSONResponse(EMPTY)
    if df.crs and df.crs.to_epsg() != 4326:
        df = df.to_crs(4326)
    geoms = df.geometry.values
    if zoom is not None and float(zoom) < 16:
        geoms = shapely.simplify(geoms, 360.0 / (512 * 2 ** float(zoom)) / 2, preserve_topology=False)
    geoms = shapely.transform(geoms, lambda c: np.round(c, 7))
    # Wound as GeoJSON requires - exterior ring counter-clockwise, holes
    # clockwise - before it leaves this process.
    #
    # Mapbox decides what is a hole from the winding, not from ring order, so
    # a polygon stored the other way round is drawn SOLID: a road network
    # loses its city blocks and grows filled wedges across them. The model
    # server already orients on both its write and its serve paths; this
    # endpoint serves saved layers straight out of their GeoPackage and did
    # not, which is why the layer rail still showed the wedges after that fix.
    # It has to be here rather than at write time too, because the files it
    # reads were written by QGIS, by older runs, and by the sync from the
    # other host.
    try:
        geoms = _orient(geoms)
    except Exception as e:                                       # noqa: BLE001
        print("[features] ring orientation skipped: %s" % e, flush=True)
    gj = shapely.to_geojson(geoms)
    if len(df.columns) > 1:
        props = df.drop(columns=df.geometry.name).to_json(orient="records", lines=True).splitlines()
    else:
        props = ["{}"] * len(df)
    feats = ",".join('{"type":"Feature","properties":%s,"geometry":%s}' % (pr, g)
                     for pr, g in zip(props, gj) if g)
    return Response('{"type":"FeatureCollection","features":[' + feats + ']}',
                    media_type="application/json")


def _orient(geoms):
    """Counter-clockwise exteriors, clockwise holes, for an array of geometry.

    shapely 2.1 does this in one vectorised call; on 2.0 there is only the
    per-geometry version in shapely.ops, so both are handled. Non-polygons
    pass through untouched - a centreline has no winding.

    shapely.ops is imported at the top of this module on purpose. Importing
    it here instead makes `shapely` a local name for the whole function, so
    the getattr on the next line raises UnboundLocalError before the import
    is ever reached - and the caller, which treats any failure as "serve it
    unoriented", swallowed that silently.
    """
    fn = getattr(shapely, "orient_polygons", None)
    if fn is not None:
        return fn(geoms)
    return np.array(
        [shapely.ops.orient(g, 1.0)
         if g is not None and g.geom_type in ("Polygon", "MultiPolygon") else g
         for g in geoms], dtype=object)


@app.api_route("/results/{jid}/download", methods=["GET", "OPTIONS"])
async def result_download(request: Request, jid: str):
    """This server's own GeoPackage for a folder layer, or the model's.

    Two different things share this path. A synthetic job - a vector file
    sitting in the data folder - is answered from here. A MODEL job is not
    ours at all: its GeoPackage lives on the model server, and answering 404
    because the id is missing from our catalogue is what made every
    "Download GeoPackage" on a model result fail.

    Ours first, because it costs a dictionary lookup; the proxy only runs
    when the id is not a folder layer.
    """
    if _SJ.SplitRuns.is_split(jid):
        p = _splits().gpkg(jid)
        if not p:
            raise HTTPException(404, "no vector results yet")
        return FileResponse(p, filename=f"{jid}.gpkg")
    job = next((j for j in refresh()["jobs"] if j["id"] == jid), None)
    if job and job.get("_sources"):
        p = next(iter(job["_sources"].values()))["path"]
        return FileResponse(p, filename=Path(p).name)
    return await _proxy(request, request.url.path)


# ── seeding a new serving node ───────────────────────────────────
#
# A new node needs this laptop's weights, elevation rasters and imagery -
# about 58 GB - and there is no ssh to it: it is reached through a Jupyter
# notebook. Pushing was the obvious idea and is the wrong one, because a
# Cloudflare tunnel caps a proxied REQUEST body at 100 MB, so an upload has
# to be hand-chunked. A response has no such cap, so the node PULLS instead
# and `curl -C -` resumes a dropped transfer for free.
#
# Gated by a token because the tunnel URL is public: without it, anyone who
# saw the address could take 46 GB of survey imagery. The token is read from
# the environment and the routes do not exist at all when it is unset, so
# this is off unless somebody deliberately turns it on for a transfer.
RAW_TOKEN = os.environ.get("URBANLY_RAW_TOKEN", "").strip()

# What may be read, by name. A fixed map, not a free path: the node asks for
# "weights/hisup_ongole.pth", never for a path of its own choosing, so there
# is no traversal to get wrong.
RAW_ROOTS = {
    # The COGs are what detection actually opens: every row in the
    # imagery catalogue points at gpu-server/data/cogs, not at the data
    # folder. A node given only GEO_SERVE downloads 46 GB and still
    # cannot run a single job.
    "cogs": Path(__file__).resolve().parent.parent / "gpu-server" / "data" / "cogs",
    "geo": DATA_DIR,
    "weights": Path(__file__).resolve().parent.parent / "gpu-server" / "weights",
    "elevation": Path(os.environ.get("URBANLY_DSM_DIR", r"D:\DSM\elevation")),
}

# Not offered, and why. Mirrors push_linux.py: a file that is wrong to copy
# to one machine is wrong to copy to another.
RAW_SKIP = {
    "geo/ongole_2026_sat.tif": "superseded pre-alignment scene",
    "geo/ongole_2026_sat.tif.aux.xml": "sidecar of the superseded scene",
    "geo/GEO_SERVE/": "stale duplicate of the folder above it",
    "weights/hisup_ongole.prev": "previous checkpoint, kept here as a rollback",
    # 45.9 GB, and the same survey as cogs/img_00a4297fbc.tif, which is
    # the copy every job reads. Sending both is 92 GB and 26 hours on
    # this uplink, to end up holding the scene twice.
    "geo/Ongole_ORI_V3_jpeg92.tif": "superseded by the COG of the same survey",
    "cogs/img_c37ce2892f.tif.superseded": "the pre-alignment 2026 COG",
}


def _raw_skipped(rel):
    return any(rel == k or rel.startswith(k) for k in RAW_SKIP)


def _raw_resolve(rel):
    """Map "root/relative/path" to a real file, or raise.

    Resolved and then checked to be inside its root, so a crafted "..",
    a symlink or an absolute path cannot reach outside the three roots.
    """
    root_name, _, tail = rel.partition("/")
    root = RAW_ROOTS.get(root_name)
    if root is None or not tail:
        raise HTTPException(404, "no such root")
    if _raw_skipped(rel):
        raise HTTPException(404, "not offered: %s" % RAW_SKIP.get(rel, "skipped"))
    base = root.resolve()
    target = (base / tail).resolve()
    if base != target and base not in target.parents:
        raise HTTPException(403, "outside the served root")
    if not target.is_file():
        raise HTTPException(404, "no such file")
    return target


def _raw_auth(request):
    if not RAW_TOKEN:
        raise HTTPException(404, "raw transfer is not enabled on this host")
    got = (request.headers.get("x-urbanly-token")
           or request.query_params.get("token") or "")
    # compare_digest so a wrong token cannot be found a character at a time
    import hmac
    if not hmac.compare_digest(got, RAW_TOKEN):
        raise HTTPException(403, "bad or missing token")


@app.get("/raw/manifest")
def raw_manifest(request: Request):
    """Every file a new node needs, with its size, so the node can resume."""
    _raw_auth(request)
    out, missing = [], []
    for name, root in RAW_ROOTS.items():
        if not root.is_dir():
            missing.append("%s (%s)" % (name, root))
            continue
        for f in sorted(root.rglob("*")):
            if not f.is_file():
                continue
            rel = name + "/" + f.relative_to(root).as_posix()
            if _raw_skipped(rel):
                continue
            try:
                out.append({"path": rel, "bytes": f.stat().st_size})
            except OSError:
                pass
    return {"files": out, "count": len(out),
            "total_bytes": sum(f["bytes"] for f in out),
            "roots_missing": missing}


@app.get("/raw/file/{rel:path}")
def raw_file(rel: str, request: Request):
    """One file. FileResponse answers Range, which is what makes -C - work."""
    _raw_auth(request)
    p = _raw_resolve(rel)
    return FileResponse(p, filename=p.name, media_type="application/octet-stream")


# ── recent runs, shared; and publishing a run under its image ────
#
# See run_publish.py. The list is one document in R2 (or a file here when R2
# is not configured), so every browser and every serving host shows the same
# runs. Publishing copies a finished run's GeoPackage into the data folder
# under the name of the image it was run on, so it is listed under that image
# and no other. Nothing here runs a model or changes a result.
import run_publish as _RP                                     # noqa: E402

_RUNS = {"store": None}
_JID = re.compile(r"[A-Za-z0-9_\-]{4,40}")


def _runs_store():
    if _RUNS["store"] is None:
        _RUNS["store"] = _RP.Store(DATA_DIR)
    return _RUNS["store"]


def _model_json(path):
    import urllib.request
    with urllib.request.urlopen(f"{GPU_SERVER}{path}", timeout=60) as r:
        return json.load(r)


@app.get("/runs")
def runs_list():
    st = _runs_store()
    return {"runs": st.list(), "store": st.where, "max": _RP.RUNS_MAX}


@app.post("/runs")
async def runs_add(request: Request):
    try:
        body = await request.json()
        rows = await run_in_threadpool(_runs_store().add, body)
    except ValueError:
        raise HTTPException(400, "that is not a run")
    return {"runs": rows}


@app.delete("/runs/{jid}")
def runs_remove(jid: str):
    if not _JID.fullmatch(jid):
        raise HTTPException(400, "bad job id")
    return {"runs": _runs_store().remove(jid)}


@app.post("/runs/{jid}/publish")
def runs_publish(jid: str):
    """List a finished run under the image it was run on."""
    if not _JID.fullmatch(jid):
        raise HTTPException(400, "bad job id")
    split = _SJ.SplitRuns.is_split(jid)
    try:
        job = _splits().job_row(jid) if split else _model_json(f"/jobs/{jid}")
        if job is None:
            raise KeyError(jid)
    except Exception:
        raise HTTPException(404, "the model server does not have that run")
    if job.get("status") != "done":
        raise HTTPException(409, f"that run is {job.get('status')}, not done")
    params = job.get("params") or {}
    if isinstance(params, str):
        try:
            params = json.loads(params)
        except ValueError:
            params = {}
    # A two-date run belongs to the LATER image: a 2017 -> 2026 change is a
    # finding about 2026, and is listed there and nowhere else.
    img_id = params.get("imagery_id_b") or job.get("imagery_id")
    try:
        img = _model_json(f"/imagery/{img_id}")
    except Exception:
        raise HTTPException(404, "the image that run used is not on the model server")
    host = _RP.host_image(img, refresh()["imagery"])
    if not host:
        raise HTTPException(404, "no image in the data folder matches the one that run used")
    tmp = None
    try:
        if split:
            import shutil as _sh
            src = _splits().gpkg(jid)
            if not src:
                raise RuntimeError("the joined result is not written yet")
            fd, tmp = __import__("tempfile").mkstemp(suffix=".gpkg")
            os.close(fd)
            _sh.copyfile(src, tmp)
        else:
            tmp = _RP.fetch_to_temp(f"{GPU_SERVER}/results/{jid}/download")
        files = _RP.publish(tmp, job.get("task"), jid, host["name"], DATA_DIR,
                            date=params.get("date"))
    except Exception as e:
        raise HTTPException(502, f"could not copy that run's result: {str(e)[:200]}")
    finally:
        if tmp:
            try:
                os.remove(tmp)
            except OSError:
                pass
    if not files:
        raise HTTPException(404, "that run produced no features to list")
    refresh(force=True)
    try:
        _runs_store().update(jid, publishedAs=host["name"])
    except Exception:                                         # noqa: BLE001
        pass
    return {"host": host["id"], "host_name": host["name"], "files": files}


@app.delete("/runs/{jid}/publish")
def runs_unpublish(jid: str):
    if not _JID.fullmatch(jid):
        raise HTTPException(400, "bad job id")
    gone = _RP.unpublish(jid, DATA_DIR)
    refresh(force=True)
    try:
        _runs_store().update(jid, publishedAs="")
    except Exception:                                         # noqa: BLE001
        pass
    return {"removed": gone}


# ── ask ──────────────────────────────────────────────────────────
def _run_features(run):
    """A run's features as GeoJSON: a split run from this server, a single job from the model server."""
    jid = run["jobId"]
    if _SJ.SplitRuns.is_split(jid):
        return _splits().geojson(jid)
    return _model_json(f"/area/{jid}/result.geojson")


def _run_legend(run):
    jid = run["jobId"]
    if _SJ.SplitRuns.is_split(jid):
        return _splits().legend(jid)
    return _model_json(f"/results/{jid}/legend")


def _ask_area_warm():
    """Load the area's big runs once at start, so the first question is not a 30 s wait."""
    import ask_area as _AA
    time.sleep(20)
    try:
        runs = _runs_store().list()
        for task in ("hisup", "buildingchange", "floorchange", "roadchange", "vegchange", "roadnet", "openplot"):
            r = _AA.pick_run(runs, task)
            if r:
                _AA._dataset(r, _run_features, _run_legend)
        print("[ask] area runs loaded", flush=True)
    except Exception as e:                                    # noqa: BLE001
        print("[ask] warm-up skipped:", repr(e)[:160], flush=True)


threading.Thread(target=_ask_area_warm, daemon=True, name="ask-area-warm").start()


@app.get("/ask/suggestions")
def ask_suggestions():
    import ask_area as _AA
    return {"suggestions": _AA.SUGGESTIONS, "scope": _AA.SCOPE}


@app.get("/ask")
def ask_get(q: str = Query(..., min_length=2, max_length=400)):
    """Plain-English question -> answer computed from the model runs over the area,
    or, for road condition, from the road knowledge base."""
    import ask as _ask
    import ask_area as _AA
    try:
        r = _AA.answer(q, _runs_store().list(), _run_features, _run_legend)
        if r is not None:
            return r
    except Exception as e:
        print("[ask/area]", repr(e)[:200], flush=True)
        return JSONResponse({"ok": False, "answer": "That question could not be answered from the runs just now.",
                             "error": str(e)[:200]}, status_code=200)
    try:
        return _ask.run(q, str(DATA_DIR))
    except Exception as e:
        print("[ask]", repr(e)[:160], flush=True)
        return JSONResponse({"ok": False, "answer": "The question could not be answered.",
                             "error": str(e)[:200], "roads": []}, status_code=200)


@app.post("/ask/filter")
def ask_filter(body: dict = Body(...)):
    """A question about a run's attributes -> a filter plan the webapp applies."""
    import ask_filter as _af
    q = str(body.get("q") or "").strip()[:400]
    if len(q) < 2:
        raise HTTPException(400, "ask a question")
    try:
        return _af.run(q, body.get("fields") or [])
    except Exception as e:                                       # noqa: BLE001
        print("[ask/filter]", repr(e)[:160], flush=True)
        return JSONResponse({"conditions": [], "match": "all", "sort": {"field": "", "order": "desc"},
                             "limit": 0, "source": "error", "explain": "", "error": str(e)[:200]})


@app.get("/ask/health")
def ask_health():
    import ask as _ask
    data = _ask.kb(str(DATA_DIR))
    return {"ok": bool(data), "model": _ask.MODEL, "ollama": _ask.ollama_up(),
            "roads": (data or {}).get("totals", {})}


@app.on_event("startup")
def _startup():
    print(f"[local-server] data folder: {DATA_DIR}", flush=True)
    refresh(force=True)
    for u in _cat["unmapped"]:
        print("  ! " + u, flush=True)
    threading.Thread(target=_watcher, daemon=True).start()
