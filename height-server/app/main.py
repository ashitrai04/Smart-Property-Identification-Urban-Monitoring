"""Building Height Server - an independent elevation service on the DSM machine.

It owns the DSM and DTM folders and nothing else. The HiSup machine detects
footprints from imagery and asks this server how tall each one is; neither
machine needs the other's data, and either can be restarted without the other
noticing beyond a failed request.

    POST /height     footprints in  ->  height, floors, ground elevation out
    POST /extract    no footprints to hand: find them in the DSM instead
    GET  /health     is it up, and what does it have
    GET  /epochs     which surveys it can measure against
    GET  /tiles      every indexed clip, with bounds and resolution
    POST /reindex    pick up files added to the folders since startup

Ongole has three elevation epochs - the 2022 drone DSM/DTM pair and the 2017
and 2026 satellite nDSMs - and they are not interchangeable. Every endpoint
that reads elevation takes `?epoch=`, and an unrecognised key is refused
rather than defaulted, because a 2022 height returned under a 2026 label is
worse than no height at all.
"""
import logging
import socket
import time

import shapely
from fastapi import Body, Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from shapely.geometry import box, shape

from . import config, heights
from .tiles import INDEX, INDEXES, build_all, close_all_epochs, index_for

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("height")

app = FastAPI(title="Building Height Server", version="1.0")
app.add_middleware(
    CORSMiddleware, allow_origins=config.CORS_ORIGINS or ["*"],
    allow_credentials=True, allow_methods=["*"], allow_headers=["*"],
)


def require_key(x_api_key: str = Header(default="")):
    """No-op when HS_API_KEY is unset, which is the normal case on a LAN."""
    if config.API_KEY and x_api_key != config.API_KEY:
        raise HTTPException(401, "bad or missing X-API-Key")
    return True


def trusted(x_api_key: str = Header(default="")):
    """Whether to answer in full, for endpoints that stay open either way.

    /health has to work without a key so anything can check liveness. But it
    reports local folder paths and the bounds of the survey, and once this is
    behind a public tunnel there is no reason to hand that to whoever finds
    the hostname. With no key configured - a LAN run - everything is trusted
    and nothing changes.
    """
    return (not config.API_KEY) or x_api_key == config.API_KEY


def lan_ip():
    """The address the other laptop should be pointed at."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))     # no packet is sent; this just picks a route
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def _epoch_or_400(epoch):
    """Resolve an epoch key, or 400 naming the ones that exist.

    Not a fallback to the default: see the module docstring. The error lists
    the valid keys so the caller can fix the request without reading /epochs.
    """
    try:
        return index_for(epoch)
    except KeyError:
        raise HTTPException(
            400, "unknown epoch %r. This server holds: %s"
                 % (epoch, ", ".join(sorted(INDEXES))))


@app.on_event("startup")
def startup():
    t0 = time.time()
    all_s = build_all()
    s = all_s[INDEX.key]
    ip = lan_ip()
    for e in config.EPOCH_PROBLEMS:
        log.error("EPOCHS: %s", e)
    for key, st in all_s.items():
        log.info("epoch %-10s %-9s %4s rasters, %4s DTM   %s",
                 key, st.get("kind"), st["dsm"].get("count", 0),
                 st["dtm"].get("count", 0),
                 "(default)" if key == INDEX.key else "")
        for e in st["errors"]:
            log.error("  [%s] %s", key, e)
    log.info("indexed %d epoch(s) in %.1fs", len(all_s), time.time() - t0)
    log.info("=" * 62)
    log.info("  Point the HiSup machine at:  http://%s:%d", ip, config.PORT)
    log.info("  On that machine:   set HEIGHT_SERVER=http://%s:%d", ip, config.PORT)
    log.info("=" * 62)


@app.on_event("shutdown")
def shutdown():
    close_all_epochs()


@app.get("/", response_class=HTMLResponse)
def home(full: bool = Depends(trusted)):
    if not full:
        return ("<!doctype html><meta charset=utf-8>"
                "<title>Building Height Server</title>"
                "<style>body{font:15px system-ui;margin:3rem auto;max-width:34rem;"
                "color:#0f172a}</style><h1>Building Height Server</h1>"
                "<p>Running. This endpoint needs an API key.</p>")
    s = INDEX.summary()
    rows = "".join(
        "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>".format(
            k + (" (default)" if k == INDEX.key else ""),
            ix.epoch.get("label") or "",
            ix.kind,
            ix.summary()["dsm"].get("count", 0),
            (ix.summary()["dsm"].get("gsd_m") or {}).get("median", "-"))
        for k, ix in sorted(INDEXES.items()))
    rows = ("<tr><th>epoch</th><th>survey</th><th>kind</th>"
            "<th>rasters</th><th>GSD m</th></tr>" + rows)
    err = "".join(f"<li>{e}</li>" for e in
                  (list(config.EPOCH_PROBLEMS)
                   + [f"[{k}] {e}" for k, ix in INDEXES.items()
                      for e in ix.summary()["errors"]]))
    return (
        "<!doctype html><meta charset=utf-8>"
        "<title>Building Height Server</title>"
        "<style>body{font:15px system-ui;margin:3rem auto;max-width:44rem;"
        "color:#0f172a}td{padding:.3rem .8rem .3rem 0}code{background:#eef2ff;"
        "padding:.1rem .3rem;border-radius:3px}</style>"
        "<h1>Building Height Server</h1><p>Running. It serves height and storey "
        "counts for footprints posted to <code>/height</code>. Add "
        "<code>?epoch=</code> to choose which survey they are measured "
        "against.</p>"
        f"<table>{rows}</table>"
        + (f"<h3>Problems</h3><ul>{err}</ul>" if err else "")
        + "<p><a href='/health'>/health</a> &middot; "
          "<a href='/epochs'>/epochs</a> &middot; <a href='/tiles'>/tiles</a> "
          "&middot; <a href='/docs'>/docs</a></p>"
    )


@app.get("/health")
def health(full: bool = Depends(trusted)):
    s = INDEX.summary()
    any_data = any(ix.summary()["dsm"].get("count") for ix in INDEXES.values())
    out = {"status": "ok" if any_data else "no_dsm_data",
           "service": "building-height"}
    if not full:
        # Enough to see it is alive and has data, with no paths and no bounds.
        # The epoch KEYS are listed even unauthenticated: a caller cannot form
        # a valid request without them, and they name a year, not a folder.
        out["authenticated"] = False
        out["has_dsm"] = any_data
        out["epochs"] = sorted(INDEXES)
        out["default_epoch"] = INDEX.key
        return out
    out.update({
        "lan_url": f"http://{lan_ip()}:{config.PORT}",
        "index": s,
        "default_epoch": INDEX.key,
        "epochs": {k: ix.summary() for k, ix in INDEXES.items()},
        "epoch_problems": config.EPOCH_PROBLEMS,
        "thresholds": {
            "floor_height_m": config.FLOOR_HEIGHT,
            "min_height_m": config.MIN_HEIGHT,
            "edge_buffer_m": config.EDGE_BUFFER_M,
            "rough_m": config.ROUGH_M,
            "ring_m": [config.RING_INNER_M, config.RING_OUTER_M],
        },
    })
    return out


@app.get("/epochs")
def epochs(full: bool = Depends(trusted)):
    """Which surveys this server can measure against, and what each one is.

    The webapp and the HiSup machine both pick an epoch from this rather than
    from a list written down somewhere, so adding a fourth survey to
    epochs.json needs no change on either of them.
    """
    out = []
    for key, ix in INDEXES.items():
        st = ix.summary()
        row = {
            "key": key,
            "label": ix.epoch.get("label"),
            "year": ix.epoch.get("year"),
            "platform": ix.epoch.get("platform"),
            "kind": ix.kind,
            "note": ix.epoch.get("note"),
            "quantised_step_m": ix.epoch.get("quantised_step_m"),
            "report_as": ix.epoch.get("report_as"),
            "rasters": st["dsm"].get("count", 0),
            "gsd_m": st["dsm"].get("gsd_m", {}).get("median"),
            "has_dtm": bool(st["dtm"].get("count")),
            "ground": st["ground"],
            "default": key == INDEX.key,
            "ready": bool(st["dsm"].get("count")),
        }
        if full:
            row["bounds_wgs84"] = st["bounds_wgs84"]
            row["errors"] = st["errors"]
        out.append(row)
    out.sort(key=lambda r: (r["year"] or 0, r["key"]))
    return {"default": INDEX.key, "epochs": out}


@app.get("/tiles", dependencies=[Depends(require_key)])
def tiles(epoch: str = Query(None, description="which survey; default from "
                                               "epochs.json")):
    ix = _epoch_or_400(epoch)
    keep = ("name", "kind", "crs", "bounds_wgs84", "res", "width", "height", "dtype")
    return {
        "epoch": ix.key,
        "dsm": [{k: t[k] for k in keep if k in t} for t in ix.dsm],
        "dtm": [{k: t[k] for k in keep if k in t} for t in ix.dtm],
    }


@app.post("/reindex")
def reindex(epoch: str = Query(None, description="one epoch, or all of them"),
            _=Depends(require_key)):
    if epoch:
        ix = _epoch_or_400(epoch)
        ix.close_all()
        return ix.build(force=True)
    close_all_epochs()
    return build_all(force=True)


@app.post("/height")
def height(
    payload: dict = Body(..., description="GeoJSON FeatureCollection, Feature, "
                                         "geometry, or {'geometries': [...]}"),
    epoch: str = Query(None, description="which elevation survey to measure "
                                         "against; see /epochs. Omitted means "
                                         "the default epoch, not 'any'."),
    edge_buffer_m: float = Query(None, description="shrink before sampling; "
                                                   "default from HS_EDGE_BUFFER_M"),
    ring: bool = Query(True, description="also estimate ground outside the "
                                         "footprint, as fallback and cross-check. "
                                         "Ignored on an nDSM epoch, which has no "
                                         "ground to estimate."),
    _=Depends(require_key),
):
    """Attach height, storeys and ground elevation to footprints.

    Input geometry is EPSG:4326, which is what HiSup emits. The response keeps
    the input order and echoes the original properties, so the caller can merge
    by index without carrying an id scheme across machines.
    """
    ix = _epoch_or_400(epoch)
    feats = _features(payload)
    if not feats:
        raise HTTPException(400, "no usable geometry in the request")
    if len(feats) > 20000:
        raise HTTPException(413, f"{len(feats)} features in one request; send "
                                 "batches of about 2000")

    geoms, props = [], []
    for f in feats:
        geoms.append(f[0])
        props.append(f[1])

    t0 = time.time()
    rows = heights.measure_many(geoms, edge_buffer=edge_buffer_m,
                                want_ring=ring, epoch=ix.key)
    dt = time.time() - t0

    out = []
    for g, p, r in zip(geoms, props, rows):
        merged = dict(p)
        merged.update(r)
        out.append({"type": "Feature", "geometry": shapely.geometry.mapping(g),
                    "properties": merged})
    return {
        "type": "FeatureCollection",
        "features": out,
        "epoch": ix.key,
        "epoch_label": ix.epoch.get("label"),
        "epoch_year": ix.epoch.get("year"),
        "summary": heights.summarise(rows),
        "seconds": round(dt, 2),
        "rate_per_s": round(len(rows) / dt, 1) if dt > 0 else None,
    }


@app.post("/extract")
def extract(
    bounds: list = Body(..., embed=True,
                        description="[west, south, east, north] in EPSG:4326"),
    workers: int = Query(4),
    epoch: str = Query(None, description="which survey to find buildings in"),
    _=Depends(require_key),
):
    """Find buildings in the DSM itself, for ground with no imagery detection.

    This is the original suite's method - nDSM threshold plus roughness filter.
    It is the weaker of the two paths and exists for coverage, not accuracy:
    prefer posting HiSup footprints to /height.
    """
    from .extract import extract_bbox
    ix = _epoch_or_400(epoch)
    if ix.key != INDEX.key:
        # extract.py reads the module-level INDEX directly - the nDSM
        # threshold and watershed were written against one survey. Refused
        # rather than silently run on the default epoch.
        raise HTTPException(
            501, "/extract runs only on the default epoch (%s). Post footprints "
                 "to /height?epoch=%s instead." % (INDEX.key, ix.key))
    if len(bounds) != 4:
        raise HTTPException(400, "bounds must be [west, south, east, north]")
    g = box(*bounds)
    if not INDEX.covering(g, "DSM"):
        raise HTTPException(404, "no DSM clip covers that area")
    t0 = time.time()
    fc = extract_bbox(g, workers=workers)
    fc["seconds"] = round(time.time() - t0, 2)
    return fc


def _features(payload):
    """Accept any of the shapes a caller might reasonably send."""
    if not isinstance(payload, dict):
        return []
    raw = []
    t = payload.get("type")
    if t == "FeatureCollection":
        raw = payload.get("features") or []
    elif t == "Feature":
        raw = [payload]
    elif t in ("Polygon", "MultiPolygon"):
        raw = [{"type": "Feature", "geometry": payload, "properties": {}}]
    elif "geometries" in payload:
        raw = [{"type": "Feature", "geometry": g, "properties": {}}
               for g in payload["geometries"]]
    elif "features" in payload:
        raw = payload["features"] or []

    out = []
    for f in raw:
        geom = f.get("geometry") if isinstance(f, dict) else None
        if not geom:
            continue
        try:
            g = shape(geom)
        except Exception:
            continue
        if g.is_empty:
            continue
        if not g.is_valid:
            g = g.buffer(0)
        if g.is_empty:
            continue
        out.append((g, f.get("properties") or {}))
    return out
