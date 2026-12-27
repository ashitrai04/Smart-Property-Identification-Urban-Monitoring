"""
Smart Property — GPU inference & imagery server.

Drop-in for the Hugging Face SegFormer Space (same endpoints, same responses), so
the webapp can use this box first and fall back to Hugging Face when it is down:

  GET  /api/health                    status, GPU, models, capabilities
  POST /predict                       SegFormer-B5 segmentation           (form: file)
  POST /predict-fusion                SegFormer + SAM building instances  (form: file)
  POST /change-detection              two-date change                     (form: past, present, mode)
  GET  /r2/presign  · POST /predict-url · /predict-fusion-url · /change-detection-url · /r2/delete
  GET  /pothole/health · POST /pothole/detect      YOLO road damage      (form: file, mode, conf)
  GET  /landcover/health · /landcover/legend · POST /landcover/predict
                                       DINOv3 + UPerNet, 9-class land cover  (form: file, gsd)
  GET  /inland-water/reliability · /inland-water/inventory/{district} · POST /inland-water/observe
                                       inland-water productivity & quality from Sentinel-2 (no GPU)

Server-only (heavy imagery pipeline):
  GET  /imagery                        catalog (drone / satellite COGs)
  POST /imagery/ingest                 compress a file under data/raw into a COG       [API key]
  GET  /imagery/{id}/tiles/{z}/{x}/{y}.webp   map tiles
  POST /jobs                           run segment | fusion | pothole | refine over a whole image [API key]
  GET  /jobs · /jobs/{id} · POST /jobs/{id}/cancel                                     [cancel: API key]
  GET  /results/{job}/{layer}.geojson?bbox=w,s,e,n     result vectors (bbox-filtered)
  GET  /results/{job}/classes/{z}/{x}/{y}.png          result class map tiles
  GET  /results/{job}/download                         the job's GeoPackage
"""
import os

# A server started from a Jupyter kernel inherits that kernel's
# MPLBACKEND=module://matplotlib_inline.backend_inline. That backend only
# resolves inside IPython, so anything that imports matplotlib dies at import
# with "Key backend: ... is not a valid value for backend" - and the one task
# that imports matplotlib is building change, which therefore failed
# instantly, before reading a single window, on the node that was started
# from a notebook. matplotlib.use("Agg") does not save it: the import itself
# is what raises. Nothing here draws to a screen, so clear the inherited
# value before matplotlib can be imported anywhere.
_mpl = os.environ.get("MPLBACKEND", "")
if not _mpl or _mpl.startswith("module://"):
    os.environ["MPLBACKEND"] = "Agg"

# Which card to run on, decided BEFORE the model modules are imported.
#
# They each read SEG_DEVICE exactly once, at import, and fall back to a bare
# "cuda" - which is always cuda:0. This box has two A100s shared with other
# users, so cuda:0 is frequently the fuller of the two, and the server was
# queueing onto it regardless of what the other card was doing.
#
# It has to happen here rather than beside the other imports: by the time
# `import inference` has run, the value has already been read and pinning it
# afterwards changes nothing.
import gpu as _gpu                                     # noqa: E402
_gpu.autoselect()

import sys
import uuid

sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import shapely
from fastapi import Body, Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response

import config
import db
import gpu
import imagery
import inference as seg
import jobs
import perf

WEIGHTS = os.environ.get("WEIGHTS_PATH", str(config.WEIGHTS / "best_model.pth"))
os.environ.setdefault("POTHOLE_WEIGHTS", str(config.WEIGHTS / "final_best.pt"))

import pothole  # noqa: E402  (reads POTHOLE_WEIGHTS at import)
import buildings  # noqa: E402  (HiSup delineation; loads weights lazily)
import roadnet  # noqa: E402  (DINOv3 road extraction; loads weights lazily)
import landcover  # noqa: E402  (DINOv3 + UPerNet 9-class land cover; loads weights lazily)
import buildings_dino  # noqa: E402  (supplies land cover's building class; loads lazily)
import waterchange  # noqa: E402  (two-epoch water change; reuses the land-cover model)
import height  # noqa: E402  (thin client for the DSM laptop; no local data)

pothole._lock = gpu.GPU_LOCK      # one GPU queue for every model
buildings._lock = gpu.GPU_LOCK
roadnet._lock = gpu.GPU_LOCK
landcover._lock = gpu.GPU_LOCK
buildings_dino._lock = gpu.GPU_LOCK


def _road_mask_for_pothole(rgb):
    import roads
    return roads.seg_road_mask(rgb, None, MODEL_(), seg, target_gsd=0.12)


pothole.ROAD_MASK_FN = _road_mask_for_pothole

app = FastAPI(title="Smart Property — GPU server", version="2.0.0")
app.add_middleware(GZipMiddleware, minimum_size=1024)
app.add_middleware(
    CORSMiddleware, allow_origins=config.CORS_ORIGINS, allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=False, allow_methods=["*"], allow_headers=["*"],
)
app.include_router(pothole.router)
app.include_router(buildings.router)
app.include_router(buildings.area_router)
app.include_router(roadnet.router)
app.include_router(landcover.router)
app.include_router(buildings_dino.router)
app.include_router(waterchange.router)
# Building and vegetation change, differenced from the same land-cover
# classes. Imported here rather than at the top so a failure in it cannot
# stop the rest of the server coming up.
try:
    import classchange
    app.include_router(classchange.router)
except Exception as _e:                                  # pragma: no cover
    print("[startup] classchange unavailable:", _e, flush=True)
app.include_router(height.router)
# Inland-water productivity and water quality. Same guard as classchange: it
# reaches Overpass and Copernicus and keeps its own SQLite store, none of
# which should be able to stop the inference endpoints coming up.
IW_READY = False
try:
    import inlandwater
    app.include_router(inlandwater.router)
    IW_READY = True
except Exception as _e:                                  # pragma: no cover
    print("[startup] inland-water unavailable:", _e, flush=True)

print(f"[startup] device={seg.DEVICE} batch={seg.SEG_BATCH} fp16={seg.SEG_FP16} max_dim={seg.MAX_DIM} "
      f"gpu={gpu.device_info()}", flush=True)

_MODEL = None


def MODEL_():
    global _MODEL
    if _MODEL is None:
        print("[model] loading SegFormer-B5…", flush=True)
        _MODEL = seg.load_model(WEIGHTS)
        print("[model] ready", seg.LOAD_INFO, flush=True)
    if not seg.LOAD_INFO.get("loaded"):
        # A newer transformers renames SegFormer parameters, the weights silently
        # don't load and every pixel comes out as one class. Refuse rather than
        # return wrong maps; the 500 makes the webapp fall back to Hugging Face.
        raise HTTPException(500, f"SegFormer weights did not load ({seg.LOAD_INFO.get('missing')} tensors missing) — "
                                 "install the pinned transformers==4.44.2 (bash setup.sh)")
    return _MODEL


def require_key(x_api_key: str = Header(default="")):
    if not config.API_KEY:
        raise HTTPException(503, "SP_API_KEY is not set on the server — write endpoints are disabled")
    if x_api_key != config.API_KEY:
        raise HTTPException(401, "Missing or wrong X-API-Key")


def _gpu_call(fn, *a, **k):
    """Run a model call on the shared GPU. If the box is out of GPU memory even after
    the automatic batch back-off, answer 503 so the webapp falls back to Hugging Face."""
    with gpu.GPU_LOCK:
        try:
            return fn(*a, **k)
        except Exception as e:
            if gpu.is_oom(e):
                gpu.release()
                raise HTTPException(503, "GPU is out of memory right now (shared server) — try the fallback")
            raise


# ── R2 (same bucket and key scheme as the HF Space, so either backend can read an upload) ──
def _load_r2_file():
    """Fill in missing R2_* settings from a private keys file, so a server has
    them however it was started. On a shared machine the servers are restarted
    by more than one launcher (a notebook supervisor, the per-card fan-out that
    copies a running server's environment), and one started without the keys
    passed every later one the same gap: exports silently stayed off R2.
    Looked for at $R2_ENV_FILE, then r2.env beside the repo, then in gpu-server/.
    Never part of the repo."""
    from pathlib import Path
    here = Path(__file__).resolve()
    for f in (os.environ.get("R2_ENV_FILE"), here.parents[3] / "r2.env", here.parents[1] / "r2.env"):
        try:
            if not f or not Path(f).is_file():
                continue
            for line in Path(f).read_text().splitlines():
                line = line.strip()
                if "=" in line and not line.startswith("#"):
                    k, v = line.split("=", 1)
                    k = k.replace("export ", "").strip()
                    if k.startswith("R2_") and not os.environ.get(k):
                        os.environ[k] = v.strip().strip('"').strip("'")
            return
        except (OSError, IndexError):
            continue


_load_r2_file()
R2_ACCOUNT = os.environ.get("R2_ACCOUNT_ID", "").replace("https://", "").replace(".r2.cloudflarestorage.com", "").replace("/", "").strip()
R2_KEY = os.environ.get("R2_ACCESS_KEY_ID")
R2_SECRET = os.environ.get("R2_SECRET_ACCESS_KEY")
R2_BUCKET = os.environ.get("R2_BUCKET_NAME")
_r2 = None


def r2():
    global _r2
    if _r2 is None:
        if not (R2_ACCOUNT and R2_KEY and R2_SECRET and R2_BUCKET):
            raise HTTPException(500, "R2 storage is not configured on the server")
        import boto3
        _r2 = boto3.client("s3", endpoint_url=f"https://{R2_ACCOUNT}.r2.cloudflarestorage.com",
                           aws_access_key_id=R2_KEY, aws_secret_access_key=R2_SECRET, region_name="auto")
    return _r2


# ── lifecycle ────────────────────────────────────────────────────
@app.on_event("startup")
def _startup():
    # Before the worker, so the first job of the process already has the
    # cuDNN autotuner and the TF32 matmul path switched on rather than
    # picking them up on whatever job happens to run second.
    perf.tune()
    db.init()
    jobs.start_worker()


# ── health ───────────────────────────────────────────────────────
_STARTED = __import__("time").time()


def _code_version():
    """The commit this PROCESS is running, resolved once at import.

    Resolved at import and not per request, deliberately: that is what makes
    it answer the only question worth asking, which is not "what is in the
    checkout" but "what did the server actually load". A pulled checkout
    whose server has not been restarted still serves the old code and looks
    identical from outside - twice in one afternoon that turned a measured
    result into a measurement of nothing.
    """
    import subprocess
    from pathlib import Path
    repo = Path(__file__).resolve().parents[2]
    try:
        r = subprocess.run(["git", "log", "--oneline", "-1"], cwd=str(repo),
                           capture_output=True, text=True, timeout=15)
        return (r.stdout or "").strip() or "unknown"
    except Exception:
        return "unknown"


_VERSION = _code_version()


@app.get("/api/version")
def version():
    """What this running server is: its commit, and how long it has been up.

    Open, because it is read-only and reveals nothing the public repository
    does not already say.
    """
    import time as _t
    return {"commit": _VERSION, "started": _STARTED,
            "uptime_s": round(_t.time() - _STARTED, 1)}


@app.get("/")
@app.get("/api/health")
def health():
    return {
        "status": "ok", "server": "gpu", "device": seg.DEVICE, "gpu": gpu.device_info(),
        # Every card, not only the one in use. On a shared box the question
        # "why is this slow" is usually answered by what is on the OTHER card,
        # and that was invisible from here.
        "gpus": gpu.all_devices(),
        "perf": perf.describe(),
        "classes": seg.CLASS_NAMES, "weights": seg.LOAD_INFO, "r2": bool(R2_ACCOUNT and R2_KEY),
        "max_dim": seg.MAX_DIM,
        "capabilities": (["predict", "predict-fusion", "change-detection", "pothole",
                          "hisup", "roadnet", "landcover", "waterchange", "imagery", "jobs"]
                         + (["inland-water"] if IW_READY else [])),
        "landcover": {"present": os.path.exists(landcover.WEIGHTS),
                      "weights": os.path.basename(landcover.WEIGHTS),
                      "loaded": landcover.LOAD_INFO.get("loaded", False),
                      "classes": landcover.CLASSES,
                      # Two of the nine classes come from their own models.
                      # Reported here so an operator can see at a glance
                      # whether this host is running the full composition or
                      # has fallen back to the base model for one of them.
                      "specialists": landcover.specialist_status()},
        "buildings_dino": {"present": buildings_dino.available(),
                           "weights": os.path.basename(buildings_dino.WEIGHTS),
                           "loaded": buildings_dino.LOAD_INFO.get("loaded", False),
                           "classes": buildings_dino.CLASSES},
        "hisup": {"present": os.path.exists(buildings.WEIGHTS),
                  "weights": os.path.basename(buildings.WEIGHTS),
                  "loaded": buildings.LOAD_INFO.get("loaded", False)},
        "roadnet": {"present": os.path.exists(roadnet.WEIGHTS),
                    "weights": os.path.basename(roadnet.WEIGHTS),
                    "loaded": roadnet.LOAD_INFO.get("loaded", False),
                    # Every registered checkpoint, so a missing file shows up
                    # here rather than as a 503 the first time roads are picked.
                    "versions": {v: {"present": os.path.exists(p),
                                     "loaded": roadnet.LOADS.get(v, {}).get("loaded", False)}
                                 for v, p in sorted(roadnet.MODELS.items())}},
    }


DEMO_DIR = os.path.join(os.path.dirname(__file__), "demo")


@app.get("/demo/{name}")
def demo_asset(name: str):
    p = os.path.join(DEMO_DIR, os.path.basename(name))
    if not os.path.isfile(p):
        raise HTTPException(404, "demo asset not found")
    if p.endswith(".json"):
        import json as _json
        return JSONResponse(_json.load(open(p, encoding="utf-8")))
    return FileResponse(p)


# ── SegFormer / fusion / change — identical responses to the HF Space ──
def _predict_rgb(rgb):
    pred = _gpu_call(seg.segment, MODEL_(), rgb)
    return {
        "master_map_base64": seg.png_b64(seg.overlay(rgb, pred)),
        "raw_mask_base64": seg.png_b64(seg.colorize(pred)),
        "class_map_base64": seg.png_b64_gray(pred),
        "class_defs": seg.CLASS_NAMES,
        "stats": seg.class_stats(pred),
        "size": {"width": int(rgb.shape[1]), "height": int(rgb.shape[0])},
        "served_by": "gpu",
    }


def _fuse_rgb(rgb):
    import fusion

    def run():
        pred = seg.segment(MODEL_(), rgb)
        return fusion.fuse(rgb, pred)

    f = _gpu_call(run)
    return {
        "mode": "fusion",
        "master_map_base64": seg.png_b64(f["overlay_rgb"]),
        "class_map_base64": seg.png_b64_gray(f["semantic_ids"]),
        "class_defs": seg.CLASS_NAMES,
        "working_size": f["working_size"],
        "building_count": f["building_count"],
        "sam_refined": f["sam_refined"],
        "buildings_geojson": f["buildings_geojson"],
        "roads_geojson": f["roads_geojson"],
        "stats": f["stats"],
        "size": {"width": int(rgb.shape[1]), "height": int(rgb.shape[0])},
        "served_by": "gpu",
    }


def _change(rgb1, rgb2, mode="building"):
    import change as cd
    out = _gpu_call(cd.change, rgb1, rgb2, MODEL_(), mode=mode)
    out["served_by"] = "gpu"
    return out


async def _read(upload: UploadFile):
    data = await upload.read()
    if not data:
        raise HTTPException(400, "Empty file")
    try:
        return seg.read_image_any(data, upload.filename or "")
    except Exception as e:
        raise HTTPException(400, f"Could not read image: {e}")


def _read_r2(key, filename=""):
    if not key or not key.startswith("temp/"):
        raise HTTPException(400, "Invalid R2 key")
    try:
        data = r2().get_object(Bucket=R2_BUCKET, Key=key)["Body"].read()
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(404, f"Could not read object from R2: {e}")
    return seg.read_image_any(data, filename or key)


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    return _predict_rgb(await _read(file))


@app.post("/predict-fusion")
async def predict_fusion(file: UploadFile = File(...)):
    return _fuse_rgb(await _read(file))


@app.post("/change-detection")
async def change_detection(past: UploadFile = File(...), present: UploadFile = File(...), mode: str = Form("building")):
    return _change(await _read(past), await _read(present), mode)


@app.get("/r2/presign")
def r2_presign(filename: str, content_type: str = "application/octet-stream"):
    ext = os.path.splitext(filename)[1] or ".bin"
    key = f"temp/{uuid.uuid4().hex}{ext}"
    put_url = r2().generate_presigned_url("put_object", Params={"Bucket": R2_BUCKET, "Key": key, "ContentType": content_type}, ExpiresIn=3600)
    return {"key": key, "put_url": put_url, "content_type": content_type}


@app.post("/predict-url")
def predict_url(payload: dict = Body(...)):
    return _predict_rgb(_read_r2(payload.get("key"), payload.get("filename", "")))


@app.post("/predict-fusion-url")
def predict_fusion_url(payload: dict = Body(...)):
    return _fuse_rgb(_read_r2(payload.get("key"), payload.get("filename", "")))


@app.post("/change-detection-url")
def change_url(payload: dict = Body(...)):
    rgb1 = _read_r2(payload.get("past_key"), payload.get("past_filename", ""))
    rgb2 = _read_r2(payload.get("present_key"), payload.get("present_filename", ""))
    return _change(rgb1, rgb2, payload.get("mode", "building"))


@app.post("/r2/delete")
def r2_delete(payload: dict = Body(...)):
    keys = [k for k in (payload.get("keys") or []) if k and str(k).startswith("temp/")]
    for k in keys:
        try:
            r2().delete_object(Bucket=R2_BUCKET, Key=k)
        except Exception:
            pass
    return {"deleted": keys}


# ── imagery ──────────────────────────────────────────────────────
def _public_img(r):
    r = dict(r)
    r.pop("source_path", None)
    r.pop("cog_path", None)
    return r


@app.get("/imagery")
def imagery_list():
    return [_public_img(r) for r in db.list_imagery()]


@app.get("/imagery/{img_id}")
def imagery_get(img_id: str):
    r = db.get_imagery(img_id)
    if not r:
        raise HTTPException(404, "imagery not found")
    return _public_img(r)


@app.get("/imagery/raw/files", dependencies=[Depends(require_key)])
def raw_files():
    """Files sitting in data/raw, ready to ingest."""
    return [{"path": str(p), "name": p.name, "gb": round(p.stat().st_size / 2**30, 3)}
            for p in sorted(config.RAW.rglob("*")) if p.is_file() and p.suffix.lower() in imagery.RASTER_EXT]


@app.post("/imagery/ingest", dependencies=[Depends(require_key)])
def imagery_ingest(payload: dict = Body(...)):
    try:
        img_id = imagery.start_ingest(payload.get("path", ""), payload.get("name"), payload.get("kind", "drone"),
                                      payload.get("district"), payload.get("captured"), bool(payload.get("delete_source")))
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"id": img_id, "status": "ingesting"}


# ── Direct, resumable upload of very large files (tens of GB) straight to this server ──
# The sender (send_to_gpu.py) PUTs ≤90 MB pieces — the free Cloudflare tunnel caps a
# request at 100 MB — each tagged with its byte offset. Nothing is stored in R2.
def _upload_path(name):
    safe = os.path.basename(name).replace("..", "")
    if not safe or not safe.lower().endswith(imagery.RASTER_EXT):
        raise HTTPException(400, f"not a raster file name: {name}")
    return config.RAW / safe


def _registered(final):
    """Imagery already created from this upload (ingest moves the file into cogs/)."""
    for r in db.list_imagery():
        if r.get("source_path") == str(final) and r.get("status") in ("ingesting", "ready"):
            return r
    return None


@app.get("/uploads/{name}", dependencies=[Depends(require_key)])
def upload_status(name: str):
    final = _upload_path(name)
    part = final.with_name(final.name + ".part")
    reg = _registered(final)
    if reg:   # finished and registered — never resend a 45 GB file because the sender was re-run
        return {"name": final.name, "bytes": reg.get("source_bytes"), "complete": True, "registered": reg["id"]}
    if final.exists():
        return {"name": final.name, "bytes": final.stat().st_size, "complete": True}
    return {"name": final.name, "bytes": part.stat().st_size if part.exists() else 0, "complete": False}


@app.put("/uploads/{name}", dependencies=[Depends(require_key)])
async def upload_piece(name: str, request: Request, offset: int = Query(...), total: int = Query(...)):
    final = _upload_path(name)
    part = final.with_name(final.name + ".part")
    if final.exists():
        return {"bytes": final.stat().st_size, "complete": True}
    have = part.stat().st_size if part.exists() else 0
    if offset != have:                       # sender is out of step (e.g. after a reconnect): tell it where to resume
        return JSONResponse({"bytes": have, "complete": False, "resume_from": have}, status_code=409)
    n = 0
    with open(part, "ab") as fh:
        async for chunk in request.stream():
            fh.write(chunk)
            n += len(chunk)
    have += n
    if have > total:
        part.unlink(missing_ok=True)
        raise HTTPException(400, "received more bytes than the declared total — upload reset, start again")
    if have == total:
        os.replace(part, final)
        return {"bytes": have, "complete": True}
    return {"bytes": have, "complete": False}


@app.post("/uploads/{name}/ingest", dependencies=[Depends(require_key)])
def upload_ingest(name: str, payload: dict = Body(default={})):
    final = _upload_path(name)
    reg = _registered(final)
    if reg:
        return {"id": reg["id"], "status": reg["status"], "note": "already registered"}
    if not final.exists():
        raise HTTPException(409, "upload not complete yet")
    try:
        img_id = imagery.start_ingest(str(final), payload.get("name"), payload.get("kind", "drone"),
                                      payload.get("district"), payload.get("captured"), False)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"id": img_id, "status": "ingesting"}


@app.post("/imagery/import-r2", dependencies=[Depends(require_key)])
def imagery_import_r2(payload: dict = Body(...)):
    """Import a large raster that was uploaded to R2 (e.g. uploads/drone/ongole/clip_01.tif)."""
    key = payload.get("key", "")
    if not key.startswith("uploads/"):
        raise HTTPException(400, "key must be under uploads/")
    try:
        img_id = imagery.start_import_r2(r2(), R2_BUCKET, key, payload.get("name"), payload.get("kind", "drone"),
                                         payload.get("district"), payload.get("captured"),
                                         payload.get("delete_after", True))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(404, f"Could not import {key}: {e}")
    return {"id": img_id, "status": "ingesting"}


@app.delete("/imagery/{img_id}", dependencies=[Depends(require_key)])
def imagery_delete(img_id: str):
    r = db.get_imagery(img_id)
    if not r:
        raise HTTPException(404, "imagery not found")
    if r.get("cog_path"):
        try:
            os.remove(r["cog_path"])
        except OSError:
            pass
    db.delete_imagery(img_id)
    return {"deleted": img_id}


@app.get("/imagery/{img_id}/tiles/{z}/{x}/{y}.{fmt}")
def imagery_tile(img_id: str, z: int, x: int, y: int, fmt: str, size: int = Query(256)):
    r = db.get_imagery(img_id)
    if not r or r["status"] != "ready":
        raise HTTPException(404, "imagery not ready")
    try:
        data = imagery.tile(r["cog_path"], z, x, y, fmt=fmt, size=512 if size >= 512 else 256)
    except Exception as e:   # a failed tile must not become a CORS-less 500 in the browser
        print(f"[tile] {img_id} {z}/{x}/{y}: {e}", flush=True)
        return Response(status_code=204, headers={"Cache-Control": "no-store"})
    if data is None:
        return Response(status_code=204)
    return Response(data, media_type="image/webp" if fmt == "webp" else "image/png",
                    headers={"Cache-Control": "public, max-age=86400"})


# ── jobs ─────────────────────────────────────────────────────────
@app.post("/jobs", dependencies=[Depends(require_key)])
def job_create(payload: dict = Body(...)):
    task = payload.get("task")
    if task not in ("segment", "fusion", "pothole", "refine"):
        raise HTTPException(400, "task must be segment | fusion | pothole | refine")
    img = db.get_imagery(payload.get("imagery_id", ""))
    if not img:
        raise HTTPException(404, "imagery not found")
    if img["status"] != "ready":
        raise HTTPException(409, f"imagery is {img['status']}")
    return {"id": db.add_job(img["id"], task, payload.get("params") or {}), "status": "queued"}


@app.get("/jobs")
def job_list(imagery_id: str = Query(None), status: str = Query(None),
             limit: int = Query(0)):
    """Jobs, newest first. `status` takes a comma-separated list.

    The filter exists for the webapp's "what is still pending?" check. This
    table holds every run ever made on the host - 648 of them on the main
    laptop - and shipping all of it through a Cloudflare quick tunnel to find
    the two queued rows took longer than the cancel it was there to offer.
    """
    rows = db.list_jobs(imagery_id)
    if status:
        want = {w.strip() for w in status.split(",") if w.strip()}
        rows = [r for r in rows if r.get("status") in want]
    if limit > 0:
        rows = rows[:limit]
    return rows


@app.get("/jobs/{jid}")
def job_get(jid: str):
    j = db.get_job(jid)
    if not j:
        raise HTTPException(404, "job not found")
    return j


@app.post("/jobs/{jid}/cancel", dependencies=[Depends(require_key)])
def job_cancel(jid: str):
    j = db.get_job(jid)
    if not j:
        raise HTTPException(404, "job not found")
    if j["status"] in ("queued", "running"):
        db.update_job(jid, status="cancelled")
    return db.get_job(jid)


# ── results ──────────────────────────────────────────────────────
def _done_job(jid):
    j = db.get_job(jid)
    if not j or not j.get("result_dir"):
        raise HTTPException(404, "job not found")
    return j


@app.get("/results/{jid}/download")
def result_download(jid: str):
    j = _done_job(jid)
    p = os.path.join(j["result_dir"], "results.gpkg")
    if not os.path.isfile(p):
        raise HTTPException(404, "no vector results yet")
    return FileResponse(p, filename=f"{jid}.gpkg", media_type="application/geopackage+sqlite3")


#: Which feature class a result layer belongs to, and how to recognise it.
#: The key column is the identifier that only that feature class carries, and
#: the geometry test is the issued model's own: BUILDING FOOTPRINT is Polygon
#: and ROAD NETWORK is Polyline, so the corridor polygons a road job also
#: produces stay in the full result and out of the strict handover - a
#: shapefile holds one geometry type, and theirs is the line.
_DM_CLASSES = (
    # (feature class, key column, geometry types, prepend the layer name)
    ("Buildings", "bld_id", ("Polygon", "MultiPolygon"), True),
    ("Road_Network", "rd_id", ("LineString", "MultiLineString"), False),
)


def _datamodel_frames(jid, crs=32644):
    """A job's results sorted into the department's feature classes.

    A job writes a layer per class - the four floor-change verdicts, new and
    demolished, plain buildings, road surfaces, centrelines - because that is
    how they are drawn. The department's model has one feature class per kind
    of thing, so handover merges the layers that belong together and keeps the
    class as REMARKS, which is the only free text field the model offers and
    is where a reader will look for it. A road layer already carries a REMARKS
    saying what it is, so nothing is prepended there.

    Returns (job, {feature class: GeoDataFrame}) for whatever the job
    produced; raises 404 when it produced nothing the model describes.
    """
    import geopandas as gpd
    import pandas as pd
    import pyogrio

    import datamodel as DM

    j = _done_job(jid)
    p = os.path.join(j["result_dir"], "results.gpkg")
    if not os.path.isfile(p):
        raise HTTPException(404, "no vector results yet")

    parts = {}
    for info in pyogrio.list_layers(p):
        name = info[0]
        g = gpd.read_file(p, layer=name)
        if not len(g):
            continue
        cols = {str(c).lower() for c in g.columns}
        kinds = set(g.geom_type.dropna().unique())
        for klass, key, geoms, label in _DM_CLASSES:
            if key not in cols or not (kinds & set(geoms)):
                continue
            h = g[g.geom_type.isin(geoms)]
            if not len(h):
                continue
            if h.crs is not None and crs and h.crs.to_epsg() != int(crs):
                h = h.to_crs(int(crs))
            c = DM.conform(h, klass)
            if label:
                # The class the feature was drawn under is a fact about it,
                # and REMARKS is the model's only home for one.
                #
                # Appended, not prepended. REMARKS has no description in
                # DATAMODEL.xlsx, but the delivered data says what it is for:
                # 31,200 of the 31,207 non-empty values are ten digits
                # beginning 1035, the ULB code - it is the property
                # assessment number. So the number keeps the front of the
                # field, where a reader and a parser both look for it, and
                # our class goes after it.
                c["REMARKS"] = [
                    (name if not r else "%s; %s" % (r, name))[:254]
                    for r in c["REMARKS"].fillna("")
                ]
            parts.setdefault(klass, []).append(c)
            break
    if not parts:
        raise HTTPException(404, "this job produced nothing the data model describes")
    out = {}
    for klass, frames in parts.items():
        out[klass] = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True),
                                      crs=frames[0].crs)
    return j, out


def _dm_readme(fh, jid, epsg, frames):
    """What is in the handover, and what is missing from it."""
    import datamodel as DM

    fh.write("Handover for job %s, EPSG:%d\n" % (jid, epsg))
    fh.write("Schema: GIS-DATAMODEL/DATAMODEL.xlsx\n\n")
    for klass, out in frames.items():
        spec = DM.SCHEMA[klass]
        fh.write("%s.shp - %s, %s, %d features\n"
                 % (klass, spec["feature_name"], spec["geometry"], len(out)))
        fh.write("  source in the model: %s\n" % spec["source"])
        fh.write("  Fields, in the issued order:\n")
        for name, kind, size, desc in spec["fields"]:
            fh.write("    %-11s %-7s %-6s %s\n" % (name, kind, size, desc))
        notes = DM.validate(out, klass)
        fh.write("  Completeness of this extract:\n")
        fh.write("    conformant on every field\n" if not notes
                 else "".join("    %s\n" % n for n in notes))
        fh.write("\n")
    if DM.BUILDINGS in frames:
        fh.write("BLD_ID beginning 2%d or above is an identifier minted by\n"
                 "the platform for a footprint with no matching 2017 survey\n"
                 "record. REMARKS carries the class the feature was detected\n"
                 "under.\n\n" % DM.MINT_BASE)
    if DM.ROADS in frames:
        fh.write("Road fields are taken from the nearest recorded segment of\n"
                 "the delivered Road_Network, within %.0f m. The road surface\n"
                 "polygons a road job also produces are in the job's own\n"
                 "GeoPackage: the issued ROAD NETWORK geometry is Polyline, so\n"
                 "only the centrelines are here.\n" % DM.SEG_SNAP_M)


@app.get("/results/{jid}/datamodel.gpkg")
def result_datamodel_gpkg(jid: str, epsg: int = Query(32644)):
    """The job's results in the department's issued schema, nothing else."""
    import tempfile

    j, frames = _datamodel_frames(jid, epsg)
    tmp = os.path.join(tempfile.gettempdir(), f"dm_{jid}.gpkg")
    if os.path.exists(tmp):
        os.remove(tmp)
    for klass, out in frames.items():
        out.to_file(tmp, layer=klass, driver="GPKG")
    return FileResponse(tmp, filename=f"{jid}_datamodel.gpkg",
                        media_type="application/geopackage+sqlite3")


@app.get("/results/{jid}/datamodel.zip")
def result_datamodel_shp(jid: str, epsg: int = Query(32644)):
    """The same, as the shapefile set the department works in.

    Shapefile because that is what they sent us and what their desktop GIS
    opens without ceremony. Every issued field name is ten characters or
    fewer, so none of them is truncated on the way out - which is the usual
    reason not to hand over a shapefile.
    """
    import shutil
    import tempfile
    import zipfile

    j, frames = _datamodel_frames(jid, epsg)
    work = tempfile.mkdtemp(prefix=f"dm_{jid}_")
    try:
        for klass, out in frames.items():
            out.to_file(os.path.join(work, f"{klass}.shp"),
                        driver="ESRI Shapefile", engine="pyogrio")
        with open(os.path.join(work, "README.txt"), "w", encoding="utf-8") as fh:
            _dm_readme(fh, jid, epsg, frames)
        zp = os.path.join(tempfile.gettempdir(), f"dm_{jid}.zip")
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(os.listdir(work)):
                z.write(os.path.join(work, f), f)
        return FileResponse(zp, filename=f"{jid}_datamodel_shp.zip",
                            media_type="application/zip")
    finally:
        shutil.rmtree(work, ignore_errors=True)


@app.get("/results/{jid}/datamodel/report")
def result_datamodel_report(jid: str):
    """How far this job's results conform, field by field. No download."""
    import datamodel as DM

    j, frames = _datamodel_frames(jid)
    layers, ok = [], True
    for klass, out in frames.items():
        notes = DM.validate(out, klass)
        ok = ok and not notes
        layers.append({
            "feature_class": klass,
            "feature_name": DM.SCHEMA[klass]["feature_name"],
            "geometry": DM.SCHEMA[klass]["geometry"],
            "features": len(out),
            "fields": [{"name": n, "type": t, "size": s, "description": d,
                        "populated": int(out[n].notna().sum())}
                       for n, t, s, d in DM.SCHEMA[klass]["fields"]],
            "notes": notes,
            "conformant": not notes,
        })
    return {"job": jid, "model": "GIS-DATAMODEL/DATAMODEL.xlsx",
            "layers": layers, "conformant": ok}


@app.get("/results/{jid}/{layer}.geojson")
def result_layer(jid: str, layer: str, bbox: str = Query(None), limit: int = Query(20000), zoom: float = Query(None),
                 on_road: int = Query(None)):
    import pyogrio
    j = _done_job(jid)
    p = os.path.join(j["result_dir"], "results.gpkg")
    if not os.path.isfile(p) or layer not in (j.get("layers") or {}) and j["status"] == "done":
        return JSONResponse({"type": "FeatureCollection", "features": []})
    bb = tuple(float(v) for v in bbox.split(",")) if bbox else None
    try:
        where = None
        if on_road is not None and layer == "road_damage":
            where = f"on_road = {1 if on_road else 0}"       # road-gated detections (or the filtered-out ones)
        df = pyogrio.read_dataframe(p, layer=layer, bbox=bb, where=where, max_features=max(1, min(limit, 200000)))
    except Exception:
        return JSONResponse({"type": "FeatureCollection", "features": []})
    if not len(df):
        return JSONResponse({"type": "FeatureCollection", "features": []})
    geoms = df.geometry.values
    if zoom is not None and zoom < 16:
        geoms = shapely.simplify(geoms, 360.0 / (512 * 2 ** float(zoom)) / 2, preserve_topology=False)
    geoms = shapely.transform(geoms, lambda c: np.round(c, 7))
    gj = shapely.to_geojson(geoms)
    # The GeoPackage stores WARD_NO and TFLOR as INTEGER, but a column with a
    # gap in it reads back as float64, so the map and the GeoJSON download
    # showed ward 36.0 while the handover said 36. Put them back before the
    # JSON is written, so one value is one value everywhere.
    import pandas as _pd
    for _c in ("WARD_NO", "TFLOR"):
        if _c in df.columns:
            try:
                df[_c] = _pd.array([None if v is None or v != v else int(v)
                                    for v in df[_c]], dtype="Int64")
            except (TypeError, ValueError):
                pass
    props = df.drop(columns=df.geometry.name).to_json(orient="records", lines=True).splitlines() if len(df.columns) > 1 else ["{}"] * len(df)
    feats = ",".join('{"type":"Feature","properties":%s,"geometry":%s}' % (pr, g) for pr, g in zip(props, gj) if g)
    return Response('{"type":"FeatureCollection","features":[' + feats + ']}', media_type="application/json")


CLASS_COLORMAP = {0: (0, 0, 0, 0), 1: (239, 68, 68, 190), 2: (234, 179, 8, 210), 3: (59, 130, 246, 190), 4: (156, 163, 175, 160)}

# Both tasks write a file called classes.tif, and they do NOT share a legend:
# SegFormer's 5 classes and the land-cover model's 9 index entirely different
# things. Colouring one with the other's table is silent — the tiles render,
# they are simply wrong — so the table is chosen by the job's task rather than
# being a single global.
def _change_colormaps():
    """Built lazily so a problem here cannot stop the server importing."""
    out = {}
    try:
        import classchange as cc
        out["vegchange"] = cc.colormap("vegetation")
    except Exception:
        pass
    try:
        # Building change has its own five classes and its own table; it no
        # longer shares the land-cover change legend, because its classes are
        # matched building instances rather than differenced pixel classes.
        import bldgchange
        out["buildingchange"] = bldgchange.COLORMAP
    except Exception:
        pass
    return out


TASK_COLORMAPS = {"landcover": landcover.COLORMAP,
                  # Water detection is the land-cover model keeping only its
                  # water class; without this entry its tiles were coloured
                  # with the 5-class table, which has no class 6, and every
                  # pond drew transparent while the legend said "Water".
                  "water": landcover.COLORMAP,
                  "waterchange": waterchange.COLORMAP,
                  **_change_colormaps()}


def _colormap_for(job, path=None):
    """The job's palette: its task's table, else the colour table its own
    class raster carries (every class raster is written with one), and only
    then the old 5-class table. A task missing from TASK_COLORMAPS can no
    longer draw invisible."""
    cm = TASK_COLORMAPS.get(job.get("task"))
    if cm is None and path:
        try:
            import rasterio
            with rasterio.open(path) as src:
                cm = {int(k): tuple(int(c) for c in v) for k, v in src.colormap(1).items()}
                if src.nodata is not None:
                    cm[int(src.nodata)] = (0, 0, 0, 0)
        except Exception:
            cm = None
    return cm or CLASS_COLORMAP


@app.get("/results/{jid}/classes/{z}/{x}/{y}.png")
def result_class_tile(jid: str, z: int, x: int, y: int):
    j = _done_job(jid)
    p = os.path.join(j["result_dir"], "classes.tif")
    if not os.path.isfile(p):
        raise HTTPException(404, "no class map for this job")

    # Render once, then serve the bytes. A finished job's classes.tif never
    # changes, so this is always safe, and it matters: the overlay is reached
    # through a Cloudflare quick tunnel that Mapbox can saturate on its own,
    # and every re-render was competing with the job polling for it. Panning
    # back over ground already seen now costs a file read.
    # "tiles2": the first cache held water tiles rendered with the wrong
    # palette (fully transparent); a new folder redraws them once.
    key = os.path.join(j["result_dir"], "tiles2", str(z), str(x), f"{y}.png")
    try:
        if os.path.getmtime(key) >= os.path.getmtime(p):
            with open(key, "rb") as fh:
                return Response(fh.read(), media_type="image/png",
                                headers={"Cache-Control": "public, max-age=86400"})
    except OSError:
        pass

    data = imagery.tile(p, z, x, y, colormap=_colormap_for(j, p))
    if data is None:
        return Response(status_code=204)
    try:
        os.makedirs(os.path.dirname(key), exist_ok=True)
        tmp = key + ".part"
        with open(tmp, "wb") as fh:
            fh.write(data)
        os.replace(tmp, key)
    except OSError:
        pass        # a cache that cannot be written is not a reason to fail
    return Response(data, media_type="image/png", headers={"Cache-Control": "public, max-age=86400"})


@app.get("/results/{jid}/classes.tif")
def result_classes_tif(jid: str):
    """The job's class raster itself, for QGIS.

    It carries its own colour table, so it opens already styled rather than as
    a grey 0-8 ramp that has to be classified by hand every time.
    """
    j = _done_job(jid)
    p = os.path.join(j["result_dir"], "classes.tif")
    if not os.path.isfile(p):
        raise HTTPException(404, "no class map for this job")
    return FileResponse(p, filename=f"{jid}_classes.tif", media_type="image/tiff")


@app.get("/results/{jid}/legend")
def result_legend(jid: str):
    """The key for this job's class tiles, in the tiles' own colours.

    The map asks for this instead of hard-coding a legend, so a palette change
    on the server cannot leave the webapp drawing a key that disagrees with
    the pixels underneath it.
    """
    j = _done_job(jid)
    task = j.get("task")
    if task in ("waterchange", "buildingchange", "vegchange", "roadchange"):
        import json as _json
        st = j.get("stats")
        if isinstance(st, str):
            try:
                st = _json.loads(st)
            except ValueError:
                st = None
        if task == "waterchange":
            return {"task": task, "classes": waterchange.legend(st)}
        if task == "buildingchange":
            import bldgchange
            return {"task": task, "classes": bldgchange.legend(st)}
        if task == "roadchange":
            import changeroads
            return {"task": task, "classes": changeroads.legend(st)}
        import classchange as cc
        return {"task": task, "classes": cc.legend("vegetation", st)}
    if task == "waterquality":
        import json as _json
        import waterquality as wq
        st = j.get("stats")
        if isinstance(st, str):
            try:
                st = _json.loads(st)
            except ValueError:
                st = None
        return {"task": task, "classes": wq.legend(st)}
    if task in ("landcover", "water"):
        import json as _json
        stats = j.get("stats")
        if isinstance(stats, str):
            try:
                stats = _json.loads(stats)
            except ValueError:
                stats = None
        counts = (stats or {}).get("class_pixels")
        px_area = (stats or {}).get("px_area_m2")
        rows = landcover.legend(counts, px_area_m2=px_area)
        if task == "water":
            # The other eight classes were set aside before the raster was
            # written, so listing them would be a key for colours that are
            # not on the map.
            rows = [r for r in rows if str(r.get("name", "")).lower() == "water"]
        return {"task": task, "classes": rows}
    return {"task": task,
            "classes": [{"id": i, "name": n, "color": "#%02x%02x%02x" % CLASS_COLORMAP[i][:3],
                         "alpha": CLASS_COLORMAP[i][3]}
                        for i, n in sorted(seg.CLASS_NAMES.items()) if i in CLASS_COLORMAP]}


# ── ask the survey ───────────────────────────────────────────────
#
# The question box in the webapp calls /ask on whichever server the app has
# discovered, and that is this one — the model server is what the tunnel
# publishes. The answering logic itself lives in local-server/ask.py, which
# turns the sentence into a fixed query plan with a local Qwen model and then
# computes every figure from the survey knowledge base, so the model cannot
# invent a pothole count.
#
# It is imported from there rather than copied: two divergent copies of the
# answering rules would be worse than a path import. If local-server is not
# alongside this one — the GPU bundle can be deployed on its own — the route
# says so plainly instead of pretending the survey had no answer.
_ASK = {"mod": None, "why": "not loaded yet"}

ASK_KB_DIR = os.environ.get("ASK_KB_DIR", r"D:/GEO_SERVE")


def _ask_module():
    if _ASK["mod"] is not None:
        return _ASK["mod"], None
    here = os.path.dirname(os.path.abspath(__file__))
    cand = os.path.normpath(os.path.join(here, "..", "..", "local-server"))
    if not os.path.isdir(cand):
        _ASK["why"] = "local-server is not installed next to this server"
        return None, _ASK["why"]
    if cand not in sys.path:
        sys.path.insert(0, cand)
    try:
        import ask as _m
        _ASK["mod"] = _m
        return _m, None
    except Exception as e:                     # a missing dependency, usually
        _ASK["why"] = f"{type(e).__name__}: {e}"
        return None, _ASK["why"]


@app.get("/ask")
def ask_get(q: str = Query(..., min_length=2, max_length=400)):
    """A question in English, answered from the survey's own numbers."""
    mod, why = _ask_module()
    if mod is None:
        return JSONResponse({"ok": False, "answer": None, "roads": [],
                             "error": f"the question service is unavailable — {why}"},
                            status_code=503)
    try:
        return mod.run(q, ASK_KB_DIR)
    except Exception as e:
        print("[ask]", repr(e)[:200], flush=True)
        return JSONResponse({"ok": False, "answer": None, "roads": [],
                             "error": str(e)[:200]}, status_code=200)


@app.get("/ask/health")
def ask_health():
    mod, why = _ask_module()
    if mod is None:
        return {"ok": False, "error": why, "kb_dir": ASK_KB_DIR}
    data = mod.kb(ASK_KB_DIR)
    return {"ok": bool(data), "model": mod.MODEL, "ollama": mod.ollama_up(),
            "kb_dir": ASK_KB_DIR, "roads": (data or {}).get("totals", {})}
