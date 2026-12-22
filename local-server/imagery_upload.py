"""New imagery from the webapp: upload in pieces, then on the map and ready to run.

The flow, end to end:

  1. POST /upload/start     name the image (district, drone/satellite, year)
  2. PUT  /upload/{name}    the file, in pieces of CHUNK_MB, each at its byte
                            offset - the public tunnel refuses a request over
                            100 MB, and a dropped connection resumes from the
                            last piece rather than from zero
  3. POST /upload/{name}/finish
                            checked (a GeoTIFF with a CRS, three bands or
                            more), moved into the data folder - the map shows
                            it on the next rescan - and registered on the model
                            server, which is what lets the area models run on it
  4. GET  /upload/{name}    progress, including the model server's
                            registration (it compresses the file to a
                            cloud-optimised GeoTIFF first unless it already is one)

Two catalogs hold imagery on a serving host, the data folder this server tiles
from and the model server's own. Registering on only one is what produced "no
ingested imagery covers that area" for the Guntur drone survey, so step 3 does
both. The model server's ingest MOVES the file it is given, so it is given a
hard link (or, across disks, a copy), never the data folder's own entry.

Once the model server has a compressed copy, the data folder's file is swapped
for a link to it: the map then tiles from the same cloud-optimised file, which
is faster at low zoom, and the disk holds the image once rather than twice.

Writes need SP_UPLOAD_TOKEN, sent as X-Upload-Token. Unset, uploads are off:
this address is public, and an open upload endpoint is free disk for anyone.
"""
import json
import os
import re
import shutil
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from fastapi import APIRouter, Body, Header, HTTPException, Query, Request

CHUNK_MB = 32                       # well under the tunnel's 100 MB request cap
MAX_GB = float(os.environ.get("SP_UPLOAD_MAX_GB", "20"))
KINDS = ("drone", "satellite")

router = APIRouter()
_cfg = {}                           # data_dir, gpu, refresh - set by setup()
_lock = threading.Lock()


def setup(data_dir, gpu_server, refresh):
    _cfg.update(data_dir=Path(data_dir), gpu=gpu_server.rstrip("/"), refresh=refresh)


def _token():
    return os.environ.get("SP_UPLOAD_TOKEN", "").strip()


def _auth(tok):
    want = _token()
    if not want:
        raise HTTPException(503, "Uploads are not switched on for this server (SP_UPLOAD_TOKEN is unset).")
    if (tok or "").strip() != want:
        raise HTTPException(401, "Wrong or missing upload key.")


def _incoming():
    # Under a folder starting with "_", so the scan never publishes a half-sent file.
    d = _cfg["data_dir"] / "_incoming"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _state_path():
    return _incoming() / "uploads.state"


def _load():
    try:
        return json.loads(_state_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save(st):
    tmp = _state_path().with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1), encoding="utf-8")
    os.replace(tmp, _state_path())


def _update(key, **kw):
    with _lock:
        st = _load()
        st.setdefault(key, {}).update(kw)
        _save(st)
        return dict(st[key])


def _slug(s):
    return re.sub(r"[^a-z0-9]+", "_", str(s or "").lower()).strip("_")[:40]


def _gpu_raw():
    """The model server's drop folder: its ingest only accepts files under it."""
    root = os.environ.get("SP_DATA")
    base = Path(root) if root else Path(__file__).resolve().parents[1] / "gpu-server" / "data"
    return base / "raw"


def _gpu(path, payload=None, method=None, timeout=60):
    key = os.environ.get("SP_API_KEY", "")
    req = urllib.request.Request(
        _cfg["gpu"] + path, method=method or ("POST" if payload is not None else "GET"),
        data=None if payload is None else json.dumps(payload).encode(),
        headers={"content-type": "application/json", "x-api-key": key})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read() or b"{}")


@router.get("/upload/config")
def upload_config():
    """Whether this server takes uploads, so the webapp can say so before a 40 GB send."""
    free = shutil.disk_usage(_cfg["data_dir"]).free if _cfg["data_dir"].exists() else 0
    return {"enabled": bool(_token()), "chunk_mb": CHUNK_MB, "max_gb": MAX_GB,
            "free_gb": round(free / 2**30, 1)}


@router.post("/upload/start")
def upload_start(body: dict = Body(...), x_upload_token: str = Header(default="")):
    _auth(x_upload_token)
    fname = os.path.basename(str(body.get("file_name") or ""))
    size = int(body.get("size") or 0)
    kind = str(body.get("kind") or "").lower()
    district = _slug(body.get("district"))
    year = str(body.get("captured") or "").strip()
    label = str(body.get("label") or "").strip()[:80]
    if not fname.lower().endswith((".tif", ".tiff")):
        raise HTTPException(400, "Send a GeoTIFF (.tif or .tiff).")
    if kind not in KINDS:
        raise HTTPException(400, "Say whether it is drone or satellite imagery.")
    if not district:
        raise HTTPException(400, "Say which district it covers.")
    if not re.fullmatch(r"(19|20)\d\d", year):
        raise HTTPException(400, "Give the year it was captured, e.g. 2026.")
    if size <= 0 or size > MAX_GB * 2**30:
        raise HTTPException(400, f"Files up to {MAX_GB:g} GB are accepted here.")
    # Room for the file, the model server's compressed copy and some slack.
    free = shutil.disk_usage(_cfg["data_dir"]).free
    if free < size * 2.2 + 2 * 2**30:
        raise HTTPException(507, f"Not enough disk on the server: {free / 2**30:.1f} GB free, "
                                 f"about {size * 2.2 / 2**30 + 2:.1f} GB needed.")
    # The same image sent again (same name, size and details) resumes, not restarts.
    stem = "_".join(x for x in (district, year, kind, _slug(label or Path(fname).stem)) if x)
    name = f"{stem}_{size}"
    st = _load().get(name)
    if st and st.get("status") in ("registering", "ready"):
        return {**st, "name": name}
    part = _incoming() / f"{name}.part"
    have = part.stat().st_size if part.exists() else 0
    return {**_update(name, name=name, stem=stem, file_name=fname, size=size, kind=kind,
                      district=district, captured=year,
                      label=label or f"{district.title()} {year} {kind}",
                      status="uploading", started=time.time()),
            "bytes": have, "chunk_mb": CHUNK_MB}


@router.put("/upload/{name}")
async def upload_piece(name: str, request: Request, offset: int = Query(...),
                       x_upload_token: str = Header(default="")):
    _auth(x_upload_token)
    st = _load().get(name)
    if not st or st.get("status") != "uploading":
        raise HTTPException(404, "No upload of that name in progress - start it again.")
    part = _incoming() / f"{name}.part"
    have = part.stat().st_size if part.exists() else 0
    if offset != have:
        # Out of step (a retried piece, a reconnect): say where to carry on from.
        return {"bytes": have, "resume_from": have}
    n = 0
    with open(part, "ab") as fh:
        async for chunk in request.stream():
            fh.write(chunk)
            n += len(chunk)
            if have + n > st["size"]:
                break
    have += n
    if have > st["size"]:
        part.unlink(missing_ok=True)
        raise HTTPException(400, "More bytes arrived than the file's size - upload reset, start again.")
    return {"bytes": have, "complete": have == st["size"]}


def _check_raster(p):
    import rasterio
    from rasterio.warp import transform_bounds
    with rasterio.open(p) as src:
        if not src.crs:
            raise ValueError("it has no coordinate system, so it cannot be placed on the map "
                             "(export it from QGIS as a GeoTIFF with its CRS)")
        if src.count < 3:
            raise ValueError(f"it has {src.count} band(s); an RGB image (3 bands or more) is needed")
        b = transform_bounds(src.crs, "EPSG:4326", *src.bounds, densify_pts=21)
        if not (-180 <= b[0] < b[2] <= 180 and -90 <= b[1] < b[3] <= 90):
            raise ValueError("its location does not resolve to a real place on the map")
        return {"bounds": [round(v, 6) for v in b], "width": src.width, "height": src.height,
                "gsd_cm": round(abs(src.res[0]) * (111_320 if src.crs.is_geographic else 1) * 100, 1)}


def _write_meta(fname, st):
    """The data folder's own override file: names the image the way it was described."""
    mp = _cfg["data_dir"] / "meta.json"
    with _lock:
        try:
            meta = json.loads(mp.read_text(encoding="utf-8")) if mp.is_file() else {}
        except ValueError:
            meta = {}
        meta[fname] = {"district": st["district"], "kind": st["kind"],
                       "captured": st["captured"], "name": st["label"]}
        tmp = mp.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(meta, indent=1), encoding="utf-8")
        os.replace(tmp, mp)


@router.post("/upload/{name}/finish")
def upload_finish(name: str, x_upload_token: str = Header(default="")):
    _auth(x_upload_token)
    st = _load().get(name)
    if not st:
        raise HTTPException(404, "No upload of that name.")
    if st.get("status") in ("registering", "ready"):
        return st
    part = _incoming() / f"{name}.part"
    have = part.stat().st_size if part.exists() else 0
    if have != st["size"]:
        raise HTTPException(409, f"Only {have:,} of {st['size']:,} bytes have arrived.")
    try:
        info = _check_raster(part)
    except Exception as e:                                         # noqa: BLE001
        part.unlink(missing_ok=True)
        _update(name, status="failed", why=f"Not usable: {e}")
        raise HTTPException(400, f"The file arrived but is not usable: {e}")
    dest_dir = _cfg["data_dir"] / "uploads"
    dest_dir.mkdir(exist_ok=True)
    final = dest_dir / f"{st['stem']}.tif"
    k = 2
    while final.exists():
        final = dest_dir / f"{st['stem']}_{k}.tif"
        k += 1
    _write_meta(final.name, st)        # before the file appears, so the first scan names it right
    os.replace(part, final)
    st = _update(name, status="registering", file=final.name, **info,
                 data_id=re.sub(r"[^a-z0-9]+", "-", final.stem.lower()).strip("-"))
    try:
        _cfg["refresh"](force=True)
    except Exception:                                              # noqa: BLE001
        pass
    threading.Thread(target=_register, args=(name, final), daemon=True).start()
    return st


def _register(name, final):
    """Give the model server its own entry for the image, then share its compressed copy."""
    try:
        raw = _gpu_raw()
        if not raw.is_dir():
            raise RuntimeError(f"the model server's drop folder was not found ({raw.name}); set SP_DATA")
        link = raw / final.name
        if link.exists():
            link.unlink()
        try:
            os.link(final, link)                 # its ingest moves what it is given: a second entry, not ours
        except OSError:
            shutil.copy2(final, link)            # another disk: a copy
        st = _load()[name]
        r = _gpu("/imagery/ingest", {"path": str(link), "name": st["label"], "kind": st["kind"],
                                    "district": st["district"], "captured": st["captured"]})
        gid = r.get("id")
        _update(name, gpu_id=gid)
        t0 = time.time()
        while time.time() - t0 < 6 * 3600:
            img = _gpu(f"/imagery/{gid}")
            if img.get("status") == "ready":
                break
            if img.get("status") == "failed":
                raise RuntimeError(img.get("error") or "the model server could not register it")
            _update(name, note=img.get("error") or "compressing for the models")
            time.sleep(10)
        else:
            raise RuntimeError("registration on the model server did not finish in 6 hours")
        _share_cog(name, final, gid)
        _update(name, status="ready", note="on the map and ready for the models", finished=time.time())
    except urllib.error.HTTPError as e:
        why = e.read().decode(errors="replace")[:300]
        _update(name, status="failed", why=f"model server refused it ({e.code}): {why}")
    except Exception as e:                                         # noqa: BLE001
        _update(name, status="failed", why=f"model server registration: {e}"[:400])


def _share_cog(name, final, gid):
    """Swap the data folder's file for a link to the model server's compressed copy.

    Only when that copy sits on the same disk (a hard link); otherwise the
    original stays - it is correct, just slower at low zoom.
    """
    cog = _gpu_raw().parent / "cogs" / f"{gid}.tif"
    if not cog.is_file():
        return
    tmp = final.with_name("." + final.name + ".swap")
    try:
        os.link(cog, tmp)
    except OSError:
        return
    os.replace(tmp, final)
    _update(name, shared_cog=True)
    try:
        _cfg["refresh"](force=True)
    except Exception:                                              # noqa: BLE001
        pass


@router.get("/upload/{name}")
def upload_status(name: str):
    st = _load().get(name)
    if not st:
        raise HTTPException(404, "No upload of that name.")
    part = _incoming() / f"{name}.part"
    out = {k: v for k, v in st.items() if k not in ("stem",)}
    if st.get("status") == "uploading":
        out["bytes"] = part.stat().st_size if part.exists() else 0
    return out


@router.get("/upload")
def upload_list():
    """Recent uploads, newest first - so a page reload still shows one registering."""
    st = _load()
    rows = sorted(st.values(), key=lambda r: r.get("started") or 0, reverse=True)[:10]
    out = []
    for r in rows:
        r = {k: v for k, v in r.items() if k not in ("stem",)}
        if r.get("status") == "uploading":
            part = _incoming() / f"{r.get('name')}.part"
            r["bytes"] = part.stat().st_size if part.exists() else 0
        out.append(r)
    return out
