"""Talk to the Urbanly model server.

Deliberately free of any QGIS import so it can be exercised from a plain
Python prompt - the networking is the part most likely to break in the field,
and debugging it through the QGIS Python console is miserable.

urllib only, no requests: QGIS ships its own Python and the set of third-party
packages present varies by install and platform. The one thing a plugin cannot
do is ask the user to pip install into it.
"""
import json
import mimetypes
import os
import time
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_SERVER = os.environ.get("URBANLY_SERVER", "auto")
LOCAL_SERVER = "http://127.0.0.1:8777"

# Where the server publishes its own current address. The free Cloudflare
# tunnel gets a new random hostname every restart, so a URL written down today
# is wrong tomorrow; the server writes its address here and the webapp reads
# it. The plugin does the same, which is what lets it work from a laptop that
# has never been told anything.
DISCOVERY = os.environ.get("URBANLY_DISCOVERY",
                           "https://asashit-smart-property-backend.hf.space/api/gpu-server")
TIMEOUT = 900


class ServerError(RuntimeError):
    pass


def _url(server, path):
    return server.rstrip("/") + path


def _read(resp):
    body = resp.read()
    if resp.headers.get("content-encoding") == "gzip":
        import gzip
        body = gzip.decompress(body)
    return json.loads(body.decode("utf-8"))


def _request(server, path, data=None, method=None, timeout=TIMEOUT, headers=None):
    req = urllib.request.Request(_url(server, path), data=data, method=method)
    # Ask for no compression: urllib does not transparently decode gzip, and a
    # plugin has no business re-implementing content negotiation.
    req.add_header("Accept-Encoding", "identity")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return _read(resp)
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:400]
        try:
            detail = json.loads(detail).get("detail", detail)
        except Exception:
            pass
        raise ServerError(f"{e.code} from {path}: {detail}") from None
    except urllib.error.URLError as e:
        raise ServerError(f"cannot reach {server}: {e.reason}") from None


def _multipart(fields, files):
    """Encode a form the way the server's /hisup/predict expects."""
    boundary = "----urbanly" + os.urandom(8).hex()
    out = []
    for k, v in fields.items():
        out.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode())
    for k, path in files.items():
        name = os.path.basename(path)
        ctype = mimetypes.guess_type(name)[0] or "application/octet-stream"
        with open(path, "rb") as fh:
            blob = fh.read()
        out.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"; filename=\"{name}\"\r\n"
            f"Content-Type: {ctype}\r\n\r\n".encode() + blob + b"\r\n")
    out.append(f"--{boundary}--\r\n".encode())
    return b"".join(out), f"multipart/form-data; boundary={boundary}"


# ── the two ways to run a model ──────────────────────────────────
def discover(timeout=8):
    """The server's current public address, or None.

    Never raises: discovery failing is normal (no internet, backend asleep)
    and the caller still has the local address to fall back on.
    """
    try:
        req = urllib.request.Request(DISCOVERY)
        req.add_header("Accept-Encoding", "identity")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            d = json.loads(resp.read().decode("utf-8"))
        url = (d or {}).get("url") or ""
        return url.rstrip("/") if d.get("online") and url else None
    except Exception:
        return None


def alive(base, timeout=2.5):
    """Does this address answer right now? Never raises."""
    try:
        req = urllib.request.Request(base.rstrip("/") + "/api/health")
        req.add_header("Accept-Encoding", "identity")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


def resolve(server=None, timeout=8):
    """Turn whatever the user typed into a URL to call.

    "auto" (the default) works on the machine running the server and on a
    laptop across the country, without being configured either way.

    Order matters, and it is not the obvious one:

    1. Localhost first. When QGIS is on the same machine as the server this is
       both faster - no round trip through Cloudflare - and immune to the
       tunnel churn below.
    2. Then the published address, but only if it actually answers.

    The published address is checked rather than trusted because the free
    Cloudflare tunnel takes a new hostname on every restart, and the old one
    stops resolving at all. A stale entry used to be returned as-is and the
    run died on "getaddrinfo failed" - with a working server sitting on
    localhost the whole time.
    """
    server = (server or "").strip()
    if server and server.lower() != "auto":
        return server.rstrip("/")
    if alive(LOCAL_SERVER):
        return LOCAL_SERVER
    found = discover(timeout=timeout)
    if found and alive(found, timeout=min(timeout, 6)):
        return found
    # Nothing answered. Hand back localhost so the error names something the
    # user can act on, rather than a hostname that no longer exists.
    return LOCAL_SERVER


def health(server=DEFAULT_SERVER, timeout=10):
    return _request(server, "/api/health", timeout=timeout)


def tasks(server=DEFAULT_SERVER, timeout=15):
    return _request(server, "/area/tasks", timeout=timeout).get("tasks", [])


def sentinel_dates(bbox, server=DEFAULT_SERVER, maxcc=60, limit=40,
                   timeout=30):
    """Satellite passes over `bbox`, newest first, each with its cloud cover.

    Water quality reads Sentinel-2 for a date the operator picks, and which
    dates exist is a property of the satellite's orbit and the cloud over the
    city on the day - not something this panel can work out. Offering a free
    calendar instead would mean most picks land on a day with no pass at all.

    Returns the whole answer, not just the list: a server with no Copernicus
    credentials reports `configured: false` and a `why`, and the panel has to
    say that rather than show an empty box.

    bbox: (minx, miny, maxx, maxy) in EPSG:4326.
    """
    q = "bbox=%s&maxcc=%d&limit=%d" % (
        ",".join("%.6f" % v for v in bbox), int(maxcc), int(limit))
    return _request(server, "/area/sentinel-dates?" + q, timeout=timeout)


def imagery(server=DEFAULT_SERVER, timeout=15):
    """Rasters the model server can run a job on, finest first.

    /area/imagery, not /imagery: the data server answers /imagery from its own
    store and does not proxy it, but imagery_id has to be one of the MODEL
    server's ids for the job to find it.
    """
    return _request(server, "/area/imagery", timeout=timeout).get("imagery", [])


def predict_file(path, server=DEFAULT_SERVER, gsd=None, timeout=TIMEOUT):
    """Delineate one image. A GeoTIFF carries its own resolution and location,
    so the result comes back in EPSG:4326 under `geo` and needs no help."""
    fields = {}
    if gsd:
        fields["gsd"] = str(gsd)
    body, ctype = _multipart(fields, {"file": path})
    return _request(server, "/hisup/predict", data=body, method="POST",
                    timeout=timeout, headers={"Content-Type": ctype})


def landcover_predict(path, server=DEFAULT_SERVER, gsd=None, preview_max=0,
                      want_overlay=False, timeout=TIMEOUT):
    """Classify one image the server has never seen.

    This is the path for a raster that is open in QGIS but not ingested: the
    AOI is clipped locally and posted here, rather than the server streaming
    it out of its own catalogue. The class map comes back as a base64 PNG in
    the upload's own pixel grid, so the caller can georeference it with the
    clip's transform.

    preview_max=0 suppresses the RGB overlay, which is only a picture and
    would otherwise be tens of megabytes of base64 for nothing.
    """
    fields = {"want_overlay": "true" if want_overlay else "false"}
    if gsd:
        fields["gsd"] = str(gsd)
    if preview_max:
        fields["preview_max"] = str(int(preview_max))
    body, ctype = _multipart(fields, {"file": path})
    return _request(server, "/landcover/predict", data=body, method="POST",
                    timeout=timeout, headers={"Content-Type": ctype})


def waterchange_predict(past, present, server=DEFAULT_SERVER, gsd=None,
                        min_water_m2=None, min_change_m2=None,
                        want_overlay=False, preview_max=0, timeout=TIMEOUT):
    """Compare two images of the same ground that the server has never seen.

    Two uploads, not one, and that is the whole point of this endpoint: both
    epochs go through the same land-cover model on one shared grid, so the
    comparison cannot be thrown off by the two sides being classified under
    different settings.

    `gsd` applies to BOTH images, so send it only when neither carries its
    own - a clip out of a QGIS layer normally does. The change map comes
    back as a base64 PNG in the shared grid, which is the coarser of the two
    inputs, so the caller scales the clip's transform to it rather than
    copying it.
    """
    fields = {"want_overlay": "true" if want_overlay else "false"}
    if gsd:
        fields["gsd"] = str(gsd)
    if min_water_m2 is not None:
        fields["min_water_m2"] = str(float(min_water_m2))
    if min_change_m2 is not None:
        fields["min_change_m2"] = str(float(min_change_m2))
    if preview_max:
        fields["preview_max"] = str(int(preview_max))
    body, ctype = _multipart(fields, {"past": past, "present": present})
    return _request(server, "/waterchange/predict", data=body, method="POST",
                    timeout=timeout, headers={"Content-Type": ctype})


def start_area(aoi_geojson, task="hisup", server=DEFAULT_SERVER, **params):
    payload = {"task": task, "aoi": aoi_geojson}
    payload.update({k: v for k, v in params.items() if v not in (None, "", [])})
    return _request(server, "/area", data=json.dumps(payload).encode(), method="POST",
                    timeout=60, headers={"Content-Type": "application/json"})


def area_status(jid, server=DEFAULT_SERVER):
    return _request(server, f"/area/{jid}", timeout=30)


def area_live(jid, since=0, server=DEFAULT_SERVER):
    """Buildings found so far, from `since` onwards.

    The server appends each window's results as it finishes, so this is what
    lets the panel draw the work as it happens rather than at the end. Pass
    back the `next` it returns to get only what is new.
    """
    return _request(server, f"/area/{jid}/live?since={int(since)}", timeout=60)


def area_cancel(jid, server=DEFAULT_SERVER):
    return _request(server, f"/area/{jid}/cancel", data=b"", method="POST", timeout=30)


def area_result(jid, server=DEFAULT_SERVER):
    return _request(server, f"/area/{jid}/result.geojson", timeout=TIMEOUT)


def download_classes(jid, dest, server=DEFAULT_SERVER, timeout=TIMEOUT):
    """Fetch a land-cover job's class raster to `dest`.

    Bytes, not JSON, so it cannot go through _request. The GeoTIFF carries its
    own colour table, which is the point of pulling it rather than the tiles:
    QGIS opens it already styled as the nine OpenEarthMap classes instead of a
    grey 0-8 ramp someone has to classify by hand.
    """
    import shutil
    url = _url(server, "/results/%s/classes.tif" % jid)
    req = urllib.request.Request(url, headers={"accept": "image/tiff"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(dest, "wb") as fh:
        shutil.copyfileobj(resp, fh)
    return dest


def result_legend(jid, server=DEFAULT_SERVER, timeout=30):
    """The class key and each class's share of the drawn area."""
    return _request(server, "/results/%s/legend" % jid, timeout=timeout)


def runs(server=DEFAULT_SERVER, timeout=30):
    """The shared Recent runs list: every run started from the web app, the
    plugin or a script, with its model, image, count and area."""
    return _request(server, "/runs", timeout=timeout).get("runs", [])


def height_health(server=DEFAULT_SERVER, timeout=8):
    """Is a DSM laptop reachable? Its absence is normal, not an error."""
    return _request(server, "/height/health", timeout=timeout)


def enrich_area_heights(jid, server=DEFAULT_SERVER, timeout=180):
    """Measure building heights for a finished area job.

    The heights come from a second machine holding the DSM and DTM, reached
    through the model server - the same path the web app uses, so the QGIS
    plugin cannot disagree with it about what a building's height is.
    """
    return _request(server, f"/height/area/{jid}", data=b"", method="POST",
                    timeout=timeout)


def run_area(aoi_geojson, task="hisup", server=DEFAULT_SERVER,
             on_progress=None, is_cancelled=None, poll=2.0, **params):
    """Start an area job and wait, reporting progress.

    `on_progress(percent, message)` and `is_cancelled()` map onto QGIS's
    QgsProcessingFeedback without this module needing to know it exists.
    """
    job = start_area(aoi_geojson, task=task, server=server, **params)
    jid = job["id"]
    last = -1
    while True:
        if is_cancelled and is_cancelled():
            area_cancel(jid, server=server)
            raise ServerError("cancelled")
        st = area_status(jid, server=server)
        pct = st.get("percent") or 0
        if on_progress and pct != last:
            eta = st.get("eta_s")
            on_progress(pct, f"{pct:.0f}%" + (f", about {int(eta)}s left" if eta else ""))
            last = pct
        status = st.get("status")
        if status == "done":
            return area_result(jid, server=server), st
        if status in ("failed", "cancelled"):
            raise ServerError(st.get("message") or f"job {status}")
        time.sleep(poll)


# ── registering an image the server has never seen ────────────────
#
# Every model except land cover reads the server's own catalogue, so a raster
# that is only open in QGIS used to stop the run with "no ingested imagery
# covers that area". These send it through the data server's own upload - the
# same one the webapp's "Uploaded imagery" uses - which registers it in BOTH of
# the server's catalogues (the map's and the models'), so it is on the webapp's
# map afterwards too, and a second run reuses it instead of sending it again.

def upload_config(server=DEFAULT_SERVER, timeout=15):
    """Does this server take uploads? {"enabled", "chunk_mb", "max_gb", "free_gb"}."""
    return _request(server, "/upload/config", timeout=timeout)


def register_raster(path, token, kind, district, captured, label,
                    server=DEFAULT_SERVER, on_progress=None, is_cancelled=None,
                    poll=4.0, wait_s=6 * 3600):
    """Upload one GeoTIFF and wait until the models can run on it.

    Returns the model server's imagery id. The upload goes in pieces at the
    server's own byte offsets, so a dropped connection resumes; the same file
    sent again (same name, size and details) is answered at once from the
    server's record instead of being sent twice.

    on_progress(percent, message) and is_cancelled() as in run_area.
    """
    size = os.path.getsize(path)
    hdr = {"X-Upload-Token": token or "", "Content-Type": "application/json"}
    body = {"file_name": os.path.basename(path), "size": size, "kind": kind,
            "district": district, "captured": str(captured), "label": label}
    st = _request(server, "/upload/start", data=json.dumps(body).encode(),
                  method="POST", timeout=60, headers=hdr)
    name = st["name"]
    if st.get("status") == "uploading":
        off = int(st.get("bytes") or 0)
        step = int(st.get("chunk_mb") or 32) << 20
        put_hdr = {"X-Upload-Token": token or "",
                   "Content-Type": "application/octet-stream"}
        with open(path, "rb") as fh:
            while off < size:
                if is_cancelled and is_cancelled():
                    raise ServerError("cancelled")
                fh.seek(off)
                r = _request(server, "/upload/%s?offset=%d" % (urllib.parse.quote(name), off),
                             data=fh.read(step), method="PUT", timeout=600, headers=put_hdr)
                off = int(r.get("resume_from", r.get("bytes", off)))
                if on_progress:
                    on_progress(100.0 * off / size,
                                "sending the image: %.0f of %.0f MB" % (off / 1e6, size / 1e6))
        st = _request(server, "/upload/%s/finish" % urllib.parse.quote(name),
                      data=b"", method="POST", timeout=300, headers=hdr)
    t0 = time.time()
    while st.get("status") not in ("ready", "failed"):
        if is_cancelled and is_cancelled():
            raise ServerError("cancelled")
        if time.time() - t0 > wait_s:
            raise ServerError("the server did not finish registering the image")
        if on_progress:
            on_progress(100.0, "registering on the server: %s"
                        % (st.get("note") or st.get("status") or "…"))
        time.sleep(poll)
        st = _request(server, "/upload/%s" % urllib.parse.quote(name), timeout=60)
    if st.get("status") == "failed":
        raise ServerError("the server could not register the image: %s"
                          % (st.get("why") or "no reason given"))
    gid = st.get("gpu_id")
    if not gid:
        raise ServerError("the image is on the map but the models have no id for it")
    return gid


# ── 3D city model package ──────────────────────────────────────────────────
def export3d_start(jid, server=DEFAULT_SERVER, timeout=60):
    """Ask the server to pack a finished 3D city model run for QGIS (or say it
    is packed already). {"state": building|uploading|ready|failed, ...}"""
    return _request(server, f"/area/{jid}/export3d", data=b"", method="POST", timeout=timeout)


def export3d_state(jid, server=DEFAULT_SERVER, timeout=60):
    """{"state", "bytes", and "url" - a Cloudflare download link - when there}"""
    return _request(server, f"/area/{jid}/export3d", timeout=timeout)


def download(url, dest, on_progress=None, is_cancelled=None, timeout=TIMEOUT,
             chunk=4 << 20):
    """Stream `url` to `dest` (through dest + ".part"). on_progress(done, total)."""
    part = dest + ".part"
    req = urllib.request.Request(url, headers={"Accept-Encoding": "identity"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(part, "wb") as fh:
            total = int(resp.headers.get("content-length") or 0)
            done = 0
            while True:
                if is_cancelled and is_cancelled():
                    raise ServerError("cancelled")
                b = resp.read(chunk)
                if not b:
                    break
                fh.write(b)
                done += len(b)
                if on_progress:
                    on_progress(done, total)
        if total and done != total:
            raise ServerError("the download stopped at %d of %d bytes" % (done, total))
        os.replace(part, dest)
        return dest
    except urllib.error.HTTPError as e:
        raise ServerError(f"{e.code} downloading the package") from None
    except urllib.error.URLError as e:
        raise ServerError(f"cannot download the package: {e.reason}") from None
    finally:
        if os.path.exists(part):
            try:
                os.remove(part)
            except OSError:
                pass


def safe_unzip(zip_path, out_dir):
    """Unpack, refusing any member that would land outside `out_dir`."""
    import zipfile
    root = os.path.realpath(out_dir)
    with zipfile.ZipFile(zip_path) as z:
        for m in z.infolist():
            target = os.path.realpath(os.path.join(root, m.filename))
            if target != root and not target.startswith(root + os.sep):
                raise ServerError("the package holds an unsafe path: %s" % m.filename)
        z.extractall(root)
    return out_dir
