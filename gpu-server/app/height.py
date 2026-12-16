"""Ask the other laptop how tall each detected building is.

The two machines stay independent on purpose. This one owns the imagery and
the HiSup weights; the other owns the DSM and DTM folders, which are far too
large to copy and would be stale the moment the survey is reflown. So neither
holds the other's data, and the only coupling is one HTTP call.

That means every path here has to survive the other laptop being off, which is
the normal state most of the time. A failed height lookup must never fail a
detection job: footprints without heights are still the product, heights are
an enrichment. So every entry point returns the footprints either way and says
plainly in `height_status` what happened.

Point this at the other machine with one variable:

    set HEIGHT_SERVER=http://192.168.1.42:8900

It is not required. With nothing set this looks the machine up on the tailnet,
because a variable only reaches the server when whoever started it remembered
to pass it, and a server restarted any other way then reports "not configured"
while the DSM laptop sits there answering on :8900. The address is discoverable,
so discover it rather than depend on being told.
"""
import json
import logging
import os
import re
import shutil
import subprocess
import time

from fastapi import APIRouter, Body, HTTPException, Query

log = logging.getLogger("height-client")

router = APIRouter(prefix="/height", tags=["height"])

_SET = os.environ.get("HEIGHT_SERVER", "").strip()

# "auto" means: look the address up instead of being told it. The DSM laptop's
# free Cloudflare tunnel gets a new hostname every restart, so a pasted URL
# goes stale within a day; the height server publishes its current address to
# the same R2 bucket the GPU server uses for its own, and this reads it back.
AUTO = _SET.lower() == "auto"
SERVER = "" if AUTO else _SET.rstrip("/")
API_KEY = os.environ.get("HEIGHT_API_KEY", "")

R2_KEY = "runtime/height_server.json"
DISCOVER_TTL = float(os.environ.get("HEIGHT_DISCOVER_TTL", "120"))
_found = {"url": None, "key": None, "at": 0.0, "why": "not looked up yet"}

# Sniffing the tailnet: the port the height server listens on, and where the
# Tailscale CLI lives. Cached separately from the R2 lookup because a failed
# sniff costs several connect timeouts and must not be repeated per chunk.
HEIGHT_PORT = int(os.environ.get("HEIGHT_PORT", "8900"))
SNIFF_TTL = float(os.environ.get("HEIGHT_SNIFF_TTL", "120"))
_TAILSCALE = [
    r"C:\Program Files\Tailscale\tailscale.exe",
    r"C:\Program Files (x86)\Tailscale\tailscale.exe",
    "/usr/bin/tailscale", "/usr/local/bin/tailscale",
    "/Applications/Tailscale.app/Contents/MacOS/Tailscale",
]
_sniffed = {"url": None, "at": 0.0, "why": "not looked for yet"}


def _tailnet_ips():
    """Online machines on this tailnet, as addresses. Never raises.

    The tailnet address is the one that keeps working when the two laptops are
    on different networks, which they usually are - one has spent most of its
    life on a phone hotspot, where a 192.168 address reaches nothing.
    """
    exe = shutil.which("tailscale") or next((t for t in _TAILSCALE if os.path.isfile(t)), None)
    if not exe:
        return []
    try:
        out = subprocess.run([exe, "status", "--json"], capture_output=True,
                             text=True, timeout=15)
        if out.returncode != 0:
            return []
        d = json.loads(out.stdout)
    except Exception:
        return []
    ips = []
    for v in (d.get("Peer") or {}).values():
        if not v.get("Online"):
            continue
        ips += [i for i in (v.get("TailscaleIPs") or []) if ":" not in i][:1]
    return ips


def sniff(force=False):
    """Find the DSM machine on the tailnet, or None. Never raises.

    Identity is checked, not assumed: something else answering on :8900 is not
    a height server, and measuring footprints against it would silently return
    wrong numbers. Only a reply naming itself "building-height" counts.
    """
    now = time.time()
    if not force and now - _sniffed["at"] < SNIFF_TTL:
        return _sniffed["url"]
    try:
        import requests
    except ImportError:
        _sniffed.update(url=None, at=now, why="requests is not installed")
        return None
    tried = 0
    for ip in ["127.0.0.1"] + _tailnet_ips():
        url = f"http://{ip}:{HEIGHT_PORT}"
        tried += 1
        try:
            r = requests.get(f"{url}/health", timeout=3)
            if r.ok and (r.json() or {}).get("service") == "building-height":
                _sniffed.update(url=url, at=now,
                                why=f"found on the tailnet at {ip}")
                log.info("height server found at %s", url)
                return url
        except Exception:
            continue
    _sniffed.update(url=None, at=now,
                    why=f"nothing answering as a height server on :{HEIGHT_PORT} "
                        f"({tried} address(es) tried, this machine and the tailnet)")
    return None

# The remote measures a few hundred footprints a second, but it reads windows
# off a spinning disk to do it. Chunking keeps any one request short enough to
# survive a flaky wifi link, and gives progress for a long run.
CHUNK = int(os.environ.get("HEIGHT_CHUNK", "2000"))
TIMEOUT = float(os.environ.get("HEIGHT_TIMEOUT", "180"))

# Properties the remote adds. Listed so a merge can be undone, and so the
# webapp and QGIS plugin have one place to read the schema from.
FIELDS = ("height_m", "mean_height_m", "max_height_m", "min_height_m",
          "floors", "floor_label", "ground_elev_m", "roof_elev_m",
          "height_source", "dtm_minus_ring_m", "n_pixels", "gsd_m",
          "roughness_m", "dsm_tile", "dtm_tile", "height_epoch", "quality")


def _headers(key):
    return {"X-API-Key": key} if key else {}


# ── which survey a height is measured against ───────────────────────
# Ongole has three elevation epochs and they are years apart, so "the height"
# is not a property of a building - it is a property of a building AND a date.
# The list is read from the server rather than written down here, so adding a
# fourth survey over there needs no release on this side.
EPOCH_TTL = float(os.environ.get("HEIGHT_EPOCH_TTL", "300"))

# How far a capture date may sit from a survey date before the survey stops
# describing it. Three years: Ongole's own epochs are 2017, 2022 and 2026, so
# anything wider would let a 2017 frame be measured against the 2022 drone
# flight, and the city visibly changed in between.
EPOCH_YEAR_TOLERANCE = int(os.environ.get("HEIGHT_EPOCH_TOLERANCE", "3"))
_epochs = {"list": [], "default": None, "at": 0.0, "why": "not looked up yet"}


def epochs(force=False):
    """-> list of epoch dicts from the DSM machine. [] when it is unreachable.

    Never raises: every caller treats an empty list as "epochs unknown" and
    falls back to the server's own default, which is what the single-epoch
    deployments already did.
    """
    now = time.time()
    if not force and _epochs["list"] and now - _epochs["at"] < EPOCH_TTL:
        return _epochs["list"]
    url, key = endpoint()
    if not url:
        _epochs.update(at=now, why="no height server to ask")
        return _epochs["list"]
    try:
        import requests
        r = requests.get(f"{url}/epochs", headers=_headers(key), timeout=8)
        r.raise_for_status()
        j = r.json()
    except Exception as e:
        # An older height server has no /epochs. That is not an error: it has
        # exactly one epoch, and omitting the parameter measures against it.
        _epochs.update(at=now, why=f"/epochs unavailable: {str(e)[:100]}")
        return _epochs["list"]
    got = [e for e in (j.get("epochs") or []) if e.get("key")]
    _epochs.update(list=got, default=j.get("default"), at=now,
                   why=f"{len(got)} epoch(s) from {url}")
    return got


def epoch_for(year=None, platform=None, require=False):
    """The epoch key best matching a capture year and platform, or None.

    Matching is nearest-year, and a platform match wins over a closer year:
    a 2026 satellite frame measured against the 2022 drone survey would return
    four-year-old heights under this year's label, which is the specific
    mistake this function exists to prevent. Where the nearest epoch is more
    than TOLERANCE years away, nothing is returned rather than something
    approximate.

    `require` makes an unreachable server an error instead of a shrug; a
    detection job wants the shrug, a height-change job wants the error.
    """
    avail = [e for e in epochs() if e.get("ready")]
    if not avail:
        if require:
            raise RuntimeError("the height server published no usable epoch (%s)"
                               % _epochs["why"])
        return None
    plat = (str(platform).strip().lower() if platform else None)
    if plat and plat.startswith("sat"):
        plat = "satellite"
    pool = [e for e in avail if plat and e.get("platform") == plat] or avail
    if year is None:
        # No date to match: only one candidate is safe to pick.
        return pool[0]["key"] if len(pool) == 1 else None
    dated = [e for e in pool if e.get("year")]
    if not dated:
        return pool[0]["key"] if len(pool) == 1 else None
    best = min(dated, key=lambda e: abs(int(e["year"]) - int(year)))
    if abs(int(best["year"]) - int(year)) > EPOCH_YEAR_TOLERANCE:
        if require:
            raise RuntimeError(
                "no elevation survey within %d years of %s; this server holds %s"
                % (EPOCH_YEAR_TOLERANCE, year,
                   ", ".join("%s (%s)" % (e["key"], e.get("year")) for e in avail)))
        return None
    return best["key"]



def _r2_env():
    """Environment plus the repo's env files, where the R2 credentials live."""
    out = dict(os.environ)
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(os.path.dirname(here))
    for p in (os.path.join(os.path.dirname(here), "config.env"),
              os.path.join(root, ".env.local"), os.path.join(root, ".env")):
        if not os.path.isfile(p):
            continue
        try:
            with open(p, encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    if "=" in line and not line.lstrip().startswith("#"):
                        k, v = line.split("=", 1)
                        out.setdefault(k.strip(), v.split(" #", 1)[0].strip())
        except Exception:
            pass
    return out


def discover(force=False):
    """The DSM laptop's published address and key, or (None, None).

    Cached for DISCOVER_TTL so a job of many chunks does not hit R2 per chunk.
    Never raises: the other laptop being off is the normal case.
    """
    now = time.time()
    if not force and _found["url"] and now - _found["at"] < DISCOVER_TTL:
        return _found["url"], _found["key"]

    e = _r2_env()
    acc = (e.get("R2_ACCOUNT_ID", "").replace("https://", "")
           .replace(".r2.cloudflarestorage.com", "").replace("/", "").strip())
    if not (acc and e.get("R2_ACCESS_KEY_ID") and e.get("R2_SECRET_ACCESS_KEY")
            and e.get("R2_BUCKET_NAME")):
        _found.update(url=None, key=None, at=now,
                      why="R2 is not configured here, so there is nowhere to "
                          "look up the address; set HEIGHT_SERVER to the URL "
                          "instead of 'auto'")
        return None, None
    try:
        import boto3
        s3 = boto3.client("s3", endpoint_url=f"https://{acc}.r2.cloudflarestorage.com",
                          aws_access_key_id=e["R2_ACCESS_KEY_ID"],
                          aws_secret_access_key=e["R2_SECRET_ACCESS_KEY"],
                          region_name="auto")
        body = s3.get_object(Bucket=e["R2_BUCKET_NAME"], Key=R2_KEY)["Body"].read()
        j = json.loads(body)
    except Exception as ex:
        _found.update(url=None, key=None, at=now,
                      why=f"could not read {R2_KEY}: {str(ex)[:120]}")
        return None, None

    if not j.get("online") or not j.get("url"):
        _found.update(url=None, key=None, at=now,
                      why="the DSM laptop published itself as offline")
        return None, None
    age = int(now - (j.get("updated") or 0))
    _found.update(url=str(j["url"]).rstrip("/"), key=j.get("api_key") or "",
                  at=now, why=f"discovered from R2, published {age}s ago")
    return _found["url"], _found["key"]


def endpoint(force=False):
    """-> (url, key). An explicit HEIGHT_SERVER always wins over discovery.

    Order: what we were told, then what R2 published, then what is actually
    answering on the tailnet. The last is the fallback that makes the feature
    survive a restart that forgot the variable.
    """
    if SERVER:
        return SERVER, API_KEY
    if AUTO:
        url, key = discover(force=force)
        if url:
            return url, (API_KEY or key)
    url = sniff(force=force)
    return (url, API_KEY) if url else (None, None)


def _mode(url):
    if SERVER:
        return "explicit"
    if AUTO and url and url == _found.get("url"):
        return "auto"
    return "found"


def probe(timeout=4.0):
    """Is the other laptop reachable, and what does it have? Never raises."""
    url, key = endpoint(force=True)
    if not url:
        return {"ok": False, "mode": "auto" if AUTO else "found",
                "reason": _found["why"] if AUTO else _sniffed["why"],
                "hint": "start the height server on the machine holding the "
                        "DSM (height-server\\start.bat). If it is already up, "
                        "it is not reachable from here - check Tailscale is "
                        "connected on both machines, or set HEIGHT_SERVER to "
                        "its address."}
    try:
        import requests
        r = requests.get(f"{url}/health", headers=_headers(key), timeout=timeout)
        r.raise_for_status()
        j = r.json()
        mode = _mode(url)
        return {"ok": j.get("status") == "ok", "server": url, "mode": mode,
                "discovery": _found["why"] if mode == "auto"
                else (_sniffed["why"] if mode == "found" else None), **j}
    except Exception as e:
        return {"ok": False, "server": url, "reason": str(e), "mode": _mode(url),
                "hint": "is start.bat or serve_global.py running on the DSM "
                        "laptop? If the URL above is a stale tunnel address, "
                        "restart it there so it republishes."}


def enrich(features, edge_buffer_m=None, timeout=None, epoch=None):
    """Attach height properties to GeoJSON features, in place of nothing.

    Returns (features, status). The features come back in the same order with
    the same geometry whatever happens, so a caller can use the result without
    checking status first; status is for reporting, not for branching.

    `epoch` names which elevation survey to measure against; omitted, the
    server measures against its own default, which is what every caller
    written before there was more than one survey expects.
    """
    if not features:
        return features, {"state": "empty", "n": 0}
    url, key = endpoint()
    if not url:
        return features, {"state": "not_configured",
                          "mode": "auto" if AUTO else "found",
                          "detail": _found["why"] if AUTO else _sniffed["why"]}

    try:
        import requests
    except ImportError:
        return features, {"state": "error", "detail": "requests is not installed"}

    params = {}
    if edge_buffer_m is not None:
        params["edge_buffer_m"] = edge_buffer_m
    if epoch:
        params["epoch"] = epoch

    done = 0        # came back from the DSM machine
    measured = 0    # came back WITH a height
    failed = 0      # the request itself did not come back
    summaries = []
    for start in range(0, len(features), CHUNK):
        chunk = features[start:start + CHUNK]
        body = {"type": "FeatureCollection",
                "features": [{"type": "Feature", "geometry": f.get("geometry"),
                              "properties": {}} for f in chunk]}
        try:
            r = requests.post(f"{url}/height", json=body, params=params,
                              headers=_headers(key),
                              timeout=timeout or TIMEOUT)
            r.raise_for_status()
            got = r.json()
        except Exception as e:
            log.warning("height chunk %d-%d failed: %s", start, start + len(chunk), e)
            failed += len(chunk)
            continue

        out = got.get("features") or []
        if len(out) != len(chunk):
            # Order is the only join key, so a length mismatch makes the whole
            # chunk unusable. Dropping it is correct; guessing an alignment is not.
            log.warning("height chunk returned %d for %d sent - skipped",
                        len(out), len(chunk))
            failed += len(chunk)
            continue
        for src, res in zip(chunk, out):
            p = res.get("properties") or {}
            src.setdefault("properties", {})
            for k in FIELDS:
                if k in p:
                    src["properties"][k] = p[k]
            done += 1
            # A footprint can come back from the DSM machine with no height:
            # it sits where the DSM has coverage but the DTM does not, or too
            # few clean pixels survived the edge buffer. That is a normal
            # answer, not a failure, but it is NOT a measurement - so count it
            # separately. Reporting it as measured is what made "5 measured"
            # sit above five blank height columns.
            if isinstance(p.get("height_m"), (int, float)):
                measured += 1
        if got.get("summary"):
            summaries.append(got["summary"])

    # "ok" now means every footprint got a height, not merely that every
    # request came back. A reply that measures three of five is partial, and
    # the caller should say so rather than show three heights under a tick.
    if measured and measured == len(features) and not failed:
        state = "ok"
    elif measured or done:
        state = "partial"
    else:
        state = "failed"
    status = {"state": state, "server": url,
              "epoch": epoch or _epochs.get("default"),
              "measured": measured,
              "not_measured": len(features) - measured,
              "returned": done, "unreachable": failed,
              "n": len(features)}
    if summaries:
        status["summary"] = _merge_summaries(summaries)
    return features, status


def _merge_summaries(parts):
    """Combine the per-chunk aggregates into one, weighting means by count."""
    n_in = sum(p.get("n_input") or 0 for p in parts)
    n_ok = sum(p.get("n_measured") or 0 for p in parts)
    floors, qual = {}, {}
    for p in parts:
        for k, v in (p.get("floors") or {}).items():
            floors[k] = floors.get(k, 0) + v
        for k, v in (p.get("quality") or {}).items():
            qual[k] = qual.get(k, 0) + v
    weighted = [(p["mean_height_m"], p["n_measured"]) for p in parts
                if p.get("mean_height_m") is not None and p.get("n_measured")]
    mean = (round(sum(h * n for h, n in weighted) / sum(n for _, n in weighted), 2)
            if weighted else None)
    maxes = [p["max_height_m"] for p in parts if p.get("max_height_m") is not None]
    return {"n_input": n_in, "n_measured": n_ok, "mean_height_m": mean,
            "max_height_m": max(maxes) if maxes else None,
            "floors": dict(sorted(floors.items())), "quality": qual}


# ── routes ──────────────────────────────────────────────────────────
@router.get("/health")
def health():
    """Whether the DSM laptop is reachable from here, and what it holds."""
    return probe()


@router.get("/epochs")
def epochs_route():
    """Which elevation surveys are available, for the webapp's epoch picker."""
    got = epochs(force=True)
    return {"epochs": got, "default": _epochs.get("default"),
            "discovery": _epochs["why"]}


@router.get("/epoch-for")
def epoch_for_route(year: int = Query(None), platform: str = Query(None),
                    imagery_id: str = Query(None)):
    """Which elevation survey matches a picture.

    Exists so the webapp and the job runner give the same answer. Before it,
    each had its own rule, and the webapp's was a hardcoded "drone imagery
    only" that stayed behind when the host gained a 2017 and a 2026 satellite
    surface - so a satellite run reported "no heights" while the server held
    a surface of exactly that vintage. One rule, asked over HTTP, cannot
    drift like that.
    """
    if imagery_id:
        try:
            import db
            import jobs
            img = db.get_imagery(imagery_id)
            if img:
                if year is None:
                    year = jobs._epoch_year(img)
                if not platform:
                    platform = img.get("kind")
        except Exception as e:                                   # noqa: BLE001
            return {"epoch": None, "reason": "could not read that imagery: %s" % e}
    got = [e for e in epochs(force=True) if e.get("ready")]
    if not got:
        return {"epoch": None, "epochs": [],
                "reason": "no elevation survey is being served (%s)" % _epochs["why"]}
    key = epoch_for(year=year, platform=platform)
    if not key:
        return {"epoch": None, "epochs": got,
                "reason": ("this host serves no elevation survey within %d years "
                           "of %s %s imagery; it holds %s"
                           % (EPOCH_YEAR_TOLERANCE, year or "that",
                              platform or "", ", ".join(
                                  "%s (%s)" % (e["key"], e.get("year")) for e in got)))}
    hit = next((e for e in got if e.get("key") == key), {})
    return {"epoch": key, "label": hit.get("label") or key,
            "year": hit.get("year"), "platform": hit.get("platform"),
            "gsd_m": hit.get("gsd_m"), "note": hit.get("note"),
            "epochs": got, "reason": ""}


@router.post("/enrich")
def enrich_route(
    payload: dict = Body(..., description="GeoJSON FeatureCollection of footprints"),
    edge_buffer_m: float = Query(None),
    epoch: str = Query(None, description="which elevation survey; see /height/epochs"),
):
    """Add heights to footprints the caller already has.

    Used by the QGIS plugin and the webapp on a layer that is already on screen,
    so nothing is re-detected.
    """
    feats = (payload or {}).get("features")
    if not isinstance(feats, list):
        raise HTTPException(400, "send a GeoJSON FeatureCollection")
    feats, status = enrich(feats, edge_buffer_m=edge_buffer_m, epoch=epoch)
    return {"type": "FeatureCollection", "features": feats, "height_status": status}


@router.post("/area/{jid}")
def enrich_area(jid: str, edge_buffer_m: float = Query(None),
                epoch: str = Query(None, description="which elevation survey; "
                                                     "default is the one matching "
                                                     "the imagery's capture year"),
                save: bool = Query(True, description="also write heights into "
                                                     "the job's GeoPackage")):
    """Add heights to a finished HiSup area job.

    This is the normal route: detect over an area on this machine, then measure
    what was found on the other. With save=true the heights are written back
    into the job's results.gpkg, so a later download or QGIS export carries
    them without needing the DSM laptop again.
    """
    import db
    from config import RESULTS

    row = db.get_job(jid)
    if not row:
        raise HTTPException(404, "no such job")
    j = dict(row)
    if j.get("status") != "done":
        raise HTTPException(409, f"job is {j.get('status')}, not done")

    # A height is only a measurement if it is measured against the right date.
    # This used to refuse satellite jobs outright, because the only elevation
    # on the DSM machine was the 2022 drone flight and measuring a 2017 or
    # 2026 footprint against it returns a number that reads as measured and is
    # not. The satellite nDSMs removed the reason for the refusal, not the
    # reason for the care: the epoch is now RESOLVED from the imagery's capture
    # year, and the job is still refused when nothing on the server covers it.
    # This route WRITES what it measures into the job's GeoPackage, which every
    # later download and QGIS export reads, so a wrong height here does not
    # stay on one screen.
    import buildings as B
    img = db.get_imagery(j.get("imagery_id"))
    irec = dict(img) if img else {}
    kind = irec.get("kind") or ""
    platform = B.variant_for(kind)
    if not epoch:
        year = None
        for field in ("captured", "name"):
            v = irec.get(field)
            if v:
                m = re.search(r"(19|20)\d{2}", str(v))
                if m:
                    year = int(m.group(0))
                    break
        try:
            epoch = epoch_for(year, platform, require=True)
        except RuntimeError as e:
            raise HTTPException(409, str(e))
        if not epoch:
            raise HTTPException(
                409, "no elevation survey on the DSM machine matches this "
                     f"imagery ({kind or 'unknown kind'}"
                     + (f", {year}" if year else ", no capture year readable")
                     + "). Available: "
                     + ", ".join("%s (%s, %s)" % (e["key"], e.get("year"),
                                                  e.get("platform"))
                                 for e in epochs())
                     + ". Pass ?epoch= to choose one yourself.")

    path = os.path.join(str(RESULTS), jid, "results.gpkg")
    if not os.path.exists(path):
        raise HTTPException(404, "that job has no result file")

    import geopandas as gpd
    import pyogrio

    layers = [str(x) for x in pyogrio.list_layers(path)[:, 0]]
    target = "buildings" if "buildings" in layers else layers[0]
    # Kept in its stored CRS: the heights are written back onto this frame, and
    # reprojecting the saved layer to 4326 as a side effect of measuring it
    # would quietly change what every earlier download returned.
    native = gpd.read_file(path, layer=target)
    if native.empty:
        return {"type": "FeatureCollection", "features": [],
                "height_status": {"state": "empty", "n": 0}}

    feats = json.loads(native.to_crs(4326).to_json())["features"]
    feats, status = enrich(feats, edge_buffer_m=edge_buffer_m, epoch=epoch)

    if save and status.get("measured"):
        try:
            for k in FIELDS:
                native[k] = [f["properties"].get(k) for f in feats]
            native.to_file(path, layer=target, driver="GPKG")
            status["saved_to"] = path
        except Exception as e:
            # The heights are already in the response; failing to persist them
            # is a nuisance, not a reason to lose the measurement.
            log.warning("could not write heights into %s: %s", path, e)
            status["save_error"] = str(e)

    return {"type": "FeatureCollection", "features": feats,
            "height_status": status, "layer": target}
