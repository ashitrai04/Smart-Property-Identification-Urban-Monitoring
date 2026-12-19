"""Sentinel-2 imagery on demand, from the Copernicus Data Space.

One job: hand it a bounding box, a date and an evalscript, get back a numpy
array. Everything about water quality lives in waterquality.py; this file
knows only how to authenticate and fetch.

Credentials come from the environment and nowhere else:

    SH_CLIENT_ID        the OAuth2 client id
    SH_CLIENT_SECRET    its secret

Both are read at call time, not at import, so rotating one is a restart and
not a redeploy. There is deliberately no default and no file fallback: this
repository is public, and a credential with a default is a credential that
ends up committed. If either is missing, every call here raises with the
variable named, which is a better failure than a 401 from a server the
operator has no reason to suspect.

The secret must never reach the browser. The webapp talks to this server and
this server talks to Copernicus; a client secret compiled into a Vite bundle
is readable by anyone who opens the site, whatever it is named.
"""
import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

TOKEN_URL = os.environ.get(
    "SH_TOKEN_URL",
    "https://identity.dataspace.copernicus.eu/auth/realms/CDSE"
    "/protocol/openid-connect/token")
PROCESS_URL = os.environ.get(
    "SH_PROCESS_URL", "https://sh.dataspace.copernicus.eu/api/v1/process")

# Sentinel-2 Level-2A: surface reflectance, which is what any index worth
# computing needs. L1C is top-of-atmosphere and its indices move with the
# haze, not with the water.
COLLECTION = os.environ.get("SH_COLLECTION", "sentinel-2-l2a")

_TOKEN = {"value": None, "expires": 0.0}
_LOCK = threading.Lock()


class SentinelUnavailable(RuntimeError):
    """Raised with a sentence an operator can act on."""


def configured():
    return bool(os.environ.get("SH_CLIENT_ID")
                and os.environ.get("SH_CLIENT_SECRET"))


def _credentials():
    cid = os.environ.get("SH_CLIENT_ID")
    sec = os.environ.get("SH_CLIENT_SECRET")
    missing = [n for n, v in (("SH_CLIENT_ID", cid),
                              ("SH_CLIENT_SECRET", sec)) if not v]
    if missing:
        raise SentinelUnavailable(
            "water quality needs Copernicus credentials: "
            + " and ".join(missing) + " is not set on this server. Put them "
            "in the node's own environment - never in a tracked file.")
    return cid, sec


def token(force=False):
    """A bearer token, cached until shortly before it expires.

    Copernicus issues short-lived tokens, and a water-quality run makes
    several requests; fetching one per request would triple the latency and
    the rate-limit cost for no benefit. Refreshed 60 s early so a request
    cannot start with a token that expires mid-flight.
    """
    with _LOCK:
        if not force and _TOKEN["value"] and time.time() < _TOKEN["expires"]:
            return _TOKEN["value"]
        cid, sec = _credentials()
        body = urllib.parse.urlencode({
            "grant_type": "client_credentials",
            "client_id": cid,
            "client_secret": sec,
        }).encode()
        req = urllib.request.Request(
            TOKEN_URL, data=body,
            headers={"Content-Type": "application/x-www-form-urlencoded"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                d = json.load(r)
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode()[:300]
            except Exception:
                pass
            # Deliberately does not echo the credentials back, not even
            # truncated: this message reaches a job row and a log file.
            raise SentinelUnavailable(
                f"Copernicus refused the credentials ({e.code}). Check "
                f"SH_CLIENT_ID and SH_CLIENT_SECRET on this node. {detail}")
        except Exception as e:
            raise SentinelUnavailable(f"could not reach Copernicus: {e}")
        _TOKEN["value"] = d["access_token"]
        _TOKEN["expires"] = time.time() + float(d.get("expires_in", 600)) - 60
        return _TOKEN["value"]


def process(evalscript, bbox, *, crs="EPSG:4326", start, end, width, height,
            n_bands, mosaicking="mostRecent", maxcc=None, timeout=120):
    """Run an evalscript over one bbox and date range; return float32 bands.

    bbox is (minx, miny, maxx, maxy) in `crs`. start and end are ISO dates.
    The evalscript must emit `n_bands` SAMPLE_TYPE.FLOAT32 bands, which is
    why the caller passes the count - a TIFF of unknown band count cannot be
    reshaped without guessing.

    Returns (array of shape (n_bands, height, width), metadata dict).
    """
    import numpy as np

    body = {
        "input": {
            "bounds": {
                "bbox": list(bbox),
                "properties": {"crs": _crs_uri(crs)},
            },
            "data": [{
                "type": COLLECTION,
                "dataFilter": {
                    "timeRange": {"from": f"{start}T00:00:00Z",
                                  "to": f"{end}T23:59:59Z"},
                    "mosaickingOrder": mosaicking,
                    **({"maxCloudCoverage": float(maxcc)}
                       if maxcc is not None else {}),
                },
            }],
        },
        "output": {
            "width": int(width),
            "height": int(height),
            "responses": [{"identifier": "default",
                           "format": {"type": "image/tiff"}}],
        },
        "evalscript": evalscript,
    }
    data = json.dumps(body).encode()

    last = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(
                PROCESS_URL, data=data,
                headers={"Authorization": f"Bearer {token(force=attempt > 0)}",
                         "Content-Type": "application/json",
                         "Accept": "image/tiff"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read()
            break
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode()[:400]
            except Exception:
                pass
            last = SentinelUnavailable(
                f"Copernicus returned {e.code} for this area and date. {detail}")
            # 401 is worth exactly one retry with a fresh token: a cached one
            # can expire between the check and the request. Anything else is
            # the request's own fault and retrying repeats it.
            if e.code != 401:
                raise last
        except Exception as e:
            last = SentinelUnavailable(f"could not reach Copernicus: {e}")
            if attempt == 2:
                raise last
            time.sleep(2)
    else:
        raise last or SentinelUnavailable("Copernicus request failed")

    import io as _io

    import rasterio
    with rasterio.open(_io.BytesIO(raw)) as src:
        arr = src.read().astype("float32")
        meta = {"count": src.count, "width": src.width, "height": src.height}
    if arr.shape[0] != n_bands:
        raise SentinelUnavailable(
            f"expected {n_bands} bands from the evalscript, got {arr.shape[0]}")
    return arr, meta


def _crs_uri(crs):
    c = str(crs).upper().replace("EPSG:", "")
    return f"http://www.opengis.net/def/crs/EPSG/0/{c}"


CATALOG_URL = os.environ.get(
    "SH_CATALOG_URL", "https://sh.dataspace.copernicus.eu/api/v1/catalog/1.0.0/search")


def search_dates(bbox, *, crs="EPSG:4326", start, end, maxcc=60, limit=100):
    """Which Sentinel-2 passes exist over this box, newest first.

    The date picker needs this. Offering a calendar and letting the operator
    pick a day with no overpass produces an empty raster and a run that
    failed for a reason nothing on the screen explains; Sentinel-2 revisits
    every few days, so most dates are empty.

    Uses the authenticated STAC catalogue rather than the open resto
    endpoint - resto's collection path answers 404 on this deployment, and
    a date list is worth having a token for. Cloud cover comes back per
    date because it decides whether a pass is usable at all.
    """
    body = {
        "bbox": [float(x) for x in bbox],
        "datetime": f"{start}T00:00:00Z/{end}T23:59:59Z",
        "collections": [COLLECTION],
        "limit": int(limit),
        "fields": {"include": ["id", "properties.datetime",
                               "properties.eo:cloud_cover"],
                   "exclude": []},
    }
    req = urllib.request.Request(
        CATALOG_URL, data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {token()}",
                 "Content-Type": "application/json",
                 # geo+json, not json: this endpoint answers 406 to a plain
                 # application/json Accept, which reads as a bad request and
                 # is really a content negotiation refusal.
                 "Accept": "application/geo+json"})
    try:
        with urllib.request.urlopen(req, timeout=45) as r:
            d = json.load(r)
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            detail = e.read().decode()[:300]
        except Exception:
            pass
        raise SentinelUnavailable(
            f"the Copernicus catalogue returned {e.code}. {detail}")
    except Exception as e:
        raise SentinelUnavailable(f"could not search Copernicus: {e}")

    # One entry per DATE, not per tile. An AOI on a tile boundary is covered
    # by two or three products from the same pass; listing them separately
    # would offer the operator the same day three times. The cloudiest tile
    # is the one that matters, because it is the one that may be over the
    # water, so the worst of them is kept rather than the best.
    best = {}
    for f in d.get("features") or []:
        p = (f or {}).get("properties") or {}
        day = str(p.get("datetime") or "")[:10]
        if not day:
            continue
        cc = p.get("eo:cloud_cover")
        cc = float(cc) if cc is not None else None
        if day not in best or (cc is not None
                               and (best[day] is None or cc > best[day])):
            best[day] = cc
    rows = [{"date": k, "cloud": round(v, 1) if v is not None else None}
            for k, v in best.items()]
    rows = [r for r in rows
            if r["cloud"] is None or r["cloud"] <= float(maxcc)]
    rows.sort(key=lambda r: r["date"], reverse=True)
    return rows
