"""Recent runs that every browser shares, and publishing a run under its image.

Two things the webapp's "Recent runs" list needs from the serving host:

  * The LIST itself, shared. It used to live in one browser's localStorage, so
    two devices - or two people - each saw only their own runs. It is now one
    JSON document in the same R2 bucket the server registry lives in, so every
    host and every browser reads the same list. Without R2 it falls back to a
    file in the data folder, which still shares it between browsers.

  * PUBLISHING a run under the image it was run on, so it shows in that
    image's layer list like any other layer. The result is copied from the
    model server into the data folder under a file name the data server files
    correctly: the image's own name first (so it is shown under that image and
    no other), then a short tag that matches no serving rule, so each layer is
    named from its own layer name. Change runs are split one verdict per file,
    because the data server names a whole file from its file name.

Nothing here runs a model or alters a result: it moves finished output.
"""
import json
import os
import re
import tempfile
import threading
import time
import warnings
from pathlib import Path

RUNS_KEY = "runtime/recent_runs.json"
# No limit: every run is kept until it is deleted by hand.
RUNS_MAX = None
_lock = threading.Lock()

# What a stored run may carry, and how long each text field may be. The list
# is written by anyone who can reach the public address, so it is validated
# field by field rather than stored as sent.
_FIELDS = {"jobId": 40, "task": 40, "taskLabel": 80, "server": 200,
           "imageryId": 60, "imageryName": 120, "kind": 10, "publishedAs": 160,
           "status": 12, "why": 200}
_NUMS = ("count", "areaKm2", "when")


def _clean(run):
    if not isinstance(run, dict):
        return None
    jid = str(run.get("jobId") or "")
    if not re.fullmatch(r"[A-Za-z0-9_\-]{4,40}", jid):
        return None
    out = {}
    for k, n in _FIELDS.items():
        v = run.get(k)
        if v is not None:
            out[k] = str(v)[:n]
    for k in _NUMS:
        v = run.get(k)
        if isinstance(v, (int, float)) and v == v:
            out[k] = v
    aoi = run.get("aoi")
    if aoi is not None and len(json.dumps(aoi)) <= 200_000:
        out["aoi"] = aoi
    bbox = run.get("bbox")
    if isinstance(bbox, list) and len(bbox) == 4 and all(isinstance(x, (int, float)) for x in bbox):
        out["bbox"] = bbox
    out.setdefault("when", time.time() * 1000)
    return out


class Store:
    """The shared list: R2 when this host has credentials, else a local file."""

    def __init__(self, data_dir):
        self.local = Path(data_dir) / "_runs" / "recent_runs.json"
        self._r2 = None
        self.where = "local"
        try:
            import gpu_registry
            s3, bucket = gpu_registry.r2_client(dict(os.environ))
            if s3 is not None and bucket:
                self._r2, self.where = (s3, bucket), "r2"
        except Exception:                                     # noqa: BLE001
            pass

    def _read(self):
        try:
            if self._r2:
                s3, bucket = self._r2
                raw = s3.get_object(Bucket=bucket, Key=RUNS_KEY)["Body"].read()
            else:
                raw = self.local.read_bytes()
            rows = json.loads(raw)
            return rows if isinstance(rows, list) else []
        except Exception:                                     # noqa: BLE001
            return []

    def _write(self, rows):
        body = json.dumps(rows).encode()
        if self._r2:
            s3, bucket = self._r2
            s3.put_object(Bucket=bucket, Key=RUNS_KEY, Body=body,
                          ContentType="application/json")
        else:
            self.local.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.local.with_suffix(".tmp")
            tmp.write_bytes(body)
            os.replace(tmp, self.local)

    def list(self):
        return self._read()

    def add(self, run):
        run = _clean(run)
        if not run:
            raise ValueError("not a run")
        with _lock:
            rows = [r for r in self._read() if r.get("jobId") != run["jobId"]]
            rows.insert(0, run)
            rows.sort(key=lambda r: -(r.get("when") or 0))
            self._write(rows)
            return rows

    def update(self, jid, **fields):
        with _lock:
            rows = self._read()
            for r in rows:
                if r.get("jobId") == jid:
                    r.update({k: v for k, v in fields.items() if k in _FIELDS})
            self._write(rows)
            return rows

    def remove(self, jid):
        with _lock:
            rows = [r for r in self._read() if r.get("jobId") != jid]
            self._write(rows)
            return rows


# ── publishing a run under its image ─────────────────────────────

# Change runs: verdict -> published suffix the serving rules style. Anything
# not listed is published under a name no rule matches (see _safe).
CHANGE = {
    "waterchange": {"encroached": "water_encroachment", "gained": "water_gained",
                    "receded": "water_lost_receded", "lost_unclear": "water_lost_unclear"},
    "buildingchange": {"new": "new_buildings", "demolished": "removed_buildings"},
    "vegchange": {},
    "floorchange": {},
    "roadchange": "keep",
}
TAG = {"buildingchange": "bchg", "vegchange": "vegchg", "floorchange": "floorchg",
       "waterchange": "wchg", "roadchange": "rchg"}
# Single-image runs: a tag that matches no serving rule, so each layer is
# named from its own layer name - except land cover, whose tag names it as a
# land-use file so its building/road/water classes stay land-use classes.
SINGLE = {"hisup": "det", "roadnet": "rdx", "openplot": "opl", "water": "wtr", "parking": "prk",
          "landcover": "landuse", "pothole": "pth"}
RULE_WORDS = (r"build|bldg|footprint|structure|road|street|centre?line|carriageway|"
              r"lane|water|lake|tank|pond|canal|river|open|vacant|plot|barren|empty|"
              r"tree|canopy|vegetation|agricultur|crop|farm|bare|range|grass|scrub|"
              r"developed|built[_\- ]*up|impervious|damage|pothole|crack|depth|"
              r"encroach|waterlog|ponding|flood")


def _safe(tag, layer):
    s = re.sub(RULE_WORDS, "x", layer.lower())
    return "%s_%s" % (tag, re.sub(r"[^a-z0-9]+", "_", s).strip("_") or "result")


def _year(s):
    m = re.search(r"(?<!\d)(19[89]\d|20[0-4]\d)(?!\d)", str(s or ""))
    return m.group(1) if m else None


def host_image(model_img, data_images):
    """The data-server image a model run belongs under.

    The model server and the data server catalogue the same files under
    different names ("Ongole 2026 satellite" against ongole_2026_sat_aligned),
    so match on what both know: the year, the kind, and where it is.
    """
    want_year = _year(model_img.get("captured")) or _year(model_img.get("name"))
    want_kind = (model_img.get("kind") or "").lower()
    b = model_img.get("bounds")
    if isinstance(b, str):
        try:
            b = json.loads(b)
        except ValueError:
            b = None
    best, score = None, -1e9
    for im in data_images:
        y = _year(im.get("captured")) or _year(im.get("name"))
        s = 5.0 if y == want_year else -6.0
        if want_kind and (im.get("kind") or "").lower() == want_kind:
            s += 3.0
        ib = im.get("bounds")
        if b and ib and len(b) == 4 and len(ib) == 4:
            ix = max(0.0, min(b[2], ib[2]) - max(b[0], ib[0]))
            iy = max(0.0, min(b[3], ib[3]) - max(b[1], ib[1]))
            a = max(1e-12, (b[2] - b[0]) * (b[3] - b[1]))
            s += 3.0 * min(1.0, ix * iy / a)
        if s > score:
            best, score = im, s
    return best


def publish(gpkg_path, task, jid, host_name, out_dir, date=None):
    """Copy a run's GeoPackage into the data folder, filed under host_name.

    Returns the file names written. Existing files of the same run are
    replaced, never anything else.
    """
    import geopandas as gpd
    import pyogrio
    stem_host = re.sub(r"[^A-Za-z0-9]+", "_", host_name).strip("_")
    run = "run_" + re.sub(r"[^A-Za-z0-9]+", "", jid)
    out_dir = Path(out_dir)
    written = []

    def put(gdf, stem, layer):
        out = out_dir / (stem + ".gpkg")
        tmp = Path(str(out) + ".writing")
        tmp.unlink(missing_ok=True)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*extension.*")
            gdf.to_file(tmp, layer=layer, driver="GPKG")
        os.replace(tmp, out)
        written.append(out.name)

    layers = [str(x) for x in pyogrio.list_layers(gpkg_path)[:, 0]]
    if task in CHANGE:
        table = CHANGE[task]
        for ln in layers:
            g = gpd.read_file(gpkg_path, layer=ln)
            if not len(g):
                continue
            suffix = ln if table == "keep" else (table.get(ln) or _safe(TAG[task], ln))
            put(g, "%s_%s_%s" % (stem_host, run, suffix), suffix)
    else:
        tag = SINGLE.get(task, "res")
        if task == "waterquality":
            tag = "wq_" + re.sub(r"\D", "", str(date or ""))[:8].ljust(8, "0")
        stem = "%s_%s_%s" % (stem_host, run, tag)
        out = out_dir / (stem + ".gpkg")
        tmp = Path(str(out) + ".writing")
        tmp.unlink(missing_ok=True)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*extension.*")
            for ln in layers:
                g = gpd.read_file(gpkg_path, layer=ln)
                if len(g):
                    g.to_file(tmp, layer=ln, driver="GPKG",
                              mode="a" if tmp.exists() else "w")
        if tmp.exists():
            os.replace(tmp, out)
            written.append(out.name)
    return written


def unpublish(jid, out_dir):
    run = "run_" + re.sub(r"[^A-Za-z0-9]+", "", jid)
    gone = []
    for p in Path(out_dir).glob("*_%s_*.gpkg" % run):
        p.unlink()
        gone.append(p.name)
    return gone


def fetch_to_temp(url, timeout=600):
    import urllib.request
    fd, path = tempfile.mkstemp(suffix=".gpkg")
    os.close(fd)
    with urllib.request.urlopen(url, timeout=timeout) as r, open(path, "wb") as fh:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            fh.write(b)
    return path
