"""Building change v3: each building looked up in the other year.

The method of the `ongole_building_change_v3` package (the colleague's v3):
every building is found once as a rectangle, then searched for in the other
year's image with its OWN shift - so camera lean and misregistration are
handled building by building rather than by one shift for the whole area -
and a fitted evidence score decides "there or not". What it cannot decide
is reported as `not_assessed` ("check by eye"), never as a change.

Measured on the hand-labelled Ongole squares (F1, overlap >= 0.3 / >= 0.5):
2026 detection 0.738 / 0.542 - the best of anything measured here; 2017
0.657 / 0.327 against our satellite v2's 0.670 / 0.508.

Where the package lives is configuration (`SP_BCV3_HOME`, a folder holding
core/, hisup/, configs/, weights/ and images/), never a path in this repo.
Its own two images are the ones its weights were trained on, and they cover
the same Ongole ground as this server's 2017 and 2026 imagery, so for that
pair they are used in place of the server's copies - the 2026 one the
website shows is a brighter rendition the package warns against.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
HOME = os.environ.get("SP_BCV3_HOME", "").rstrip("/")
IMG17 = os.path.join(HOME, "images", "sat_data_2017_jpg.tif") if HOME else ""
IMG26 = os.path.join(HOME, "images", "sat_data_2026_jpg.tif") if HOME else ""

# The package's class names, onto this server's change types.
LEGACY = dict(new="NEW_CONSTRUCTION", demolished="DEMOLISHED", expanded="EXPANDED",
              reduced="REDUCED", redeveloped="REDEVELOPED", persistent="PERSISTENT",
              not_assessed="NOT_ASSESSED")


def available():
    """-> (ok, why)."""
    if not HOME:
        return False, "building change v3 is not configured on this server"
    for p in (os.path.join(HOME, "core", "run_change.py"),
              os.path.join(HOME, "weights", "hisup_ongole_satellite_v3.pth")):
        if not os.path.exists(p):
            return False, "building change v3 is incomplete on this server (%s missing)" % os.path.basename(p)
    return True, ""


def _covers(path, aoi_feature):
    """Does the raster at `path` cover the drawn area?"""
    try:
        import geopandas as gpd
        import rasterio
        from shapely.geometry import box, shape
        g = aoi_feature.get("geometry", aoi_feature) if isinstance(aoi_feature, dict) else None
        if g is None:
            return False
        with rasterio.open(path) as ds:
            a = gpd.GeoSeries([shape(g)], crs=4326).to_crs(ds.crs).iloc[0]
            return box(*ds.bounds).contains(a)
    except Exception:
        return False


def pick_images(t1, t2, aoi):
    """The package's own images where they are the same ground and dates;
    the server's otherwise. -> (img_2017, img_2026, note)."""
    y1 = str(t1.get("captured") or "")[:4]
    y2 = str(t2.get("captured") or "")[:4]
    if (y1, y2) == ("2017", "2026") and os.path.exists(IMG17) and os.path.exists(IMG26) \
            and _covers(IMG17, aoi) and _covers(IMG26, aoi):
        return IMG17, IMG26, "the package's own 2017 and 2026 images (what its weights were trained on)"
    return t1["cog_path"], t2["cog_path"], "this server's imagery"


def run(t1, t2, aoi, out_dir, progress=lambda f: None, cancelled=lambda: False):
    """Run the package in its own process. -> (GeoDataFrame or None, stats).

    None means cancelled. The GeoDataFrame is in the 2026 image's UTM CRS,
    with this server's change_type names and the package's own note.
    """
    import geopandas as gpd
    img17, img26, img_note = pick_images(t1, t2, aoi)
    work = os.path.join(str(out_dir), "v3")
    os.makedirs(work, exist_ok=True)
    aoi_path = os.path.join(work, "aoi.json")
    json.dump(aoi, open(aoi_path, "w"))
    out = os.path.join(work, "changes.gpkg")
    stp = os.path.join(work, "stats.json")
    for p in (out, stp):
        if os.path.exists(p):
            os.remove(p)
    log = open(os.path.join(work, "run.log"), "a")
    p = subprocess.Popen([sys.executable, "-I", os.path.join(HERE, "bldgchange_v3_runner.py"),
                          HOME, img17, img26, aoi_path, out, stp],
                         stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1,
                         start_new_session=True)
    t0 = time.time()
    try:
        for line in p.stdout:
            if cancelled():
                os.killpg(os.getpgid(p.pid), signal.SIGTERM)
                return None, {}
            if line.startswith("PROGRESS"):
                try:
                    progress(float(line.split()[1]))
                except (IndexError, ValueError):
                    pass
            log.write(line)
        p.wait()
    finally:
        if p.poll() is None:
            os.killpg(os.getpgid(p.pid), signal.SIGTERM)
    if p.returncode != 0:
        log.flush()
        tail = open(os.path.join(work, "run.log"), errors="replace").read()[-600:]
        raise RuntimeError("building change v3 failed: " + tail.strip().splitlines()[-1] if tail.strip() else "building change v3 failed")
    st = json.load(open(stp)) if os.path.exists(stp) else {}
    st["images"] = img_note
    st["elapsed_s"] = round(time.time() - t0, 1)
    if not os.path.exists(out):
        return gpd.GeoDataFrame({"change_type": []}, geometry=[], crs="EPSG:32644"), st
    gdf = gpd.read_file(out, layer="changes")
    gdf["change_type"] = [LEGACY.get(c, "PERSISTENT") for c in gdf["change"]]
    gdf["area_sqm"] = gdf.geometry.area
    gdf["ndvi_t2"] = None
    gdf["v3_note"] = gdf["note"]
    return gdf, st
