"""Get a raster that is only open in QGIS onto the model server.

The decisions here are pure and tested without QGIS (see test_without_qgis.py):
what kind of image it is, which district and year to file it under, and
whether Auto should reach for it at all. The one function that touches GDAL,
make_upload_copy, runs on the job's worker thread so QGIS does not freeze.
"""
import math
import os
import re
import time

# Up to this size the whole raster is sent once and reused by every later run
# (and by the webapp). Above it - a city-wide drone mosaic of tens of GB - only
# the drawn area plus a margin is sent, because sending the whole file would
# take hours for a run on a few blocks.
WHOLE_MAX_BYTES = 4 * 2**30
CLIP_MARGIN_M = 60.0
DRONE_MAX_GSD_M = 0.20


def infer_kind(gsd_m):
    """Drone at 20 cm or finer, satellite otherwise - the split every model
    already uses to choose its weights."""
    return "drone" if gsd_m and gsd_m <= DRONE_MAX_GSD_M else "satellite"


def infer_year(*texts, mtime=None):
    """The capture year written in the layer or file name, else the file's year."""
    for t in texts:
        for m in re.finditer(r"(?<!\d)(20\d\d|19\d\d)(?!\d)", str(t or "")):
            y = int(m.group(1))
            if 1990 <= y <= time.localtime().tm_year:
                return str(y)
    return str(time.localtime(mtime).tm_year if mtime else time.localtime().tm_year)


def _centre(b):
    return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)


def _km(a, b):
    lat = math.radians((a[1] + b[1]) / 2.0)
    dx = (a[0] - b[0]) * 111.32 * math.cos(lat)
    dy = (a[1] - b[1]) * 110.57
    return math.hypot(dx, dy)


def infer_district(bounds, server_rows, within_km=60.0):
    """File it with the nearest image the server already holds, if one is close.

    bounds: (west, south, east, north) in EPSG:4326. A district name cannot be
    worked out offline, and asking every run is a dialog nobody reads; the
    neighbour's district is right for every survey so far, and an image far
    from everything is filed as "other".
    """
    best, best_km = None, within_km
    c = _centre(bounds)
    for r in server_rows or []:
        b, d = r.get("bounds"), (r.get("district") or "").strip()
        if not b or not d:
            continue
        k = _km(c, _centre(b))
        if k < best_km:
            best, best_km = d, k
    return best or "other"


def overlaps(a, b):
    """Do two (west, south, east, north) boxes share any ground?"""
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def auto_pick(aoi_bounds, server_rows, qgis_rasters):
    """For "Auto": an open QGIS raster to register, or None to let the server choose.

    Only when nothing the server holds covers the area. If the server has an
    image there it is used, as before - sending a copy of an image the server
    already has would only fill its disk with duplicates.

    qgis_rasters: (layer_id, bounds_wgs84, gsd_m) tuples. Finest first wins.
    """
    for r in server_rows or []:
        b = r.get("bounds")
        if b and overlaps(aoi_bounds, b):
            return None
    under = [(g or 1e9, lid) for lid, b, g in qgis_rasters or [] if b and overlaps(aoi_bounds, b)]
    return min(under)[1] if under else None


def cache_key(server, path, clip=None):
    """What a registration is remembered under: the file as it is now (size
    and time, so an edited file is sent again) and the clip.

    Not the server address: the free tunnel takes a new one on every restart,
    and keying on it sent the same image again each time. Each id stored
    under a key is checked against the current server's list before use, so
    an id from another server is never trusted."""
    try:
        st = os.stat(path)
        stamp = "%d:%d" % (st.st_size, int(st.st_mtime))
    except OSError:
        stamp = "?"
    c = "" if not clip else ":" + ",".join("%.1f" % v for v in clip)
    return "%s|%s%s" % (os.path.abspath(path), stamp, c)


def known_id(ids_for_key, server_ids):
    """The first remembered id the server still lists, else None."""
    for g in ids_for_key or []:
        if g in server_ids:
            return g
    return None


def make_upload_copy(src, dst, clip=None, clip_srs=None):
    """A cloud-optimised copy the server can register as it is, in seconds.

    8-bit RGB goes as JPEG at quality 92 in 512 px blocks with overviews - the
    same as the Ongole drone mosaic: a 844 MB 3 cm drone image becomes 75 MB
    and keeps its full resolution. Anything else (16-bit satellite, one band)
    goes lossless and the server converts it as it does any upload.

    clip: (ulx, uly, lrx, lry) in clip_srs, to send only part of a huge file.
    """
    from osgeo import gdal
    gdal.UseExceptions()
    ds = gdal.Open(src)
    if ds is None:
        raise RuntimeError("GDAL cannot open %s" % src)
    if not ds.GetProjection():
        raise RuntimeError("the image has no coordinate system, so the server "
                           "cannot place it - load the georeferenced copy")
    rgb8 = ds.RasterCount >= 3 and ds.GetRasterBand(1).DataType == gdal.GDT_Byte
    ds = None
    common = {"bandList": [1, 2, 3] if rgb8 else None}
    if clip:
        common.update(projWin=list(clip), projWinSRS=clip_srs)
    common = {k: v for k, v in common.items() if v is not None}
    if gdal.GetDriverByName("COG") is not None:
        co = (["COMPRESS=JPEG", "QUALITY=92"] if rgb8 else ["COMPRESS=DEFLATE", "PREDICTOR=2"])
        co += ["BLOCKSIZE=512", "BIGTIFF=IF_SAFER", "OVERVIEW_RESAMPLING=AVERAGE", "NUM_THREADS=ALL_CPUS"]
        out = gdal.Translate(dst, src, format="COG", creationOptions=co, **common)
    else:                                   # GDAL older than 3.1: tiled GeoTIFF + overviews
        co = (["COMPRESS=JPEG", "JPEG_QUALITY=92", "PHOTOMETRIC=YCBCR"] if rgb8 else ["COMPRESS=DEFLATE"])
        co += ["TILED=YES", "BLOCKXSIZE=512", "BLOCKYSIZE=512", "BIGTIFF=IF_SAFER"]
        out = gdal.Translate(dst, src, format="GTiff", creationOptions=co, **common)
        if out is not None:
            out.BuildOverviews("AVERAGE", [2, 4, 8, 16, 32])
    if out is None:
        raise RuntimeError("GDAL could not write the upload copy")
    out = None
    return dst
