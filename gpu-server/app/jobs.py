"""Batch jobs over whole orthomosaics: segment | fusion | pothole | refine (see refine.py).

The raster is walked in overlapping windows read straight from the COG (only the
blocks needed, optionally at a coarser target GSD), so a 50 GB file never has to
fit in memory. Each window's output is written immediately:
  * vectors  -> results/<job>/results.gpkg  (EPSG:4326, R-tree indexed)
  * classes  -> results/<job>/classes.tif   (uint8 class map, tiled, served as map tiles)
Only the centre of each window is kept (the overlap is context), so tiles join
without seams.
"""
import json
import math
import os
import re
import sys
import threading
import time
import traceback
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
import rasterio
import shapely
import shapely.ops          # `import shapely` alone does not bind .ops
from rasterio.enums import Resampling
from rasterio.features import geometry_mask, shapes
from rasterio.transform import Affine
from rasterio.windows import Window

import db
import gpu
from config import JOB_WINDOW, POTHOLE_WINDOW, RESULTS

OVERLAP = 128
SEG_LAYERS = {1: "buildings", 2: "roads", 3: "waterbodies", 4: "openareas"}
_stop = threading.Event()


# ── helpers ──────────────────────────────────────────────────────
def _grid(n, size, step):
    xs = list(range(0, max(n - size, 0) + 1, step))
    if xs[-1] + size < n:
        xs.append(max(n - size, 0))
    return xs


def _core_offsets(xs, size, overlap):
    """Where each window's keep-band starts, keyed by grid position.

    Windows overlap so a building sitting on a seam is seen whole by at least
    one of them, and only the centre band of each is kept, so the bands tile
    and nothing is counted twice.

    A fixed `overlap` band only tiles while the positions sit on the step
    lattice - and `_grid` deliberately shifts its LAST position back to the
    raster edge, off that lattice. There the fixed band reaches back under
    the previous window's band: on a 3400 px axis the two keep-bands are
    [2432, 3200) and [2504, 3400), overlapping by 696 px. At the 12.5 cm
    working grid that is 87 m of ground on the last row and column of every
    job, and every footprint whose centre lands in it is kept by both
    windows. Only the duplicate repair stood between that and a double
    count, which is why the count was wrong intermittently rather than
    always.

    So the start comes from where the previous band ended, which equals
    `overlap` on the lattice and widens to close the gap on the shifted one.
    """
    out, prev_end = {}, None
    for x in xs:
        out[x] = 0 if prev_end is None else max(overlap, prev_end - x)
        prev_end = x + size - overlap
    return out


def _read_rgb(src, win, out_w, out_h):
    """RGB uint8 + validity mask for a source window, resampled to out size."""
    idx = [1, 2, 3] if src.count >= 3 else [1, 1, 1]
    arr = src.read(idx, window=win, out_shape=(3, out_h, out_w), resampling=Resampling.average, boundless=True)
    msk = src.dataset_mask(window=win, out_shape=(out_h, out_w), resampling=Resampling.nearest, boundless=True) > 0
    if arr.dtype != np.uint8:
        a = arr.astype(np.float32)
        valid = a[:, msk] if msk.any() else a.reshape(3, -1)
        lo, hi = np.percentile(valid, 2), np.percentile(valid, 98)
        arr = np.clip((a - lo) * 255.0 / max(hi - lo, 1e-6), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr.transpose(1, 2, 0)), msk


class _Sink:
    """Appends GeoDataFrames to one GeoPackage, one layer per kind, in EPSG:4326."""

    def __init__(self, path, src_crs):
        self.path = str(path)
        self.crs = src_crs
        self.counts = {}
        self._cols = {}        # layer -> its field names, in the file's order

    #: Issued fields the data model declares as whole numbers. Listed so a
    #: layer written here keeps them whole: pandas promotes an int column to
    #: float the moment one row has no value, and a ward then reads as 36.0
    #: on the map and in the GeoJSON download while the handover says 36.
    #: Restricted to these names on purpose - a general "looks integral"
    #: rule would turn an area of 189.0 m2 into 189 and then break on the
    #: next appended batch.
    _INT_FIELDS = ("WARD_NO", "TFLOR")

    def add(self, layer, geoms, props):
        if not len(geoms):
            return
        gdf = gpd.GeoDataFrame(props, geometry=list(geoms), crs=self.crs).to_crs(4326)
        gdf = gdf[~gdf.geometry.is_empty]
        # Rings wound the way GeoJSON wants them: exterior counter-clockwise,
        # holes clockwise (RFC 7946). GeoPackage does not care, but everything
        # downstream of it is GeoJSON and Mapbox decides what is a hole from
        # the winding alone - so a road network written the other way round
        # came out with its blocks filled in and spurious wedges across the
        # open ground, because the renderer never saw a hole at all. The road
        # surface for one AOI measured 11,270 m2 on disk and painted 23,475.
        try:
            gdf["geometry"] = [
                shapely.ops.orient(g, 1.0)
                if g is not None and g.geom_type in ("Polygon", "MultiPolygon")
                else g for g in gdf.geometry]
        except Exception as e:                                   # noqa: BLE001
            print("[sink] ring orientation skipped: %s" % e, flush=True)
        # GeoPackage field names are case-insensitive. A layer carrying both
        # the issued LUSE_DET and a lowercase luse_det therefore cannot be
        # written at all - OGR refuses the second with "Error adding field
        # 'luse_det' to layer" and the whole job fails. The floor-change task
        # did exactly that, for six fields, and failed every time it ran.
        #
        # Collapse them here rather than in each task: keep the issued
        # spelling, and take its value from the other column wherever the
        # issued one is empty, so nothing is lost by collapsing.
        seen = {}
        for c in [c for c in gdf.columns if c != gdf.geometry.name]:
            k = str(c).lower()
            if k not in seen:
                seen[k] = c
                continue
            keep, drop = seen[k], c
            if str(drop).isupper() and not str(keep).isupper():
                keep, drop = drop, keep
            filled = [b if (a is None or a != a or a == "") else a
                      for a, b in zip(gdf[keep], gdf[drop])]
            gdf = gdf.drop(columns=[drop])
            gdf[keep] = filled
            seen[k] = keep
        for c in self._INT_FIELDS:
            if c not in gdf.columns:
                continue
            try:
                import pandas as _pd
                gdf[c] = _pd.array(
                    [None if v is None or v != v else int(v) for v in gdf[c]],
                    dtype="Int64")
            except (TypeError, ValueError):
                pass
        if not len(gdf):
            return
        # Appending matches fields BY POSITION, not by name (pyogrio: "the
        # data structure ... must exactly match"). A window whose features
        # lacked one key - no height measured there, say - therefore wrote
        # every later column one field to the left: LU_CODE holding the
        # land-use text, ULB_CODE holding a date. Measured on a 5 km run:
        # about 6,000 of 47,444 buildings. So every batch is lined up, by
        # name, with the layer's own columns; a column the layer does not
        # have yet means rewriting the layer with it, which keeps the rest of
        # the file.
        geom = gdf.geometry.name
        cols = [c for c in gdf.columns if c != geom]
        have = self._cols.get(layer)
        if have is None:
            mode = "w"
            self._cols[layer] = cols
        else:
            new = [c for c in cols if c not in have]
            for c in have:
                if c not in gdf.columns:
                    gdf[c] = None
            if new:
                old = gpd.read_file(self.path, layer=layer, engine="pyogrio")
                if old.geometry.name != geom:
                    old = old.rename_geometry(geom)
                for c in new:
                    old[c] = None
                order = have + new
                gdf = gpd.GeoDataFrame(_pd_concat([old[order + [geom]], gdf[order + [geom]]]),
                                       geometry=geom, crs=4326)
                for c in self._INT_FIELDS:
                    if c in gdf.columns:
                        try:
                            import pandas as _pd
                            gdf[c] = _pd.array([None if v is None or v != v else int(v)
                                                for v in gdf[c]], dtype="Int64")
                        except (TypeError, ValueError):
                            pass
                self._cols[layer] = order
                gdf.to_file(self.path, layer=layer, driver="GPKG", engine="pyogrio", mode="w")
                self.counts[layer] = len(gdf)
                return
            gdf = gdf[have + [geom]]
            mode = "a"
        gdf.to_file(self.path, layer=layer, driver="GPKG", engine="pyogrio", mode=mode)
        self.counts[layer] = self.counts.get(layer, 0) + len(gdf)


def _pd_concat(frames):
    import pandas as _pd
    return _pd.concat(frames, ignore_index=True)


def _pix_to_map(ring_xy, transform):
    """Window-pixel coords -> source CRS coords."""
    a = np.asarray(ring_xy, float)
    xs, ys = transform * (a[:, 0], a[:, 1])
    return np.column_stack([xs, ys])


def _keep_centre(geoms, transform, win_px, keep_px):
    """Keep shapes whose centroid falls in the window's non-overlap centre."""
    x0, y0, x1, y1 = keep_px
    inv = ~transform
    keep = []
    for g in geoms:
        c = g.centroid
        px, py = inv * (c.x, c.y)
        keep.append(x0 <= px < x1 and y0 <= py < y1)
    return np.array(keep, bool)


# ── task: segment / fusion ───────────────────────────────────────
# ── shared GPU: wait out other users instead of failing ─────────
GPU_WAIT_S = int(os.environ.get("SP_GPU_WAIT_S", str(6 * 3600)))   # give up after this much waiting


def _on_gpu(jid, fn):
    """Run fn() under the GPU lock. Other people's programs on this shared A100 can take
    all its memory for a while; then wait (job message says so) and try again, instead
    of failing a job that is hours in."""
    waited, pause = 0, 20
    while True:
        try:
            with gpu.GPU_LOCK:
                out = fn()
            if waited:
                db.update_job(jid, message=None)
            return out
        except Exception as e:
            if not gpu.is_oom(e) or waited >= GPU_WAIT_S:
                raise
        gpu.release()
        info = gpu.device_info()
        db.update_job(jid, message=f"waiting for GPU memory — other users have it ({info.get('free_gb', '?')} GB free); "
                                   f"retrying, waited {waited // 60} min")
        print(f"[job {jid}] GPU full — waiting {pause}s", flush=True)
        if _cancelled(jid):
            raise RuntimeError("cancelled")
        time.sleep(pause)
        waited += pause
        pause = min(pause * 2, 120)


def _run_segmentation(job, img, out_dir, fusion=False):
    import inference as seg
    from main import MODEL_   # the same lazily-loaded SegFormer the API uses

    params = job.get("params") or {}
    with rasterio.open(img["cog_path"]) as src:
        native = abs(src.transform.a)
        target = float(params.get("target_gsd_m") or 0) or None
        # GSD in CRS units; for metre CRSs the param is metres.
        scale = (target / native) if (target and src.crs.is_projected and target > native) else 1.0
        W, H = int(src.width / scale), int(src.height / scale)
        T = src.transform * Affine.scale(scale)                 # target-grid transform
        win = min(JOB_WINDOW, seg.MAX_DIM)
        step = win - 2 * OVERLAP

        prof = dict(driver="GTiff", width=W, height=H, count=1, dtype="uint8", crs=src.crs, transform=T,
                    tiled=True, blockxsize=512, blockysize=512, compress="deflate", nodata=0, BIGTIFF="IF_SAFER")
        sink = _Sink(out_dir / "results.gpkg", src.crs)
        totals = {v: 0 for v in SEG_LAYERS.values()}
        px_area = abs(T.a * T.e) if src.crs.is_projected else None
        # An area job passes the drawn polygon; a whole-mosaic job passes none
        # and gets every window, exactly as before.
        aoi = _aoi_in_crs(params.get("aoi"), src.crs)
        cells = _aoi_cells(aoi, T, W, H, win, step)
        if not cells:
            raise ValueError("the drawn area does not overlap this imagery")
        # Built from the FULL grid, not the AOI-filtered cells: the bands have
        # to tile the raster the same way whichever part of it was asked for.
        xcore = _core_offsets(_grid(W, win, step), win, OVERLAP)
        ycore = _core_offsets(_grid(H, win, step), win, OVERLAP)
        n, done = len(cells), 0
        # Read once, before the first window, and handed to every one. A
        # whole-mosaic run passes no polygon, in which case there is nothing
        # to bound the survey read by and the place fields stay empty rather
        # than loading 48,968 records per window.
        survey_ctx, _est, roads_ctx = _use_context(
            aoi, src.crs, need=("survey", "roads")) if aoi is not None \
            else (None, None, None)
        seg_date = img.get("captured")
        placed = 0

        with rasterio.open(out_dir / "classes.tif", "w", **prof) as dst:
            for (x, y, w, h) in cells:
                if _cancelled(job["id"]):
                    return None
                src_win = Window(x * scale, y * scale, w * scale, h * scale)
                rgb, valid = _read_rgb(src, src_win, w, h)
                done += 1
                if valid.mean() < 0.02:
                    _progress(job["id"], done / n)
                    continue
                def _seg():
                    p, cf = seg.segment(MODEL_(), rgb, with_confidence=True)
                    p = p.astype(np.uint8)
                    if fusion:
                        import fusion as fu
                        return p, fu.fuse(rgb, p), cf
                    return p, None, cf
                pred, fz, conf_px = _on_gpu(job["id"], _seg)
                pred[~valid] = 0
                # centre region (overlap trimmed, except at raster edges).
                # Same tiling as the building runner: the shifted last window
                # needs a wider trim or its band overlaps its neighbour's,
                # which doubles the SAM instances drawn from that ground.
                cx0 = 0 if x == 0 else xcore.get(x, OVERLAP)
                cy0 = 0 if y == 0 else ycore.get(y, OVERLAP)
                cx1 = w if x + w >= W else w - OVERLAP
                cy1 = h if y + h >= H else h - OVERLAP
                centre = pred[cy0:cy1, cx0:cx1]
                centre_conf = conf_px[cy0:cy1, cx0:cx1]
                dst.write(centre, 1, window=Window(x + cx0, y + cy0, cx1 - cx0, cy1 - cy0))
                wt = T * Affine.translation(x, y)          # window-pixel -> CRS

                if fusion and fz is not None:
                    # SAM instances: one polygon per building
                    # fusion works on a copy capped at FUSE_MAX_DIM: rescale to window pixels
                    fs = w / float(fz["working_size"]["width"])
                    geoms = []
                    for f in fz["buildings_geojson"]["features"]:
                        ring = np.asarray(f["geometry"]["coordinates"][0], float) * fs
                        if len(ring) >= 4:
                            geoms.append(shapely.Polygon(_pix_to_map(ring, wt)))
                    if geoms:
                        k = _keep_centre(geoms, wt, (w, h), (cx0, cy0, cx1, cy1))
                        geoms = [g for g, kk in zip(geoms, k) if kk]
                        geoms = _clip_aoi(geoms, aoi, whole=True)
                        props = [{"area_m2": round(g.area, 2) if px_area else None} for g in geoms]
                        for pr, c in zip(props, _feature_confidence(
                                geoms, conf_px, wt)):
                            pr["confidence"] = c
                        _place_attrs(geoms, src.crs, survey_ctx, roads_ctx,
                                     props, source_date=seg_date)
                        sink.add("buildings", geoms, props)
                        totals["buildings"] += len(geoms)
                        _live_geoms(out_dir, geoms, src.crs, "buildings", done)
                    layers = {2: "roads", 3: "waterbodies", 4: "openareas"}
                else:
                    layers = SEG_LAYERS

                # polygonise the kept centre, class by class
                ct = wt * Affine.translation(cx0, cy0)
                for cls, name in layers.items():
                    m = (centre == cls).astype(np.uint8)
                    if m.sum() < 16:
                        continue
                    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
                    geoms = [shapely.geometry.shape(g) for g, v in shapes(m, mask=m.astype(bool), transform=ct) if v == 1]
                    geoms = [g.simplify(abs(T.a) * 0.75) for g in geoms if g.area > 16 * abs(T.a * T.e)]
                    geoms = _clip_aoi(geoms, aoi)
                    if geoms:
                        props = [{"area_m2": round(g.area, 2) if px_area else None}
                                 for g in geoms]
                        for pr, c in zip(props, _feature_confidence(
                                geoms, centre_conf, ct)):
                            pr["confidence"] = c
                        placed += _place_attrs(geoms, src.crs, survey_ctx,
                                               roads_ctx, props,
                                               source_date=seg_date)
                        sink.add(name, geoms, props)
                        totals[name] += len(geoms)
                        _live_geoms(out_dir, geoms, src.crs, name, done,
                                    simplify_m=abs(T.a))
                _progress(job["id"], done / n)
    return {"layers": sink.counts,
            "stats": {"features": totals, "grid": [W, H], "gsd": abs(T.a),
                      "placed": placed,
                      "place_note": ("Every polygon carries the ULB, ward, "
                                     "locality and road of the surveyed "
                                     "buildings around it, the date of the "
                                     "imagery, and the model's own averaged "
                                     "probability for the class it was "
                                     "given.")}}


# The suite's two size rules, in square metres rather than in pixels.
#
# They exist as pixel counts inside the extractor because that is how the
# change suite was written, at one fixed resolution. A drone ortho is 2.4
# times finer, so the same pixel count means a sixth of the ground, and the
# numbers have to be stated as area and converted per run.
#
# 2,250 m2 is what the suite's 25,000 px ceiling comes to at 30 cm, so
# satellite behaviour is unchanged. It is a ceiling on ONE building, and it
# is there to stop a single mask swallowing a whole block; the largest
# footprint in the department's survey of 48,968 buildings is well under it.
SUITE_MAX_M2 = float(os.environ.get("SUITE_MAX_BUILDING_M2", "2250"))
# And 405 m2 is the suite's 4,500 px at 30 cm: above this a mask is treated
# as a courtyard or a terrace rather than one house, and ranked behind the
# smaller candidates so that an individual house wins the overlap test
# against the block it sits in. That ranking is the whole mechanism for
# pulling single buildings out of a cluster.
SUITE_BIG_M2 = float(os.environ.get("SUITE_BIG_BUILDING_M2", "405"))


def _suite_transform(spec):
    """Normalise a tile the way THIS checkpoint was trained to expect.

    The extractor builds its own transform from whichever HiSup config was
    merged last, which is right when there is one checkpoint and wrong now
    that the drone and satellite models want different input statistics.
    Those statistics already live on the variant, measured; this hands them
    over rather than letting a global decide.
    """
    import torch as _t

    mean, std = spec["mean"], spec["std"]

    def _tf(arr):
        t = _t.from_numpy(np.ascontiguousarray(
            np.asarray(arr, dtype=np.float32).transpose(2, 0, 1)))
        return (t - mean) / std

    return _tf


# ── task: hisup (building footprints over an area) ───────────────
def _aoi_in_crs(aoi, crs):
    """The drawn polygon (EPSG:4326 GeoJSON) in the raster's own CRS."""
    if not aoi:
        return None
    g = shapely.geometry.shape(aoi["geometry"] if "geometry" in aoi else aoi)
    if not g.is_valid:
        g = g.buffer(0)
    s = gpd.GeoSeries([g], crs=4326).to_crs(crs)
    return s.iloc[0]


def _emit_live(out_dir, geoms, raws, src_crs, window, props=None, live=None):
    """Append this window's buildings to the job's live feed.

    A line of JSON per building, appended and flushed as each window finishes,
    so the map can draw results while the job is still running instead of
    waiting minutes for a single GeoPackage. Append-only and line-delimited on
    purpose: a reader can take the whole lines it finds and come back for the
    rest, with no locking and no risk of reading a half-written GeoPackage.

    Both outlines go out together - what the detector found and what the
    regularizer made of it - because those are the two stages worth watching.

    `live` redirects the feed, and is how a building-change run shows its
    work. That run delineates each epoch by calling this task, so each epoch
    writes its own feed under its own directory - which no one reads, the map
    following the change job. Pointed at the change job's feed instead, and
    marked provisional, the same footprints become the preview of the epoch
    being read. They are a preview and not a result because a change run's
    result is the verdict, not either epoch's footprints: see livefeed.py.
    """
    kind = (live or {}).get("kind", "final")
    feed = (live or {}).get("dir") or out_dir
    if kind == "preview":
        import livefeed
        livefeed.preview_from_geoms(
            feed, geoms, src_crs, layer=(live or {}).get("layer", "buildings"),
            window=window, group=(live or {}).get("group", "main"))
        return
    try:
        gs = gpd.GeoSeries(list(geoms) + list(raws), crs=src_crs).to_crs(4326)
        half = len(geoms)
        with open(feed / "live.jsonl", "a", encoding="utf-8") as fh:
            for i in range(half):
                reg_ll = [[round(x, 7), round(y, 7)] for x, y in gs.iloc[i].exterior.coords]
                raw_ll = [[round(x, 7), round(y, 7)] for x, y in gs.iloc[half + i].exterior.coords]
                rec = {"kind": "final", "layer": "buildings", "group": "main",
                       "w": window, "reg": reg_ll, "raw": raw_ll,
                       "area_m2": round(geoms[i].area, 2)}
                # Whatever the window worked out about this building travels
                # with it. The saved GeoPackage is not fetched for a task that
                # streams, so anything missing here never reaches the map.
                #
                # The issued field names go out as issued. The panel shows
                # them to an operator who will also see them in the handover
                # file, and two spellings for one attribute is how a reviewer
                # ends up asking which of them is authoritative.
                if props:
                    for k in ("lu_class", "lu_source", "record_match",
                              "matched_bld_id", "area_m2_recorded",
                              "area_delta_m2", "height_m", "measurement_quality",
                              "BLD_ID", "PCL_ID", "LU_CODE", "LUSE_DET",
                              "WARD_ID", "WARD_NO", "ROAD_NAME", "LOCALITY",
                              "OLD_H_NO", "TFLOR"):
                        v = props[i].get(k)
                        if v is not None:
                            rec[k] = v
                fh.write(json.dumps(rec) + "\n")
            fh.flush()
    except Exception as e:
        # The live feed is a view of the job, never the job itself.
        print(f"[hisup-job] live feed skipped: {e}", flush=True)


def _clip_aoi(geoms, aoi, whole=False):
    """Trim results to the drawn polygon.

    `whole` keeps a shape entire when its centre is inside, which is what a
    building wants - half a house on the boundary is not a useful footprint.
    Area classes like roads and water are cut at the boundary instead, since
    the operator asked about the area, not about the features that touch it.
    """
    if aoi is None or not geoms:
        return list(geoms)
    if whole:
        return [g for g in geoms if aoi.contains(g.centroid)]
    out = []
    for g in geoms:
        if not aoi.intersects(g):
            continue
        c = g if aoi.contains(g) else g.intersection(aoi)
        if c.is_empty:
            continue
        for part in (c.geoms if hasattr(c, "geoms") else [c]):
            if getattr(part, "geom_type", "") == "Polygon" and not part.is_empty:
                out.append(part)
    return out


def _aoi_cells(aoi, T, W, H, win, step):
    """The windows of a target grid that actually touch the drawn polygon.

    An AOI is usually a small part of a city-sized mosaic, so the grid is first
    clipped to the polygon's pixel bounding box and only then tested window by
    window. Walking the whole raster to discard almost all of it would dominate
    the runtime of every area job.
    """
    inv = ~T
    if aoi is None:
        xs, ys = _grid(W, win, step), _grid(H, win, step)
    else:
        bx0, by0, bx1, by1 = aoi.bounds
        cols, rows = [], []
        for mx, my in ((bx0, by0), (bx1, by0), (bx0, by1), (bx1, by1)):
            c, r = inv * (mx, my)
            cols.append(c); rows.append(r)
        x_lo = max(0, int(min(cols)) - win); x_hi = min(W, int(max(cols)) + win)
        y_lo = max(0, int(min(rows)) - win); y_hi = min(H, int(max(rows)) + win)
        if x_hi <= x_lo or y_hi <= y_lo:
            return []
        xs = [x for x in _grid(W, win, step) if x_lo - step <= x <= x_hi]
        ys = [y for y in _grid(H, win, step) if y_lo - step <= y <= y_hi]

    cells = []
    for y in ys:
        for x in xs:
            w, h = min(win, W - x), min(win, H - y)
            if w < 64 or h < 64:
                continue
            if aoi is not None:
                x0, y0 = T * (x, y)
                x1, y1 = T * (x + w, y + h)
                if not aoi.intersects(shapely.box(min(x0, x1), min(y0, y1),
                                                  max(x0, x1), max(y0, y1))):
                    continue
            cells.append((x, y, w, h))
    return cells


def _clip_roads_to_aoi(L, S, aoi):
    """Cut road centrelines and surfaces back to the drawn polygon.

    `L` carries length_m and width_m; the length is recomputed from the clipped
    geometry so a road that half left the area is reported at the length that
    remains. Width is a property of the road, not of the clip, so it is kept.
    Pieces are exploded, because clipping a line at two places gives a
    MultiLineString and a feature per piece is what the map and the handover
    file both want.
    """
    if aoi is None:
        return L, S

    def cut(gdf, linear):
        if gdf is None or not len(gdf):
            return gdf
        g = gdf.copy()
        g["geometry"] = g.geometry.intersection(aoi)
        g = g[~g.geometry.is_empty & g.geometry.notna()]
        if not len(g):
            return g.reset_index(drop=True)
        g = g.explode(index_parts=False)
        want = "LineString" if linear else "Polygon"
        g = g[g.geom_type == want]
        g = g[~g.geometry.is_empty & g.geometry.notna()]
        if not len(g):
            return g.reset_index(drop=True)
        if linear:
            g["length_m"] = [round(float(x.length), 1) for x in g.geometry]
            g = g[g["length_m"] > 2]
        return g.reset_index(drop=True)

    return cut(L, True), cut(S, False)


def _use_context(aoi, crs, need=("survey", "estates", "roads")):
    """The survey and the industrial estates behind a detected building's use.

    A building the detector finds has no record attached to it: the model
    returns a shape, and a shape alone cannot say whether it is a shed or a
    house. What can say is the ground around it - the 2017 survey recorded a
    use for every building it visited, and the notified industrial estates are
    a statement about the land itself.

    Loaded once per job and handed to every window. Returns
    (survey, estates, roads), any of which may be None: a district with no
    survey on this machine still gets its footprints, just without a use on
    them. `need` narrows the read - a road job has no use for 48,968 surveyed
    buildings, and the survey is the expensive one.
    """
    try:
        import geopandas as gpd
        import floorchange as FC
    except Exception:
        return None, None, None
    geo = os.environ.get("GEO_DATA_DIR")
    if not geo:
        # Sibling of the checkout, which is where go_live.sh points
        # GEO_DATA_DIR. The default used to be a Windows path outright: on a
        # Linux node it resolved to nothing, the survey was skipped WITHOUT A
        # WORD - a missing file takes the else of an os.path.exists, it does
        # not raise - and every footprint came back with no ward, no use and
        # no record. Columns absent, not merely empty, which reads like the
        # detector dropped them.
        cand = Path(__file__).resolve().parents[3] / "GEO_SERVE"
        geo = str(cand) if cand.is_dir() else r"D:\GEO_SERVE"
    survey_path = os.path.join(geo, "Ongole_survey_2017.gpkg")
    ctx_path = os.path.join(geo, "_reference", "ongole_context.gpkg")
    survey = estates = roads = None
    if "survey" in need and aoi is not None and not os.path.exists(survey_path):
        print("[use] no survey at %s - footprints will carry no ward, use or "
              "record. Set GEO_DATA_DIR on this node." % survey_path, flush=True)
    try:
        if "survey" in need and os.path.exists(survey_path) and aoi is not None:
            # Padded, because a building on the AOI edge is judged by
            # neighbours that may sit just outside it.
            x0, y0, x1, y1 = aoi.bounds
            pad = 120.0
            survey = gpd.read_file(survey_path, layer="buildings_2017",
                                   bbox=(x0 - pad, y0 - pad, x1 + pad, y1 + pad))
            if survey.crs != crs:
                survey = survey.to_crs(crs)
            if "lu_class" not in survey.columns and "lu_code" in survey.columns:
                survey = survey.assign(
                    lu_class=survey["lu_code"].map(FC.LU_CLASS).fillna("other"))
            survey.sindex          # built once here, reused every window
    except Exception as e:
        print(f"[use] survey unreadable, footprints will carry no use: {e}", flush=True)
        survey = None
    try:
        if "estates" in need and os.path.exists(ctx_path):
            estates = gpd.read_file(ctx_path, layer="industrial_zones")
            if estates.crs != crs:
                estates = estates.to_crs(crs)
    except Exception as e:
        print(f"[use] industrial zones unreadable: {e}", flush=True)
        estates = None
    try:
        if "roads" in need and os.path.exists(ctx_path) and aoi is not None:
            # Bbox-read like the survey: 14,284 segments city-wide, and a
            # nearest-segment query over an AOI has no use for the rest.
            x0, y0, x1, y1 = aoi.bounds
            pad = 150.0
            roads = gpd.read_file(ctx_path, layer="road_network",
                                  bbox=(x0 - pad, y0 - pad, x1 + pad, y1 + pad))
            if roads.crs != crs:
                roads = roads.to_crs(crs)
            roads.sindex
    except Exception as e:
        # Expected on a GEO_SERVE built before the road layer arrived.
        print(f"[use] road network unavailable, road fields will be voted "
              f"from neighbours: {e}", flush=True)
        roads = None
    return survey, estates, roads


def _detected_attrs(geoms, crs, survey, estates, roads=None,
                    source_date=None, mint_from=0):
    """The issued data-model record for one window's footprints, or None.

    Returns a DataFrame with the department's field names on it, so a detected
    footprint leaves this server carrying the same attributes as a surveyed
    one - which is what makes the two comparable at all.
    """
    if survey is None and estates is None:
        return None
    try:
        import geopandas as gpd
        import datamodel as DM
        g = gpd.GeoDataFrame(geometry=list(geoms), crs=crs)
        return DM.attributes_for_detected(g, survey, estates=estates,
                                          roads=roads, source_date=source_date,
                                          mint_from=mint_from)
    except Exception as e:
        print(f"[attrs] data-model attribution skipped for this window: {e}",
              flush=True)
        return None


def _place_attrs(geoms, crs, survey, roads, props, source_date=None):
    """Merge where-each-feature-is into a layer's props, in place.

    For every model that is not the buildings model. The SOP's attribute
    table asks each generated polygon for its ULB, ward, locality and source
    date, and until now only buildings and roads answered - a land-cover
    patch, a water body, an open plot and a pothole all left here with a
    class and an area and nothing that places them, even though the ward is
    the unit anyone acting on the finding works in.

    Fills only the place fields. It cannot mint an id or claim a land use,
    because the features it is called for are not buildings - see
    datamodel.attributes_for_place.

    Never raises: the geometry is the job. Returns the number of features
    that got a ward.
    """
    if not geoms or not props:
        return 0
    try:
        import geopandas as gpd
        import pandas as pd
        import datamodel as DM
        g = gpd.GeoDataFrame(geometry=list(geoms), crs=crs)
        rec = DM.attributes_for_place(g, survey, roads=roads,
                                      source_date=source_date)
        placed = 0
        for pos, pr in enumerate(props):
            row = rec.iloc[pos]
            for k, v in row.items():
                if v is None or (isinstance(v, float) and pd.isna(v)):
                    continue
                if isinstance(v, str) and not v.strip():
                    continue
                pr[k] = v.item() if hasattr(v, "item") else v
            if pr.get("WARD_NO") is not None or pr.get("WARD_ID"):
                placed += 1
        return placed
    except Exception as e:                                       # noqa: BLE001
        print(f"[place] attribution skipped for this layer: {e}", flush=True)
        return 0


def _road_attrs(geoms, crs, roads, props, width_key=None, source_date=None):
    """Merge the recorded road record into a road layer's props, in place.

    Same bargain as `_detected_attrs`: a corridor we extract should leave this
    server naming the segment it is, in the department's own field names, so
    the two networks can be compared without a lookup table. Never raises -
    the geometry is the job, and the attribution is the part that can fail.

    Returns the number of features that matched a recorded segment.
    """
    if roads is None or not len(roads) or not geoms:
        return 0
    try:
        import geopandas as gpd
        import pandas as pd
        import datamodel as DM
        data = {}
        if width_key:
            data[width_key] = [p.get(width_key) for p in props]
        g = gpd.GeoDataFrame(data, geometry=list(geoms), crs=crs)
        rec = DM.attributes_for_roads(g, roads, width_col=width_key,
                                      source_date=source_date)
        matched = 0
        for pos, p in enumerate(props):
            row = rec.iloc[pos]
            if row["segment_match"] == DM.SEG_MATCHED:
                matched += 1
            for k, v in row.items():
                if v is None or (isinstance(v, float) and pd.isna(v)):
                    continue
                if isinstance(v, str) and not v.strip():
                    continue
                p[k] = v.item() if hasattr(v, "item") else v
        return matched
    except Exception as e:
        print(f"[roads] recorded-network attribution skipped: {e}", flush=True)
        return 0


def _feature_confidence(geoms, prob, transform):
    """The model's own mean probability under each feature, 0-1, or None.

    This is the confidence score the SOP asks to accompany every detected
    feature, and it is not a stand-in for one: it is the value the model
    produced for the pixels the feature is drawn over, averaged.

    Rasterized per feature over that feature's own pixel window rather than
    once over the whole AOI - an AOI at the 80 MP ceiling would need a label
    raster the size of the probability raster, and this needs a few hundred
    pixels at a time. Never raises; a feature that cannot be sampled gets
    None, which reads as "not scored" rather than as a low score.
    """
    import numpy as np
    from rasterio.features import rasterize
    from rasterio.transform import rowcol

    out = [None] * len(geoms)
    H, W = prob.shape
    for i, g in enumerate(geoms):
        try:
            if g is None or g.is_empty:
                continue
            x0, y0, x1, y1 = g.bounds
            (r0, r1), (c0, c1) = rowcol(transform, [x0, x1], [y1, y0])
            r0, r1 = sorted((int(r0), int(r1)))
            c0, c1 = sorted((int(c0), int(c1)))
            # One pixel of margin, so a feature thinner than a pixel still
            # covers something to average.
            r0, c0 = max(0, r0 - 1), max(0, c0 - 1)
            r1, c1 = min(H, r1 + 2), min(W, c1 + 2)
            if r1 <= r0 or c1 <= c0:
                continue
            win = prob[r0:r1, c0:c1]
            wt = transform * Affine.translation(c0, r0)
            mask = rasterize([(g, 1)], out_shape=win.shape, transform=wt,
                             fill=0, dtype="uint8", all_touched=True).astype(bool)
            if not mask.any():
                continue
            out[i] = round(float(np.asarray(win)[mask].mean()), 4)
        except Exception:
            continue
    return out


def _instance_confidence(geoms, scored, transform):
    """The detector's own score for each footprint, 0-1, or None.

    Both building paths produce a per-instance score and both throw it away:
    the suite scores each SAM mask, HiSup scores each polygon it traces, and
    `buildings._dedup` - the one funnel they share - returns bare geometry.
    The SOP asks every detected feature to carry a confidence score, so
    rather than thread a score through de-duplication, multi-scale voting,
    regularization and overlap repair (four selection stages, any of which
    could start choosing differently), the scored polygons are stashed as
    they are produced and rejoined here, after selection has finished.

    That ordering is the point: nothing in this function can change which
    buildings a run returns. It reads `scored` - [(pixel polygon, score)] in
    the window's own frame - maps it with the same window transform the
    footprints got, and gives each footprint the score of the source polygon
    it shares most of its area with.

    A footprint that matches nothing gets None, which reads as "not scored"
    rather than as a low score. Never raises: a missing confidence must not
    cost a window its geometry.
    """
    out = [None] * len(geoms)
    if not geoms or not scored:
        return out
    try:
        import shapely
        from shapely.strtree import STRtree

        src, sc = [], []
        for poly, score in scored:
            try:
                ring = np.asarray(poly.exterior.coords, float)
                if len(ring) < 4:
                    continue
                g = shapely.Polygon(_pix_to_map(ring, transform))
                if not g.is_valid:
                    g = g.buffer(0)
                if g.geom_type != "Polygon" or g.is_empty:
                    continue
            except Exception:
                continue
            src.append(g)
            sc.append(float(score))
        if not src:
            return out

        tree = STRtree(src)
        for i, g in enumerate(geoms):
            if g is None or g.is_empty:
                continue
            best, best_share = None, 0.0
            for j in tree.query(g):
                j = int(j)
                try:
                    inter = g.intersection(src[j]).area
                except Exception:
                    continue
                smaller = min(g.area, src[j].area)
                if smaller <= 0:
                    continue
                share = inter / smaller
                # Tie-break on the score, so a footprint covered equally by
                # two source masks takes the one the model was surer of.
                if share > best_share or (share == best_share
                                          and best is not None
                                          and sc[j] > best):
                    best, best_share = sc[j], share
            # Half in common before a source mask is called this footprint's
            # own: the same bar the data model uses to call a detection and a
            # surveyed record the same building.
            if best is not None and best_share >= 0.5:
                out[i] = round(min(1.0, max(0.0, best)), 4)
    except Exception as e:                                       # noqa: BLE001
        print(f"[conf] instance confidence skipped for this window: {e}",
              flush=True)
    return out


def _road_summary(roads, m_surf, n_surf, m_cl, n_cl, cprops):
    """What the road job can say about itself against the recorded network.

    Read by the panel, so it is written in whole counts and plain words
    rather than as a ratio nobody can check.
    """
    if roads is None or not len(roads):
        return {"recorded_network": "not available on this server"}
    out = {"recorded_network": f"{len(roads)} recorded segments in this area",
           "surfaces_matched": int(m_surf), "surfaces": int(n_surf),
           "centrelines_matched": int(m_cl), "centrelines": int(n_cl)}
    try:
        import datamodel as DM
        tally = {}
        for p in cprops:
            f = p.get("width_finding")
            if f and f != DM.W_NO_RECORD:
                tally[f] = tally.get(f, 0) + 1
        if tally:
            out["width_findings"] = tally
        wide = [p for p in cprops
                if p.get("width_finding") in (DM.W_NARROWER, DM.W_OVER_ROW)]
        if wide:
            out["needs_a_look"] = len(wide)
    except Exception:
        pass
    return out


def _measure_heights(geoms, crs, want=True, epoch=None):
    """height_m / mean / quality per footprint, or None. Never raises.

    `epoch` names the elevation survey to measure against. It matters more
    than it looks: the height server holds three surveys years apart, and
    measuring a 2026 footprint against the 2022 drone flight returns a
    four-year-old height under this year's label - and returns nothing at all
    outside the flight. The caller resolves it from the imagery's own capture
    date, so a 2017 building is measured on the 2017 surface.

    The DSM lives on another machine that is off more often than not, so a
    height is an enrichment and never a precondition: a window whose heights
    do not come back still produces its footprints, just without TFLOR on
    them. Called per window rather than once at the end because the footprints
    stream to the map as they are found, and an attribute added after the
    stream has passed would never be seen.
    """
    if not want or not len(geoms):
        return None
    try:
        import geopandas as gpd
        import height as H
        wgs = gpd.GeoSeries(list(geoms), crs=crs).to_crs(4326)
        feats = [{"type": "Feature", "geometry": g.__geo_interface__,
                  "properties": {}} for g in wgs]
        rows, status = H.enrich(feats, epoch=epoch)
        if (status or {}).get("state") in ("failed", "not_configured", "error"):
            return None
        return [r.get("properties") or {} for r in rows]
    except Exception as e:
        print(f"[height] skipped for this window: {e}", flush=True)
        return None


def _shadow_filter(scored_polys, rgb, gsd, min_area_m2, tally, prob_map=None):
    """The v2 package's own filter, called the way its own script calls it.

    `shadow_shape_filter.py` is vendored byte for byte from the delivery and
    invoked exactly as `run_clean_change_detection.py` invokes it - the whole
    polygon list in one call, regularize=True - so what the webapp draws is
    what that script produces and not a reimplementation of it.

    It rejects a cast shadow read as a roof (LAB lightness and HSV value
    against the scene's own median, plus the contrast ring around the
    shape), tree canopy and crop (excess green, and NDVI where a NIR band
    is given), and masks that are not building-shaped (area, width, aspect,
    solidity), then snaps what survives to 90 degrees.

    prob_map matters more than it looks. Without it the filter sets
    prob_mean to 1.0, and BOTH shadow rules are written as
    `prob_mean < 0.80` and `prob_mean < 0.72` - so passing None does not
    merely skip the confidence floor, it silently disables shadow
    rejection altogether. Measured over five satellite runs called that
    way: 29 to 258 thin slivers rejected, and not one shadow. That is the
    false detection in shadow reported from the map. The caller therefore
    computes HiSup's probability for the window with the package's own
    predictor and hands it over.

    ndvi_map is still None, and nothing is invented in its place: the
    window is RGB with no NIR band, so the NDVI check cannot run. Excess
    green still rejects vegetation, and it needs no NIR.

    Scores are not carried through, and do not need to be: the pipeline
    stashes every candidate in `scored` and rejoins confidence by geometry
    after selection, in _instance_confidence.

    Satellite only. The drone path is a different checkpoint at four times
    the resolution, where these thresholds were never swept and a 2.2 m
    minimum width means something else entirely.
    """
    import shadow_shape_filter as SF

    polys = [g for g, _sc in scored_polys]
    if not polys:
        return scored_polys
    try:
        kept, st = SF.filter_and_regularize_buildings(
            polys,
            rgb,
            prob_map=prob_map,
            gsd_m=float(gsd),
            min_area_m2=float(min_area_m2),
            regularize=True,
        )
    except Exception as e:                                # noqa: BLE001
        # A filter fault must cost the filtering, not the detection.
        tally["filter_error"] = tally.get("filter_error", 0) + 1
        print("[shadow-filter] %s: %s" % (type(e).__name__, str(e)[:160]),
              flush=True)
        return scored_polys
    for reason, n in (st.get("rejected") or {}).items():
        tally[reason] = tally.get(reason, 0) + n
    return [(g, 0.0) for g in kept]


def _run_hisup(job, img, out_dir, *, params_override=None,
               progress_span=None, collect=None, phase=None, live=None):
    """Delineate buildings over an area of a registered orthomosaic.

    The same four-resolution pipeline as /hisup/predict, but reading windows
    from the COG rather than an upload, so the area can be any size. Windows
    are taken on a 12.5 cm grid because that is where the model scores best;
    the source is 3 cm, so this downsamples, which is also what makes a large
    area affordable.

    Only windows that actually touch the drawn polygon are read. An AOI is
    usually a small part of a city-sized mosaic, and walking the whole raster
    to throw almost all of it away would dominate the runtime.
    """
    import buildings as B
    import datamodel as DM
    import floorchange as FC

    # Building change calls this once per epoch, so the layer it differences
    # is the same layer the map draws rather than a second extractor that
    # drifts from it. `params_override` carries that epoch's parameters,
    # `progress_span` maps this run's 0..1 onto a slice of the parent job's
    # bar, and `collect` receives the finished footprints.
    params = (job.get("params") or {}) if params_override is None else params_override
    _plo, _phi = progress_span or (0.0, 1.0)

    def _prog(v):
        v = max(0.0, min(1.0, float(v)))
        _progress(job["id"], _plo + v * (_phi - _plo))
    # Which checkpoint reads this imagery. The drone fine-tune for drone, the
    # 2017/2026 satellite fine-tune for satellite - the one the change
    # detection runs on, which is the only one of the two that has ever seen
    # a 30 cm roof. `hisup_variant` in the params overrides it, for comparing
    # the two on the same ground.
    hisup_variant = params.get("hisup_variant") or B.variant_for(img.get("kind"))
    _vspec = B.VARIANTS.get(hisup_variant) or B.VARIANTS[B.DEFAULT_VARIANT]
    # The resolution to run at comes from the CHECKPOINT, not from the quality
    # preset. The preset's four scales were swept against the drone model; the
    # webapp sends them on every request, so letting them win would have fed
    # the satellite checkpoint 8 cm imagery it has never seen. `hisup_scales`
    # and `work_gsd_m` are still honoured, for deliberate comparisons.
    scales = [float(s) for s in (params.get("hisup_scales")
                                 or _vspec.get("scales")
                                 or params.get("scales")
                                 or B.SCALES)]
    min_votes = int(params.get("min_votes") or B.MIN_VOTES)
    core = float(params.get("core") or B.CORE)
    lo = float(params.get("lo") or B.LO)
    # HiSup's own polygon-score floor. None leaves the module's swept value.
    score_min = params.get("score_min")
    score_min = None if score_min is None else float(score_min)
    # The smallest confident core, and the chip the model is run on. Both
    # belong to the checkpoint, not to the task: the drone floor of 18.6 m2
    # is six times the suite's 35 px2 at 30 cm.
    core_m2 = float(params.get("core_m2") or _vspec.get("core_m2") or B.CORE_M2)
    # The smallest footprint allowed OUT, which is a different question from
    # the smallest core the detector needs to commit to one. Both are job
    # parameters so a run can be opened up deliberately; passing 0 turns the
    # rule off rather than falling back to the default, so "no floor" stays
    # expressible.
    min_bldg_m2 = params.get("min_area_m2")
    min_bldg_m2 = (B.MIN_BUILDING_M2 if min_bldg_m2 is None
                   else float(min_bldg_m2))
    min_bldg_w = params.get("min_width_m")
    min_bldg_w = (B.MIN_BUILDING_WIDTH_M if min_bldg_w is None
                  else float(min_bldg_w))
    tile_px = params.get("tile_px") or _vspec.get("tile") or B.TILE
    overlap_px = params.get("overlap_px")
    if overlap_px is None:
        overlap_px = _vspec.get("overlap", B.OVERLAP)
    want_reg = bool(params.get("regularize", True))
    # One footprint per building, rather than one per detection. The detector
    # decides each 384 px chip on its own and the window keeps whatever is
    # centred in it, so two chips can each return most of the same roof and
    # both survive: measured over fourteen finished runs, 0.05-2.07 % of the
    # drawn area was reported twice and up to 21 % of footprints overlapped a
    # neighbour, worst on the largest areas. That is a wrong number in the
    # areas column before it is an untidy map - a ward total is the sum of
    # this layer. `repair` resolves it: a duplicate roof is dropped, a
    # footprint inside another is dropped, and a partial overlap is cut off
    # the lower-ranked polygon, the larger roof keeping the shared strip, as
    # the detector's own dedup already ranks them.
    want_repair = bool(params.get("repair", True))
    work = float(params.get("work_gsd_m") or _vspec.get("work") or 0.125)
    # Heights turn a footprint into a floor count, which is an issued field.
    #
    # This used to be "drone imagery only", and that rule was right for the
    # data we had at the time: one elevation survey existed, the 2022 drone
    # flight, so a 2017 or 2026 satellite footprint could only be measured
    # against a surface from a different decade and a different sensor,
    # covering only the flight footprint. Measuring it anyway produces a
    # number that looks measured and is not.
    #
    # The host now serves three surveys - 2017 satellite nDSM, 2022 drone
    # DSM/DTM, 2026 satellite nDSM - so the rule can be the one it always
    # should have been: measure each footprint against the elevation survey
    # that matches the picture it was found in. `epoch_for` does that match,
    # by platform first and then nearest year, and returns nothing rather
    # than something approximate when no survey is close enough. So a
    # satellite run now gets heights when a satellite surface of its own
    # vintage exists, and still gets none when one does not - which is the
    # distinction that matters, not the sensor.
    #
    # Note on what those satellite heights mean: the 2017 nDSM was
    # synthesised from the survey's storey count at 3.4 m per floor, so a
    # height off it is a floor count in metres' clothing - good to one
    # storey, meaningless below that. Every feature carries `height_epoch`,
    # so a reader can always tell which surface answered.
    height_epoch = params.get("height_epoch")
    if height_epoch is None:
        try:
            import height as _H
            height_epoch = _H.epoch_for(year=_epoch_year(img),
                                        platform=img.get("kind"))
        except Exception as e:
            print("[height] could not resolve an epoch for this imagery: %s"
                  % e, flush=True)
            height_epoch = None
    want_height = params.get("height")
    if want_height is None:
        want_height = height_epoch is not None
    want_height = bool(want_height)
    # How this surface's heights should be PRESENTED, decided here from the
    # epoch's own metadata and written onto every footprint - not left to the
    # webapp. A rule about elevation data that lives in the browser is how the
    # drone-only height rule came to be stated in two places and answered by
    # the stale one; see buildings.area_status. The 2017 nDSM takes twelve
    # distinct values, all multiples of 3.4 m, so a height off it is a storey
    # count in metres' clothing and is reported as storeys.
    height_meta = {}
    if height_epoch:
        try:
            import height as _H2
            for _e in (_H2.epochs() or []):
                if _e.get("key") == height_epoch:
                    height_meta = _e
                    break
        except Exception as e:                                   # noqa: BLE001
            print("[height] epoch metadata unavailable: %s" % e, flush=True)
    h_step = height_meta.get("quantised_step_m")
    # The epoch says how to present itself; the fallbacks are for a host still
    # running an older height server, which declares no report_as. A quantised
    # surface is a floor count already. An nDSM is normalised to height above
    # ground with no DTM to check it against, and on satellite imagery a storey
    # count is the figure that survives that - so those are floors too, and
    # only the surveyed DSM/DTM pair reports metres on its own.
    h_report = (height_meta.get("report_as")
                or ("floors" if (h_step or height_meta.get("kind") == "ndsm")
                    else "metres"))
    if h_step:
        h_basis = ("synthesised from a storey count at %.1f m per floor, so "
                   "it is a floor count and not a measurement" % h_step)
    elif height_meta.get("kind") == "ndsm":
        h_basis = ("a genuinely measured surface, normalised to height above "
                   "ground - so the metre figure is real, but there is no "
                   "separate ground model to check it against")
    elif height_epoch:
        h_basis = "measured against the surveyed ground model"
    else:
        h_basis = None
    clip_aoi = bool(params.get("clip_aoi", False))
    # `hisup_only` forces the plain HiSup path, for comparing the two; it is
    # not what a normal run wants.
    #
    # Both kinds of imagery now pair HiSup with a segmenter, for the same
    # reason and with different engines. HiSup's mask over Ongole is close to
    # right about WHERE the buildings are and much weaker about where one
    # ends and the next begins, so a terrace comes back as a single
    # footprint. The segmenter supplies the instance boundaries and HiSup
    # decides which of them is a building.
    #
    # Both sensors use SAM 3.1, prompted with the word "building".
    #
    # SAM 2.1 was tried here first and is kept behind suite_backend=sam2. It
    # takes no prompt, so it proposes every object in the tile and a roof's
    # facets, parapets and shadows are all good objects to it; intersecting
    # each proposal with HiSup's mask does not reject them, because a roof
    # fragment overlaps that mask exactly as well as the whole roof does.
    # Measured on the Ongole drone AOI it split 1,433 buildings into 2,443
    # pieces - median footprint 50 m2 against 127 m2 - and precision fell to
    # 0.407 for F1 0.484, below plain HiSup. Coarsening it (16 points a side,
    # iou 0.85, stability 0.95) made it worse, not better, at F1 0.314: the
    # higher thresholds keep the confident whole-terrace mask and throw away
    # the split, which is the one mask wanted. The prompt is what separates a
    # building from a part of one, and only SAM 3.1 takes one.
    # Drone: HiSup alone, the path every drone result before 19 Dec was made
    # with, now with the v3 weights. Decided 2026-12-22 on the operator's
    # read of the maps, and it agrees with this codebase's own measurement:
    # inside the labelled drone region HiSup alone scored F1 0.780, above
    # every SAM pairing measured (0.717 on a 9-window patch; SAM 2.1 0.484).
    # Satellite keeps SAM 3.1, where it measured far better (decided
    # 2026-12-17). `hisup_only: false` still asks for the pairing on drone.
    hisup_only = params.get("hisup_only")
    if hisup_only is None:
        hisup_only = hisup_variant == "drone"
    use_suite = not hisup_only
    # Drone, single detector: chips blended into one probability map per
    # window and traced once (buildings._detect_seamless), instead of each
    # 512 px chip traced on its own and the halves of a roof on a seam
    # de-duplicated. F1 0.733 -> 0.783 against 726 hand-drawn buildings, and
    # outlines closer (IoU 0.811 -> 0.836). `tiling: "chips"` runs the old
    # path, for comparison. "Best" (several scales asked for) means 75 %
    # chip overlap here rather than a multi-scale vote, which measured
    # worse than one 12.5 cm pass once the seams were gone.
    # Satellite v2: seamless HiSup alone on the satellite checkpoint, chosen
    # per run with sat_detector "v2". The default stays the SAM 3.1 pairing.
    sat_v2 = (hisup_variant == "satellite"
              and str(params.get("sat_detector") or "").strip().lower() in ("v2", "seamless"))
    if sat_v2:
        use_suite = False
    # Drone Version 4: the fine-tuned detector alone, chosen per run with
    # drone_detector "v4". It is not a checkpoint swap like the satellite
    # pair - it arrives with its own tiling (1008 px clips on a 896 px
    # step), its own five-crop zoom rescue, its own CAD regulariser and its
    # own strict zero-overlap resolution. So neither the pairing nor the
    # seamless HiSup path applies to it, and both are switched off rather
    # than left to run and be overwritten.
    #
    # Measured by the package on 48 strictly unseen Ongole drone clips
    # (3,594 ground-truth buildings): F1@50 0.7544, P 0.6972, R 0.8219.
    # On its 16-clip dense subset it scores 0.7707 against 0.5601 for the
    # paired segmenter and 0.6775 for the detector without fine-tuning.
    drone_v4 = (hisup_variant == "drone"
                and str(params.get("drone_detector") or "").strip().lower() == "v4")
    if drone_v4:
        use_suite = False
    seamless = ((hisup_variant == "drone" or sat_v2) and not use_suite
                and not drone_v4
                and str(params.get("tiling") or "seamless").lower() != "chips")
    seam_stride = 128 if len(scales) > 1 else None
    suite_backend = params.get("suite_backend") or "sam3"
    if use_suite and suite_backend == "sam2":
        # A drone run must not fall back to plain HiSup in silence: the two
        # paths return different buildings, and a node that quietly used the
        # other one would put two different answers for the same ground into
        # the same handover file.
        import bldgchange_arch as _A
        if not _A.sam2_present():
            raise ValueError(
                "drone building delineation needs the SAM 2.1 checkpoint, "
                "which is not on this machine. Sync "
                "gpu-server/weights/sam2/sam2.1_hiera_large.pt, or pass "
                "hisup_only to run the older HiSup-only path deliberately.")
    # The suite's own defaults unless the caller asks otherwise; see the
    # recall pass in the change task for the one caller that does.
    bldg_thresh = params.get("bldg_thresh")
    bldg_thresh = 0.25 if bldg_thresh is None else float(bldg_thresh)
    suite_conf = params.get("conf")
    # What actually decides the count: a SAM mask is kept at score_hi alone,
    # or at score_lo with the HiSup prior agreeing. Lowering the engine's own
    # confidence does nothing while these two stand above it.
    score_hi = params.get("score_hi")
    score_hi = 0.28 if score_hi is None else float(score_hi)
    score_lo = params.get("score_lo")
    score_lo = 0.20 if score_lo is None else float(score_lo)
    # How much of a SAM proposal must sit on HiSup's building mask before it
    # is allowed to be a building. The gate that decides how many irrelevant
    # things survive, so it is on the job and not only in the module.
    sam_overlap = params.get("sam_overlap")
    sam_overlap = 0.25 if sam_overlap is None else float(sam_overlap)
    # The v2 satellite package's shadow / vegetation / shape filter. On for
    # satellite, which is what it was built and swept for; `shadow_filter`
    # false turns it off for a comparison.
    shadow_filter = params.get("shadow_filter")
    shadow_filter = True if shadow_filter is None else bool(shadow_filter)
    # Which detector draws satellite footprints: "hisup" is the v2
    # package's own watershed pipeline, HiSup weights only; "sam3" is the
    # previous path, kept for a comparison.
    # Measured against the 2017 municipal survey on a dense block, scored
    # instance-level at IoU >= 0.5: SAM 3.1 with the v2 checkpoint found 108
    # of 288 surveyed buildings (precision 0.484, recall 0.375, F1 0.423);
    # the package's HiSup-only watershed pipeline found 52 (0.377 / 0.181 /
    # 0.244). Half the recall, and worse precision too - so it is not
    # trading detections for cleanliness, it is simply missing more. That
    # is the under-detection this was meant to cure, made worse.
    #
    # The pipeline is kept and reachable as sat_detector="hisup", because
    # the difference is very likely this caller and not that code: the
    # script was written for a whole AOI and this one hands it 1024 px
    # windows, where the watershed seeding and the filter's scene-level
    # brightness statistics both see something narrower than they were
    # built for. Worth revisiting by running it per AOI rather than per
    # window; not worth shipping as the default on these numbers.
    sat_detector = str(params.get("sat_detector") or "sam3").strip().lower()
    # TIME_ST for anything we detect is the date of the picture it came from,
    # not the date the job ran - the feature is evidence about that epoch.
    epoch_date = img.get("captured")

    with rasterio.open(img["cog_path"]) as src:
        native = abs(src.transform.a)
        if not src.crs or not src.crs.is_projected:
            raise ValueError("this area tool needs a projected raster (metre CRS)")
        scale = max(work / native, 1.0)                 # read 1 px of work grid per `scale` source px
        W, H = int(src.width / scale), int(src.height / scale)
        T = src.transform * Affine.scale(scale)
        gsd = abs(T.a)

        out_crs = src.crs
        aoi = _aoi_in_crs(params.get("aoi"), src.crs)
        if aoi is not None and aoi.is_empty:
            raise ValueError("the drawn area is empty")

        # The seamless path gets a wider window and margin: a footprint is
        # kept by the window holding its centre, and a 16 m margin cuts a
        # roof longer than 32 m at the window's edge. 24 m on 192 m windows.
        # Version 4 needs the wide window and margin too, though it is not
        # the seamless path. Two reasons, both measured:
        #
        #   margin: at 64 px / 8 m a roof longer than 16 m sitting on a
        #   window boundary is cut, and a footprint is kept by the window
        #   holding its centre. 192 px is 24 m, as for seamless.
        #
        #   width: v4 resamples the window to 0.12 m/px and tiles THAT into
        #   1008 px clips on a 896 px step, so its window has to be sized in
        #   ground metres. One pixel figure cannot serve every resolution:
        #   1536 px is 184 m at 0.12 m/px, but only 46 m at the 0.03 m of a
        #   drone survey - under half a clip, which left most of every clip
        #   the detector saw as mirrored padding instead of ground.
        #   window_for() returns whole clips, and a 23 m margin, at any
        #   resolution. An explicit `window` param still overrides it.
        wide = seamless or drone_v4
        wov = 192 if wide else OVERLAP
        win = int(params.get("window") or (1536 if wide else 1024))
        if drone_v4 and not params.get("window"):
            import dronebuildings_v4 as _V4
            win, wov = _V4.window_for(gsd)
        step = win - 2 * wov
        cells = _aoi_cells(aoi, T, W, H, win, step)
        if not cells:
            raise ValueError("the drawn area does not overlap this imagery")

        sink = _Sink(out_dir / "results.gpkg", src.crs)
        # Read before the first window so the cost is paid once, and so a
        # missing survey is reported at the start rather than per window.
        survey_ctx, estates_ctx, roads_ctx = _use_context(aoi, src.crs)
        use_tally = {}
        repair_tally = {}
        small_tally = {}        # footprints too small or too thin to be buildings
        shadow_tally = {}       # rejected as shadow, vegetation or not a building shape
        written = []            # every footprint already written, for seams
        # Where each window's keep-band starts. Built from the FULL grid, not
        # from the AOI-filtered cells: the bands have to tile the raster the
        # same way whichever part of it was asked for.
        xcore = _core_offsets(_grid(W, win, step), win, wov)
        ycore = _core_offsets(_grid(H, win, step), win, wov)
        total = 0
        unrecorded = 0      # footprints with no surveyed record under them
        measured = 0        # footprints the DSM machine returned a height for
        n, done = len(cells), 0
        if progress_span is None:
            db.update_job(job["id"],
                          stats={"windows": n, "gsd": gsd, "scales": scales,
                                 "tiling": "seamless" if seamless else "chips"})

        for (x, y, w, h) in cells:
            if _cancelled(job["id"]):
                return None
            src_win = Window(x * scale, y * scale, w * scale, h * scale)
            rgb, valid = _read_rgb(src, src_win, w, h)
            done += 1
            if progress_span is None:
                _phase(job["id"], "detecting - window %d of %d" % (done, n))
            elif phase:
                # One pass of several, inside a bigger job. Without the stage
                # named, a change run spent minutes on its second epoch saying
                # nothing, which reads as stalled.
                _phase(job["id"], "%s - window %d of %d" % (phase, done, n))
            if valid.mean() < 0.02:
                _prog(done / n)
                continue

            # The scored polygons this window's detector produced, in this
            # window's pixel frame, filled by whichever branch of _one runs.
            # Read once selection has finished - see _instance_confidence.
            scored = []

            def _one():
                # The satellite checkpoint is not a stand-alone delineator.
                # In the suite that trained it, HiSup supplies a *prior* at
                # 0.25 and SAM 3.1 supplies the instances - the code says so
                # ("soft booster, never kills SAM 3.1 across sensor domains")
                # and skips the tile on a weak mask only when SAM is absent.
                #
                # Measured on the 2017 scene over a 12-point grid: this
                # checkpoint's mask clears 0.25 on 0-8 % of pixels and is
                # often flat (max 0.15), while on 2026 it clears 0.25 on
                # 15-56 %. HiSup alone therefore finds next to nothing on
                # 2017 - which is exactly the "clusters of buildings, no
                # detection" being reported - even though change detection
                # finds 317 buildings on the same epoch, because change
                # detection runs the pair the suite's way.
                #
                # So both sensors run the suite's extractor, and both run
                # it once per resolution and vote, the same way the
                # HiSup-native path below does.
                # Satellite: HiSup alone, the way the v2 package does it.
                #
                # Its own script takes the mask probability at 1x and 2x,
                # mean-fuses them, cuts instances with a watershed that
                # guarantees every connected component a seed, and then
                # applies the shadow and shape filter WITH that probability
                # map so the confidence floor works. No segmenter anywhere
                # in it.
                #
                # This replaces SAM 3.1 on satellite, which is what "change
                # detection using HiSup weights only" means. The watershed
                # seeding is also the direct answer to roofs being missed:
                # a component between `lo` and `core` cannot be erased for
                # want of a seed, which is how a medium-confidence roof
                # disappeared before.
                #
                # Drone is untouched and keeps HiSup + SAM 3.1, where it
                # was measured at F1 0.817.
                if (use_suite and hisup_variant == "satellite"
                        and sat_detector == "hisup"):
                    # The satellite V3 package's pipeline, unchanged - see
                    # satbuildings_v3.py.
                    import satbuildings_v3 as SB3
                    hm = B._load("satellite")
                    polys, rej = SB3.extract_buildings(
                        rgb, hm, str(B.DEVICE), gsd_m=float(gsd), ndvi=None,
                        year=_epoch_year(img))
                    for reason, n in (rej or {}).items():
                        shadow_tally[reason] = shadow_tally.get(reason, 0) + n
                    got = [(g, 0.0) for g in polys
                           if g is not None and not g.is_empty
                           and g.geom_type == "Polygon"]
                    scored.extend(got)
                    return B._dedup([(g, g.area) for g, _sc in got])
                if use_suite:
                    import bldgchange_arch as A
                    from shapely import affinity as _aff
                    if suite_backend == "sam2":
                        # NOT A.load_models() for the drone checkpoint: that
                        # builds the satellite HiSup, and running a drone
                        # ortho through it would answer with the wrong model
                        # and say nothing about it.
                        A.hisup_runtime()
                        sam = A.load_sam2(
                            device=str(B.DEVICE),
                            points_per_side=params.get("sam2_points"),
                            pred_iou=params.get("sam2_pred_iou"),
                            stability=params.get("sam2_stability"))
                        hm = B._load(hisup_variant)
                        suite_tf = _suite_transform(B.VARIANTS[hisup_variant])
                    else:
                        hm, sam = A.load_models(backend="sam3")
                        # load_models builds the SATELLITE HiSup, which is
                        # right whenever this runs over satellite imagery.
                        # Over drone it must be that checkpoint instead,
                        # with its own input statistics, or the run answers
                        # with a model that has never seen a 12 cm roof.
                        suite_tf = None
                        if hisup_variant != "satellite":
                            hm = B._load(hisup_variant)
                            suite_tf = _suite_transform(
                                B.VARIANTS[hisup_variant])
                        elif getattr(A, "SAT_IS_V2", False):
                            # The v2 satellite checkpoint wants ImageNet
                            # statistics. Left to itself the extractor
                            # builds the vendored config's
                            # [109.730, 103.832, 98.681] / [22.275, ...],
                            # which is what the PREVIOUS checkpoint was read
                            # with - and feeding either one the other's
                            # numbers is the quiet failure that looks like a
                            # bad model rather than a wiring mistake. The
                            # statistics follow the file, here as in
                            # buildings.VARIANTS.
                            suite_tf = _suite_transform(
                                B.VARIANTS["satellite"])
                        # Both detection thresholds, on the job rather than
                        # only in the module. A change run needs a second,
                        # deliberately over-eager pass over the later epoch:
                        # differencing two delineations inherits the recall
                        # of the weaker one, so every roof the later pass
                        # misses is reported as a demolition.
                        if suite_conf is not None:
                            sam.confidence_threshold = float(suite_conf)

                    def _suite_pass(im, target):
                        """One resolution of the suite extractor.

                        Every size rule is in square metres here and
                        converted at `target`, the resolution THIS pass is
                        running at - not at the job's own. A pass at 8 cm
                        and a pass at 15 cm disagree about how many pixels a
                        70 m2 house covers by a factor of three, so a rule
                        left in pixels would mean a different building at
                        each scale and the vote would compare two different
                        questions.
                        """
                        kw = {}
                        floor_m2 = core_m2
                        if hisup_variant != "satellite":
                            kw = {"max_area_px": int(round(
                                      SUITE_MAX_M2 / (target * target))),
                                  "big_area_px": int(round(
                                      SUITE_BIG_M2 / (target * target)))}
                            # core_m2 is 18.6 on drone, a constant swept for
                            # the HiSup-native path where it means a
                            # footprint's eroded CORE. Used here, where it
                            # is a raw mask floor, it sits above the
                            # platform's own 10 m2 reporting floor and
                            # quietly drops small houses.
                            floor_m2 = B.MIN_BUILDING_M2
                        return A.extract_epoch_buildings(
                            im, hm, sam, backend=suite_backend,
                            device=str(B.DEVICE),
                            tile_size=int(tile_px), overlap=int(overlap_px),
                            bldg_thresh=float(bldg_thresh),
                            score_hi=float(score_hi),
                            score_lo=float(score_lo),
                            sam_overlap=float(sam_overlap),
                            min_area_px=int(round(
                                floor_m2 / (target * target))),
                            transform=suite_tf, with_scores=True, **kw)

                    # The multi-resolution vote, now over the suite as well.
                    #
                    # It was dropped when the segmenter went in, on the
                    # reasoning that the vote is HiSup's way of firming up a
                    # mask it is unsure of and does nothing for a boundary
                    # that comes from SAM. That was wrong in one direction
                    # that matters: the vote does not only sharpen
                    # boundaries, it also changes WHICH buildings are seen.
                    # A house SAM misses at one resolution it often finds at
                    # another, and requiring agreement is what drops the
                    # one-off proposal that no other scale supports.
                    #
                    # Satellite keeps its single pass by default - its
                    # scales entry is one resolution and the change port is
                    # verified faithful at it - but `hisup_scales` is
                    # honoured when a run asks for more, so the multi-scale
                    # vote that took drone from F1 0.667 to 0.817 can be
                    # measured here too. The v2 checkpoint was trained at 1x
                    # AND 2x and the package's own script mean-fuses both,
                    # so there is reason to think one pass leaves recall
                    # unclaimed.
                    # HiSup's own probability for this window, for the
                    # filter's shadow rules.
                    #
                    # Both are written against prob_mean, which the filter
                    # sets to 1.0 when no map is given - so without this
                    # they never fire and shadow is never rejected. One
                    # extra forward pass per window, at native scale, using
                    # the package's own predictor. Satellite only, and only
                    # when the filter will actually be used.
                    sat_prob = None
                    if shadow_filter and hisup_variant == "satellite":
                        try:
                            import satbuildings as SB
                            sat_prob = SB.predict_prob_map_at_scale(
                                rgb, hm, str(B.DEVICE))
                        except Exception as e:            # noqa: BLE001
                            print("[shadow-filter] no probability map (%s: %s);"
                                  " shadow rules will not fire"
                                  % (type(e).__name__, str(e)[:120]), flush=True)
                    asked_scales = params.get("hisup_scales")
                    if hisup_variant == "satellite":
                        suite_scales = ([float(x) for x in asked_scales]
                                        if asked_scales else [gsd])
                    else:
                        suite_scales = scales or [gsd]
                    passes = []
                    for target in suite_scales:
                        f = gsd / target
                        if abs(f - 1.0) < 0.02:
                            im, inv = rgb, 1.0
                        else:
                            im = cv2.resize(
                                rgb,
                                (max(64, int(w * f)), max(64, int(h * f))),
                                interpolation=(cv2.INTER_AREA if f < 1
                                               else cv2.INTER_CUBIC))
                            inv = 1.0 / f
                        got = [(g, sc) for g, sc in _suite_pass(im, target)
                               if g is not None and not g.is_empty
                               and g.geom_type == "Polygon"]
                        if inv != 1.0:
                            got = [(_aff.scale(g, inv, inv, origin=(0, 0)), sc)
                                   for g, sc in got]
                        if shadow_filter and hisup_variant == "satellite":
                            got = _shadow_filter(got, rgb, gsd, core_m2,
                                                 shadow_tally, sat_prob)
                        # Stashed in the window's own pixel frame, across
                        # every scale, for _instance_confidence.
                        scored.extend(got)
                        # The extractor returns (polygon, SAM score); _dedup
                        # wants (geometry, rank) and sorts on the rank. They
                        # arrive already de-duplicated per tile, so area
                        # stays the ranking - the larger roof wins an
                        # overlap, as it does in the suite. The score is
                        # stashed above rather than used to rank, so reading
                        # it cannot change what was selected.
                        passes.append(B._dedup([(g, g.area) for g, _sc in got]))
                    if not passes:
                        return []
                    return (B._vote(passes, 0.5, min_votes)[0]
                            if len(passes) > 1 else passes[0])
                if drone_v4:
                    # The package's whole pipeline for this window. It
                    # returns [(Polygon, score)] in this window's pixel
                    # frame - the same contract B._to_shapely produces -
                    # so it joins the common path here and nothing
                    # downstream needs to know which detector drew it.
                    import dronebuildings_v4 as V4
                    sh = V4.extract_buildings(
                        rgb, gsd,
                        full_conf=params.get("v4_full_conf"),
                        zoom_conf=params.get("v4_zoom_conf"),
                        unmerge_conf=params.get("v4_unmerge_conf"),
                        min_px=params.get("v4_min_px"),
                        exg_max=params.get("v4_exg_max"),
                        step=params.get("v4_step"))
                    scored.extend(sh)
                    return B._dedup(sh)
                if seamless and sat_v2:
                    # Its own swept operating point: the drone thresholds
                    # (and the panel's seed confidence, swept for drone)
                    # would merge whole blocks on this checkpoint's mask.
                    v2 = B.SAT_V2
                    px = B._detect_seamless(
                        rgb, gsd, float(params.get("sat_core") or v2["core"]),
                        float(params.get("sat_lo") or v2["lo"]), v2["core_m2"],
                        variant="satellite", stride=seam_stride,
                        score_min=v2["score_min"], fuse_2x=v2["fuse_2x"])
                    sh = B._to_shapely(px, 1.0)
                    scored.extend(sh)
                    return B._dedup(sh)
                if seamless:
                    px = B._detect_seamless(rgb, gsd, core, lo, core_m2,
                                            variant=hisup_variant,
                                            stride=seam_stride,
                                            score_min=score_min)
                    sh = B._to_shapely(px, 1.0)
                    scored.extend(sh)
                    return B._dedup(sh)
                passes = []
                for target in scales:
                    f = gsd / target
                    if abs(f - 1.0) < 0.02:
                        im = rgb
                    else:
                        im = cv2.resize(rgb, (max(64, int(w * f)), max(64, int(h * f))),
                                        interpolation=(cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC))
                    px = B._detect_one(im, target, core, lo, core_m2,
                                       variant=hisup_variant,
                                       tile_px=int(tile_px),
                                       overlap_px=int(overlap_px),
                                       score_min=score_min)
                    sh = B._to_shapely(px, 1.0 / f if f else 1.0)
                    # HiSup scores every polygon it traces; _dedup drops it.
                    # Stashed in the common pixel frame, across every scale.
                    scored.extend(sh)
                    passes.append(B._dedup(sh))
                return B._vote(passes, 0.5, min_votes)[0] if len(passes) > 1 else passes[0]

            raw = _on_gpu(job["id"], _one)
            if not raw:
                _prog(done / n)
                continue

            # Keep the detector's own outline as well as the regularized one.
            # They are the two stages the map replays, so both have to survive
            # to the end of the window rather than one overwriting the other.
            polys = raw
            if want_reg:
                try:
                    from regularize import regularize_all
                    reg, _m = regularize_all(raw, neighbour_m=25.0 / gsd, simplify=0.30 / gsd,
                                             min_edge=0.80 / gsd, min_iou=0.65)
                    polys = [r if r is not None and not r.is_empty else g for r, g in zip(reg, raw)]
                except Exception as e:
                    print(f"[hisup-job] regularization skipped: {e}", flush=True)

            wt = T * Affine.translation(x, y)
            cx0 = 0 if x == 0 else xcore.get(x, wov)
            cy0 = 0 if y == 0 else ycore.get(y, wov)
            cx1 = w if x + w >= W else w - wov
            cy1 = h if y + h >= H else h - wov

            geoms, raws = [], []
            for g, r in zip(polys, raw):
                ring = np.asarray(g.exterior.coords, float)
                if len(ring) >= 4:
                    geoms.append(shapely.Polygon(_pix_to_map(ring, wt)))
                    raws.append(shapely.Polygon(_pix_to_map(np.asarray(r.exterior.coords, float), wt)))
            if geoms:
                k = _keep_centre(geoms, wt, (w, h), (cx0, cy0, cx1, cy1))
                geoms = [g for g, kk in zip(geoms, k) if kk]
                raws = [g for g, kk in zip(raws, k) if kk]
            # The polygon the operator drew is the answer's boundary. Filter on
            # the final shape and carry the raw one with it, so the pair stays
            # aligned - _clip_aoi alone would not know about the partner list.
            if aoi is not None:
                keep = [i for i, g in enumerate(geoms) if aoi.contains(g.centroid)]
                geoms = [geoms[i] for i in keep]
                raws = [raws[i] for i in keep]
                # A footprint whose centre is inside is kept WHOLE, so part of
                # a building on the boundary sits outside the drawn shape -
                # measured on an Ongole AOI, 11 of 47 footprints crossed it,
                # the worst by half of itself and 11 m at most. That is
                # deliberate: area_m2 and the floor count are measurements of
                # a building, and a roof cut down the middle by the operator's
                # pencil is a wrong measurement, not a tidier one. Ask for
                # `clip_aoi` and the geometry is cut to the shape instead, in
                # which case area_m2 means the part inside it.
                if clip_aoi:
                    cut = [(g.intersection(aoi), r.intersection(aoi))
                           for g, r in zip(geoms, raws)]
                    geoms = [g for g, _ in cut if g.geom_type == "Polygon"
                             and not g.is_empty]
                    raws = [(r if r.geom_type == "Polygon" and not r.is_empty
                             else g)
                            for g, r in cut if g.geom_type == "Polygon"
                            and not g.is_empty]
            # Is the thing we drew big enough to be a building at all.
            #
            # This runs before the repair, the attribution and the height
            # call, for the same reason the repair does: a footprint about to
            # be dropped should not cost a survey lookup or a DSM call. See
            # buildings.MIN_BUILDING_M2 for where the two numbers come from -
            # both are measured against the department's own 48,968 records,
            # and together they cost about one recorded building in a hundred.
            #
            # Dropped here rather than inside the detector so the count is
            # reportable: "the model found 67 things and 14 of them were too
            # small to be buildings" is a statement an operator can check,
            # while a quieter threshold inside the extractor is not.
            if geoms and (min_bldg_m2 > 0 or min_bldg_w > 0):
                kept = []
                for g, r in zip(geoms, raws):
                    per = float(g.length) or 1.0
                    if g.area < min_bldg_m2:
                        small_tally["too_small"] = small_tally.get("too_small", 0) + 1
                        continue
                    if (4.0 * g.area / per) < min_bldg_w:
                        small_tally["too_narrow"] = small_tally.get("too_narrow", 0) + 1
                        continue
                    kept.append((g, r))
                geoms = [g for g, _ in kept]
                raws = [r for _, r in kept]

            # Before anything is attributed or measured: a footprint that is
            # about to be dropped should not cost a survey lookup or a DSM
            # call, and its ward must not be handed to the row after it.
            # Previously written footprints near this window are passed in as
            # fixed, outranking everything new, so a roof cut in half by a
            # window seam is mended too - the overlap is resolved against what
            # is already on disk, not only within the window.
            if geoms and want_repair:
                import changehisup as CH
                keep_n = len(geoms)
                wb = shapely.box(*shapely.total_bounds(geoms)).buffer(2.0)
                near = [g for g in written if g.intersects(wb)]
                fixed, _sc, rep = CH.repair(
                    geoms + near,
                    scores=[g.area for g in geoms] + [1e12] * len(near),
                    min_area_m2=core_m2)
                sel = [(i, g) for i, g in zip(rep["index"], fixed) if i < keep_n]
                geoms = [g for _, g in sel]
                raws = [raws[i] for i, _ in sel]
                for k in ("duplicate", "contained", "cut", "sliver", "invalid"):
                    if rep.get(k):
                        repair_tally[k] = repair_tally.get(k, 0) + rep[k]
                written.extend(geoms)
            if geoms:
                props = [{"area_m2": round(g.area, 2),
                          "n_vertices": len(g.exterior.coords) - 1} for g in geoms]
                # The SOP's confidence score: the detector's own number for
                # this footprint, rejoined after selection so that reading it
                # cannot change what was selected.
                for pr, c in zip(props, _instance_confidence(geoms, scored, wt)):
                    pr["confidence"] = c
                # A footprint with the issued attributes on it is a different
                # object to a footprint: it has a ward, a use and - where it
                # matches a surveyed record - a building and parcel id, so it
                # can be counted by zone and compared with what the ULB holds.
                # Where it matches nothing, it says so, and that is the
                # discrepancy the SOP is really asking for.
                attrs = _detected_attrs(geoms, src.crs, survey_ctx, estates_ctx,
                                        roads=roads_ctx, source_date=epoch_date,
                                        mint_from=total)
                heights = _measure_heights(geoms, src.crs, want=want_height,
                                           epoch=height_epoch)
                if heights is not None:
                    measured += sum(1 for h in heights
                                    if h.get("height_m") is not None)
                for k, pr in enumerate(props):
                    if heights is not None:
                        h = heights[k]
                        pr["height_m"] = h.get("height_m")
                        pr["mean_height_m"] = h.get("mean_height_m")
                        pr["measurement_quality"] = h.get("quality")
                        # Which surface answered, and how to read it. Every
                        # footprint carries both, so a reader never has to
                        # know which run produced it to know what the number
                        # means.
                        pr["height_epoch"] = height_epoch
                        pr["height_report_as"] = h_report
                        if h_basis:
                            pr["height_basis"] = h_basis
                        if h_step:
                            pr["height_step_m"] = h_step
                        n_st = FC.floors_from_height(h.get("height_m"))
                        if (n_st is not None
                                and h.get("quality") not in (None, "error",
                                                             "low_pixels")):
                            pr["storeys"] = int(round(n_st))
                    if attrs is None:
                        continue
                    a = attrs.iloc[k]
                    # Coerced to the issued types here rather than only in the
                    # handover, so the live stream, the GeoJSON download and
                    # the shapefile all agree: WARD_NO is 36, not 36.0, and
                    # TFLOR is 2, not 2.0. An operator reading the map and an
                    # evaluator reading the .dbf must see the same value.
                    pr.update(DM.coerce_record(a.to_dict(), DM.BUILDINGS))
                    # TFLOR is the issued floor count. For a footprint that
                    # matched a record it is the surveyed number, already
                    # copied above; for one that did not, it can only come
                    # from the measurement, and only where that measurement
                    # is good enough to support a count.
                    if pr.get("TFLOR") in (None, "") and heights is not None:
                        h = heights[k]
                        if h.get("quality") not in (None, "error", "low_pixels"):
                            # NOT `n`: that is this run's window count, which
                            # _prog divides by. Rebinding it here set the
                            # denominator to a floor count, so the bar reached
                            # 100% on the first measured roof and sat there
                            # while the remaining windows ran.
                            nfl = FC.floors_from_height(h.get("height_m"))
                            pr["TFLOR"] = None if nfl is None else int(round(nfl))
                    for f in ("record_match", "matched_bld_id", "area_m2_recorded",
                              "area_delta_m2", "lu_class", "lu_source",
                              "attr_source", "ulb_name", "source_date"):
                        v = a[f]
                        pr[f] = None if v is None or v != v else v
                    use_tally[pr.get("lu_class") or "unknown"] = \
                        use_tally.get(pr.get("lu_class") or "unknown", 0) + 1
                    if pr.get("record_match") == DM.UNRECORDED:
                        unrecorded += 1
                sink.add("buildings", geoms, props)
                if collect is not None:
                    collect.extend(geoms)
                _emit_live(out_dir, geoms, raws, src.crs, done, props, live)
                total += len(geoms)
            _prog(done / n)

    if progress_span is None:
        _phase(job["id"], "finishing - writing results")
    stats = {"features": {"buildings": total}, "windows": n, "gsd": gsd,
             "scales": scales, "min_votes": min_votes, "regularized": want_reg,
             "data_model": "GIS-DATAMODEL / Buildings"}
    if use_suite:
        stats["thresholds"] = {"bldg_thresh": bldg_thresh,
                               "score_hi": score_hi, "score_lo": score_lo,
                               "conf": suite_conf if suite_conf is not None
                               else "module default"}
    stats["min_size"] = {
        "min_area_m2": min_bldg_m2,
        "min_width_m": min_bldg_w,
        "dropped": dict(small_tally),
        "n_dropped": sum(small_tally.values()),
        "note": ("A footprint smaller than %.0f m2, or narrower than %.1f m "
                 "across, is not reported as a building. Measured against "
                 "the department's 48,968 surveyed buildings, those two "
                 "floors exclude 1.03%% and 0.43%% of real records "
                 "respectively - the detector's own floor of 3.15 m2 "
                 "excluded four of them, which is why wall corners and shed "
                 "fragments were coming through."
                 % (min_bldg_m2, min_bldg_w)),
    } if (min_bldg_m2 > 0 or min_bldg_w > 0) else {"state": "off"}
    if want_repair:
        if shadow_tally:
            stats["shadow_filter"] = dict(
                shadow_tally,
                note="Footprints rejected by the v2 satellite package's own "
                     "filter: cast shadow read as a roof, tree canopy or "
                     "crop, and masks that are not building-shaped. What "
                     "survives is snapped to 90 degrees.")
        stats["overlap_repair"] = dict(
            repair_tally,
            note=("Footprints are one per building: a roof returned by two "
                  "chips is kept once, and where two outlines share ground "
                  "the smaller gives up the shared strip. Areas in this "
                  "layer can therefore be added together."))
    if use_tally:
        stats["by_land_use"] = dict(sorted(use_tally.items(), key=lambda kv: -kv[1]))
        stats["land_use_note"] = (
            "Recorded use where the footprint matches a 2017 survey record. "
            "Otherwise inferred: industrial where it sits inside a notified "
            "estate, else the commonest building use among surveyed buildings "
            "within 60 m. Every feature says which, in lu_source.")
    if survey_ctx is not None and total:
        stats["record_check"] = {
            "detected": total,
            "unrecorded": unrecorded,
            "matched": total - unrecorded,
            "note": ("A footprint sharing at least half of the smaller area "
                     "with a surveyed building is treated as that building "
                     "and inherits its record. The rest are buildings the "
                     "2017 survey does not hold - a list to verify, not a "
                     "finding, because the survey is eight years older than "
                     "the imagery."),
        }
    if want_height and total:
        stats["height"] = {
            "measured": measured, "of": total,
            "epoch": height_epoch or "the server's default surface",
            "note": ("Measured against %s - the elevation survey matching "
                     "this imagery's own date, not whichever one the server "
                     "happens to default to. TFLOR is the surveyed floor "
                     "count where the footprint matched a record, and a "
                     "calibrated estimate from that surface otherwise. "
                     "Footprints under tree cover return no height and are "
                     "left without a count rather than given a guessed one."
                     % (height_epoch or "the server's default surface")),
        }
    elif total:
        # Say why, rather than leaving the panel to infer it from silence.
        # "No surface of this vintage is served", "the caller turned heights
        # off" and "the DSM machine is off" need different things done about
        # them, and reporting the first for all three sent me hunting a
        # missing 2017 surface that was registered and ready the whole time.
        if height_epoch:
            note = ("No heights: this run did not ask for them. A surface "
                    "matching this imagery (%s) is available - re-run with "
                    "height: true to measure against it." % height_epoch)
        else:
            note = ("No heights: this host serves no elevation survey "
                    "matching %s imagery of %s. Register one in the height "
                    "server's epochs.json, or pass height_epoch to measure "
                    "against a survey of another date deliberately."
                    % (img.get("kind") or "this", _epoch_year(img) or "this date"))
        stats["height"] = {
            "measured": 0, "of": total, "epoch": height_epoch, "note": note,
        }
    # Drone footprints straightened and regularised from the drone image
    # itself - local-server/align_buildings.py, the same code the 5 km run was
    # corrected with. Only for a drone run of its own (not an epoch inside a
    # change job), and `align: false` skips it. The raw detection is kept
    # beside the result as results.before-align.gpkg.
    if (hisup_variant == "drone" and total and params_override is None
            and params.get("align", True) not in (False, 0, "false", "none")):
        _phase(job["id"], "straightening and regularising the outlines")
        try:
            stats["align"] = _align_drone(out_dir / "results.gpkg", img["cog_path"])
        except Exception as e:                                 # noqa: BLE001
            stats["align"] = {"error": str(e)[:200]}
            print("[align] %s: %s" % (job["id"], e), flush=True)
    return {"layers": sink.counts, "stats": stats, "crs": out_crs}


def _align_drone(gpkg, ortho):
    """Run align_buildings.apply on a finished drone result, in place."""
    import importlib.util
    import shutil
    import pyogrio
    src = Path(__file__).resolve().parents[2] / "local-server" / "align_buildings.py"
    spec = importlib.util.spec_from_file_location("align_buildings", src)
    AB = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(AB)
    gpkg = Path(gpkg)
    raw = gpkg.with_name("results.before-align.gpkg")
    shutil.copy2(gpkg, raw)
    df = pyogrio.read_dataframe(raw, layer="buildings")
    out, n = AB.apply(df, ortho, log=lambda *a, **k: None)
    tmp = gpkg.with_name("results.gpkg.writing")
    if tmp.exists():
        tmp.unlink()
    pyogrio.write_dataframe(out, tmp, layer="buildings", driver="GPKG")
    os.replace(tmp, gpkg)
    return {"changed": n.get("changed"), "turned": n.get("turned"),
            "regularised": n.get("regularised"), "left": n.get("would_overlap", 0) + n.get("image_agrees", 0),
            "note": "Outlines off their neighbours turned to the roof-edge direction in the drone "
                    "image; irregular and stair-stepped outlines rebuilt square-cornered, keeping at "
                    "least 92% of what was detected; no two outlines overlap. The raw detection is "
                    "kept as results.before-align.gpkg. Every building says what was done in angle_note."}


# ── task: roadnet (DINOv3 road extraction over an area) ──────────
# A road is one continuous thing that runs through many windows, which makes it
# the opposite of a building for assembly purposes. HiSup can decide each
# window independently and keep whatever is centred there, because a footprint
# lives in one place. A carriageway does not: regularizing window by window
# would smooth each fragment towards a different centreline and leave a visible
# kink at every seam, which is exactly the blobbiness this model is here to
# avoid. So the probability is accumulated into one AOI-wide raster first, and
# the geometry is extracted from that raster once, at the end.
ROADNET_MAXPIX = int(os.environ.get("ROADNET_MAX_PIXELS", str(80_000_000)))


def _run_roadnet(job, img, out_dir, version=None, *, params_override=None,
                 progress_span=None, phase=None):
    """Extract the road network over an area of a registered orthomosaic.

    Road change calls this once per epoch, so the network it differences is
    the same network the map draws rather than a second extractor that drifts
    from it - the same weights, the same threshold, the same three stages.
    `progress_span` maps this run's 0..1 onto a slice of the parent job's bar
    and `phase` names the epoch in the message, exactly as the building
    equivalent does; neither changes a pixel of what the model sees.
    """
    import roadnet as R
    import roadreg

    params = (job.get("params") or {}) if params_override is None else params_override
    _plo, _phi = progress_span or (0.0, 1.0)

    def _prog(v):
        v = max(0.0, min(1.0, float(v)))
        _progress(job["id"], _plo + v * (_phi - _plo))

    if phase:
        _phase(job["id"], phase)

    want_reg = bool(params.get("regularize", True))
    # "neat" is the road package's own third stage - render_roads.py, ported
    # in roadneat.py - and it is the default for both drone and satellite.
    # "smooth" and "corridor" regularize the MASK, which is a different and
    # older idea: it smooths whatever shape the model drew, including the
    # places where the model drew a field. "neat" rebuilds the surface from
    # the measured centreline network instead, so a road is a road's width
    # wide and nothing else is drawn at all.
    mode = str(params.get("reg_mode") or "neat")
    if not want_reg:
        mode = "none"
    if mode not in ("neat", "corridor", "smooth", "none"):
        raise ValueError("reg_mode must be neat, corridor, smooth or none "
                         f"(got {mode})")
    thr = float(params.get("threshold") or R.THRESH)
    work = float(params.get("work_gsd_m") or R.WORK_GSD)

    with rasterio.open(img["cog_path"]) as src:
        native = abs(src.transform.a)
        if not src.crs or not src.crs.is_projected:
            raise ValueError("this area tool needs a projected raster (metre CRS)")
        scale = max(work / native, 1.0)
        W, H = int(src.width / scale), int(src.height / scale)
        T = src.transform * Affine.scale(scale)
        gsd = abs(T.a)

        aoi = _aoi_in_crs(params.get("aoi"), src.crs)
        if aoi is not None and aoi.is_empty:
            raise ValueError("the drawn area is empty")

        win = int(params.get("window") or 1024)
        step = win - 2 * OVERLAP
        cells = _aoi_cells(aoi, T, W, H, win, step)
        if not cells:
            raise ValueError("the drawn area does not overlap this imagery")

        # Work in the AOI's own pixel box rather than the whole mosaic, so the
        # accumulator is the size of what was drawn and not of Ongole.
        bx0 = min(c[0] for c in cells)
        by0 = min(c[1] for c in cells)
        bx1 = max(c[0] + c[2] for c in cells)
        by1 = max(c[1] + c[3] for c in cells)
        bw, bh = bx1 - bx0, by1 - by0
        if bw * bh > ROADNET_MAXPIX:
            raise ValueError(
                f"that area is {bw * bh / 1e6:.0f} megapixels at {gsd:.2f} m/px, "
                f"over the {ROADNET_MAXPIX / 1e6:.0f} MP limit for one road job. "
                f"Draw a smaller area, or raise work_gsd_m.")

        acc = np.zeros((bh, bw), np.float32)
        wsum = np.zeros((bh, bw), np.float32)
        n, done = len(cells), 0
        db.update_job(job["id"], stats={"windows": n, "gsd": gsd, "mode": mode})

        for (x, y, w, h) in cells:
            if _cancelled(job["id"]):
                return None
            src_win = Window(x * scale, y * scale, w * scale, h * scale)
            rgb, valid = _read_rgb(src, src_win, w, h)
            done += 1
            if valid.mean() < 0.02:
                _prog(0.85 * done / n)
                continue
            prob = _on_gpu(job["id"], lambda: R.probability(rgb, version, gsd=gsd))
            prob = np.asarray(prob, np.float32)
            prob[~valid] = 0.0
            # What this window saw, drawn while the rest of the area is read.
            #
            # A preview and not a result: the surface this task publishes is
            # rebuilt at the end from the measured centreline network over the
            # whole AOI, which no single window can anticipate. This is the
            # raw mask at the operator's own threshold - useful to watch, and
            # replaced the moment the real geometry exists.
            _live_mask(out_dir, prob >= thr, T * Affine.translation(x, y),
                       src.crs, "roads", done, aoi)
            # Feather the window edges so neighbouring windows blend instead of
            # meeting at a step that would survive thresholding as a notch.
            fy = np.minimum(np.arange(h), h - 1 - np.arange(h)).astype(np.float32)
            fx = np.minimum(np.arange(w), w - 1 - np.arange(w)).astype(np.float32)
            edge = max(1.0, OVERLAP / 2.0)
            wgt = np.outer(np.clip(fy / edge, 0.02, 1.0), np.clip(fx / edge, 0.02, 1.0))
            acc[y - by0:y - by0 + h, x - bx0:x - bx0 + w] += prob * wgt
            wsum[y - by0:y - by0 + h, x - bx0:x - bx0 + w] += wgt
            _prog(0.85 * done / n)

        prob = acc / np.maximum(wsum, 1e-6)
        del acc, wsum
        # Outside the drawn polygon is not an answer, so cut before the
        # geometry is built - a corridor half inside the AOI would otherwise be
        # smoothed using pixels the operator did not ask about.
        #
        # The cut is applied to the PROBABILITY, not just to the threshold
        # mask. The geometry chain below reads `prob`, so clipping only `mask`
        # left every road drawn from `prob` free to run outside the drawn area:
        # the operator saw results in ground they had not asked about. Windows
        # are tiled on a grid, so the accumulator's box is always larger than
        # the polygon - there is always something out there to draw.
        if aoi is not None:
            from rasterio.features import rasterize as _rz
            bt = T * Affine.translation(bx0, by0)
            inside = _rz([(aoi, 1)], out_shape=(bh, bw), transform=bt, fill=0,
                         dtype="uint8").astype(bool)
            prob = np.where(inside, prob, 0.0).astype(np.float32)

        mask = prob >= thr

        _prog(0.9)

        # Geometry from the project's own ortho_roads.py chain when the
        # DINOv3 model produced the raster: skeleton graph, clean, bridge the
        # gaps that lie on predicted road, then width from edge-to-edge cross
        # sections of the predicted surface. It is measurably better geometry
        # than thresholding and regularizing a mask - it measures each road's
        # width instead of imposing one - but every distance in it is in
        # pixels at roadnet_arch.RES, so it only applies when the raster was
        # built at that resolution.
        # The recorded network behind every corridor we are about to draw.
        # Read once, roads only: a road job has no use for the building
        # survey, and that read is the expensive one.
        bt = T * Affine.translation(bx0, by0)
        ctx_aoi = aoi
        if ctx_aoi is None:
            from rasterio.transform import array_bounds as _ab
            ctx_aoi = shapely.box(*_ab(bh, bw, bt))
        roads_ctx = _use_context(ctx_aoi, src.crs, need=("roads",))[2]
        epoch_date = img.get("captured")

        # The geometry stage belongs to the DINOv3 UPerNet lineage, not to one
        # checkpoint of it: v3 is v2 fine-tuned, same architecture and same
        # output. Testing the version STRING was a trap - naming the next
        # checkpoint v3dino silently turned the whole of roadnet_post off and
        # left road jobs emitting raw mask polygons that still looked
        # plausible. Test the family instead, so a new checkpoint keeps it.
        #
        # It is NOT gated on resolution any more. It used to require the
        # raster to be at roadnet_arch.RES, which only the drone ortho ever
        # is, so satellite silently fell back to the older mask-regularizing
        # path: the same area came out smooth from drone imagery and blobby
        # from satellite. ortho_roads.py reads the pixel size off the file and
        # derives every distance from it, so the chain works at any of the
        # 10-35 cm it accepts; `gsd` is how it gets told.
        ver = (version or R.DEFAULT_VERSION)
        use_post = ver.endswith("dino") and mode != "none"
        if use_post:
            import roadnet_post as _RP
            # With "neat" the cleaning rules run once, inside roadneat, in the
            # script's own order (noding first, then 0a-0c). Letting the first
            # stage tidy as well would apply the same three rules twice, on a
            # network that has not been noded yet.
            neat = mode == "neat"
            L, S = _RP.centrelines(prob, bt, src.crs, thresh=thr, gsd=gsd,
                                   tidy=not neat)
            applied = "ortho_roads"
            if neat and len(L):
                import roadneat as _RN
                try:
                    Ln, Sn = _RN.neaten(
                        L, crs=src.crs,
                        window_m=float(np.hypot(bh, bw) * gsd),
                        caps=str(params.get("caps") or "flat"),
                        smooth=bool(params.get("smooth_bends", False)),
                        snap=bool(params.get("snap_widths", False)),
                        junction=float(params.get("junction_m")
                                       or _RN.JUNCTION))
                    if len(Ln):
                        L, S, applied = Ln, Sn, "ortho_roads+render_roads"
                    else:
                        print("[roadnet] neat render produced nothing; "
                              "keeping the first stage's geometry", flush=True)
                except Exception as e:
                    # The first stage's output is already a usable result.
                    # Losing the run because the renderer tripped would be a
                    # worse outcome than a slightly blobbier road.
                    print("[roadnet] neat render failed, keeping the first "
                          "stage: %s: %s" % (type(e).__name__, e), flush=True)
            # Junctions: the road package's own last step (fix_junctions.py,
            # taken as delivered). A wide road came out as several centrelines
            # at a junction - triangles, zig-zags, a strip per short piece; this
            # draws a main road as one strip straight through its junctions,
            # runs side roads on until they meet it, and takes widths away from
            # the swollen junction surface. Same weights, same earlier stages.
            # On any failure the render above is kept: it is a usable result.
            # OFF unless asked for (junctions: true): the operator found the
            # roads without it better on 2026-12-23, so the default is the
            # earlier render and this is a choice beside it.
            if len(L) and params.get("junctions", False) in (True, 1, "true", "on"):
                try:
                    import fix_junctions as _FJ
                    C, P = _FJ.fix_junctions(
                        L[["geometry", "width_m"]].copy(),
                        log=lambda *a: print("[roadnet] junctions:", *a, flush=True))
                    if len(C):
                        C = C.copy()
                        C["length_m"] = C.geometry.length
                        L = C
                        if len(P):
                            S = P
                        applied += "+fix_junctions"
                except Exception as e:
                    print("[roadnet] junction step failed, keeping the render: "
                          "%s: %s" % (type(e).__name__, e), flush=True)
            # Zeroing the probability outside the AOI is not enough on its own.
            # A centreline that runs along the boundary is re-centred on the
            # middle of its road and then simplified, which can nudge a point
            # over; and the road SURFACE is that centreline buffered by its
            # measured width, so a road on the edge spills half its width into
            # ground nobody asked about. Measured on the Ongole 2026 test area:
            # 1.33 % of surface area and 0.38 % of centreline length were
            # outside the drawn polygon before this clip. Clip the geometry,
            # and recompute the numbers from what is left, so the reported
            # area and length describe what was actually drawn.
            L, S = _clip_roads_to_aoi(L, S, aoi)
            sink = _Sink(out_dir / "results.gpkg", src.crs)
            m_surf = m_cl = 0
            if len(S):
                conf = _feature_confidence(list(S.geometry), prob, bt)
                sprops = [{"area_m2": round(g.area, 2),
                           "confidence": c,
                           "REMARKS": "extracted road surface"}
                          for g, c in zip(S.geometry, conf)]
                m_surf = _road_attrs(list(S.geometry), src.crs, roads_ctx,
                                     sprops, source_date=epoch_date)
                sink.add("roads", list(S.geometry), sprops)
            if len(L):
                # The width comparison belongs here and nowhere else: this is
                # the only output that measures a width per feature, from
                # edge-to-edge cross sections of the predicted surface.
                cconf = _feature_confidence(list(L.geometry), prob, bt)
                cprops = [{"length_m": float(a), "width_m": float(b),
                           "RD_LEN": round(float(a), 2),
                           "confidence": c,
                           "REMARKS": "extracted centreline"}
                          for a, b, c in zip(L["length_m"], L["width_m"], cconf)]
                m_cl = _road_attrs(list(L.geometry), src.crs, roads_ctx,
                                   cprops, width_key="width_m",
                                   source_date=epoch_date)
                sink.add("road_centrelines", list(L.geometry), cprops)
            _prog(1.0)
            return {"layers": sink.counts,
                    "stats": {"features": {"roads": int(len(S)), "centrelines": int(len(L))},
                              "windows": n, "gsd": gsd, "threshold": thr,
                              "regularize": mode, "applied": applied,
                              "road_area_m2": round(float(S.area.sum()), 1) if len(S) else 0.0,
                              "centreline_km": round(float(L["length_m"].sum()) / 1000, 3) if len(L) else 0.0,
                              "median_width_m": round(float(L["width_m"].median()), 2) if len(L) else None,
                              "data_model": _road_summary(roads_ctx, m_surf, len(S),
                                                          m_cl, len(L), cprops if len(L) else [])}}

        polys, lines, how = roadreg.regularize_roads(mask, gsd, mode=mode)

        sink = _Sink(out_dir / "results.gpkg", src.crs)
        geoms, props = [], []
        for g in polys:
            if g.is_empty or g.geom_type != "Polygon":
                continue
            ring = _pix_to_map(np.asarray(g.exterior.coords, float), bt)
            holes = [_pix_to_map(np.asarray(r.coords, float), bt) for r in g.interiors]
            try:
                mg = shapely.Polygon(ring, holes)
            except Exception:
                continue
            if mg.is_empty or not mg.is_valid:
                mg = mg.buffer(0)
            if mg.is_empty or mg.geom_type != "Polygon":
                continue
            # The mask was cut to the AOI, but "smooth" rounds the boundary
            # afterwards and a rounded corner can bulge a few pixels past it.
            if aoi is not None:
                mg = mg.intersection(aoi)
                if mg.is_empty or mg.geom_type != "Polygon":
                    continue
            geoms.append(mg)
            props.append({"area_m2": round(mg.area, 2),
                          "REMARKS": "extracted road surface"})
        m_surf = m_cl = 0
        if geoms:
            for pr, c in zip(props, _feature_confidence(geoms, prob, bt)):
                pr["confidence"] = c
            m_surf = _road_attrs(geoms, src.crs, roads_ctx, props,
                                 source_date=epoch_date)
            sink.add("roads", geoms, props)

        cls, cprops = [], []
        for ln in lines:
            pts = _pix_to_map(np.asarray(ln.coords, float), bt)
            if len(pts) >= 2:
                g = shapely.LineString(pts)
                if aoi is not None:
                    g = g.intersection(aoi)
                    if g.is_empty or g.geom_type != "LineString" or g.length <= 2:
                        continue
                cls.append(g)
                # No measured width on this path - the regularizer imposes one
                # rather than measuring it - so the recorded width is reported
                # and nothing is compared against it.
                cprops.append({"length_m": round(g.length, 2),
                               "RD_LEN": round(g.length, 2),
                               "REMARKS": "extracted centreline"})
        if cls:
            for pr, c in zip(cprops, _feature_confidence(cls, prob, bt)):
                pr["confidence"] = c
            m_cl = _road_attrs(cls, src.crs, roads_ctx, cprops,
                               source_date=epoch_date)
            sink.add("road_centrelines", cls, cprops)

        _prog(1.0)
        total_m2 = float(sum(g.area for g in geoms))
        total_km = float(sum(g.length for g in cls)) / 1000.0

    return {"layers": sink.counts,
            "stats": {"features": {"roads": len(geoms), "centrelines": len(cls)},
                      "windows": n, "gsd": gsd, "threshold": thr,
                      "regularize": mode, "applied": how,
                      "road_area_m2": round(total_m2, 1),
                      "centreline_km": round(total_km, 3),
                      "data_model": _road_summary(roads_ctx, m_surf, len(geoms),
                                                  m_cl, len(cls), cprops)}}


# ── task: pothole ────────────────────────────────────────────────
def _run_pothole(job, img, out_dir):
    """YOLO road damage over a whole orthomosaic, kept to roads.

    * Only windows that touch a (buffered) OSM road are read at all — fields and plots
      are skipped outright, which is most of a municipal area.
    * Every detection is scored against a road mask = OSM carriageway ∪ SegFormer road
      class; `on_road` = at least `min_overlap` of the box on road.
    * Ground-size check from the GSD: potholes ~0.15-4 m, cracks up to ~25 m.
    Off-road / implausible detections are stored too (on_road = 0) so they can be
    inspected, but the map shows on_road = 1 only.
    """
    import pothole as ph
    import inference as seg
    import roads
    from main import MODEL_

    params = job.get("params") or {}
    conf = float(params.get("conf", 0.25))
    road_filter = params.get("road_filter", True)
    min_overlap = float(params.get("min_overlap", 0.3))
    use_seg = params.get("seg_roads", True)
    win, ov = POTHOLE_WINDOW, 256
    step = win - 2 * ov
    totals, kept_n, off_n = {}, 0, 0

    with rasterio.open(img["cog_path"]) as src:
        sink = _Sink(out_dir / "results.gpkg", src.crs)
        gsd = abs(src.transform.a) if src.crs.is_projected else (img.get("gsd_m") or 0.05)
        W, H = src.width, src.height
        # This task has no drawn polygon - it runs the whole orthomosaic - so
        # the survey read is bounded by the imagery instead. One read for the
        # job, which a run measured in windows can afford.
        ctx_aoi = _aoi_in_crs(params.get("aoi"), src.crs)
        if ctx_aoi is None:
            try:
                ctx_aoi = shapely.box(*src.bounds)
            except Exception:
                ctx_aoi = None
        survey_ctx, _est, roads_ctx = _use_context(
            ctx_aoi, src.crs, need=("survey", "roads")) if ctx_aoi is not None \
            else (None, None, None)
        ph_date = img.get("captured")
        placed = 0
        # An area job (Mapping page) passes the drawn polygon: only its
        # windows are read and only detections inside it are kept. A whole
        # mosaic job passes none and runs everything, as before.
        aoi_poly = _aoi_in_crs(params.get("aoi"), src.crs)
        if aoi_poly is not None and gsd > 0.15:
            raise ValueError("Road damage needs drone imagery: at %.2f m a pixel, a "
                             "pothole is only a few pixels wide. Choose a drone "
                             "image in the Imagery box." % gsd)

        road_polys = None
        if road_filter:
            road_polys = roads.buffered_roads(roads.osm_roads(img["bounds"], img["id"]), src.crs)
            print(f"[pothole] {len(road_polys)} OSM road polygons for {img['id']}", flush=True)
            # Roads segmented from THIS imagery (a finished segment/fusion job) line up with the
            # pixels exactly — OSM can be 5-10 m off. Use both.
            rj = params.get("roads_job")
            if rj:
                own = roads.job_roads(rj, src.crs)
                if own is not None and len(own):
                    road_polys = gpd.GeoDataFrame(geometry=list(road_polys.geometry) + list(own.geometry), crs=src.crs)
                    print(f"[pothole] + {len(own)} road polygons from segmentation job {rj}", flush=True)

        windows = [(x, y) for y in _grid(H, win, step) for x in _grid(W, win, step)]
        if aoi_poly is not None:
            cells = _aoi_cells(aoi_poly, src.transform, W, H, win, step)
            if not cells:
                raise ValueError("the drawn area does not overlap this imagery")
            windows = [(x, y) for (x, y, _w, _h) in cells]
        # Same tiling as the other runners: the last grid position is shifted
        # back to the raster edge, so a fixed `ov` band there reaches under
        # its neighbour's and a pothole in between is reported twice.
        xcore = _core_offsets(_grid(W, win, step), win, ov)
        ycore = _core_offsets(_grid(H, win, step), win, ov)
        if road_filter and road_polys is not None and len(road_polys):
            # only windows that touch a road (plus 20 m, for unmapped spurs SegFormer may find)
            from shapely.geometry import box as _box
            union_idx = road_polys.sindex
            keep = []
            for (x, y) in windows:
                w_, h_ = min(win, W - x), min(win, H - y)
                x0, y0 = src.transform * (x, y)
                x1, y1 = src.transform * (x + w_, y + h_)
                b = _box(min(x0, x1) - 20, min(y0, y1) - 20, max(x0, x1) + 20, max(y0, y1) + 20)
                if len(union_idx.query(b, predicate="intersects")):
                    keep.append((x, y))
            print(f"[pothole] {len(keep)}/{len(windows)} windows touch a road — the rest are skipped", flush=True)
            windows = keep

        n = len(windows)
        for done, (x, y) in enumerate(windows, 1):
            if _cancelled(job["id"]):
                return None
            w_, h_ = min(win, W - x), min(win, H - y)
            rgb, valid = _read_rgb(src, Window(x, y, w_, h_), w_, h_)
            if valid.mean() < 0.02:
                _progress(job["id"], done / n)
                continue
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            wt = src.transform * Affine.translation(x, y)
            boxes, confs, clss = _on_gpu(job["id"], lambda: ph._detect(bgr, conf))
            road = None
            if road_filter and len(boxes):
                road = roads.osm_mask(road_polys, wt, (h_, w_))
                if use_seg:
                    try:
                        road |= _on_gpu(job["id"], lambda: roads.seg_road_mask(rgb, gsd, MODEL_(), seg))
                    except Exception as e:   # SegFormer is a helper here, never a blocker
                        print("[pothole] seg road mask skipped:", e, flush=True)
            cx0, cy0 = (0 if x == 0 else xcore.get(x, ov)), (0 if y == 0 else ycore.get(y, ov))
            cx1, cy1 = (w_ if x + w_ >= W else w_ - ov), (h_ if y + h_ >= H else h_ - ov)
            geoms, props = [], []
            for (x1, y1, x2, y2), c, k in zip(boxes, confs, clss):
                mx, my = (x1 + x2) / 2, (y1 + y2) / 2
                if not (cx0 <= mx < cx1 and cy0 <= my < cy1):
                    continue
                name = ph.NAMES[int(k)]
                is_pothole = name in ph.POTHOLE
                size_m = max(x2 - x1, y2 - y1) * gsd
                size_ok = (0.15 <= size_m <= 4.0) if is_pothole else (0.2 <= size_m <= 25.0)
                overlap = roads.box_overlap(road, x1, y1, x2, y2) if road is not None else 1.0
                on_road = int(overlap >= min_overlap and size_ok)
                if aoi_poly is not None and not on_road:
                    # An area run draws and counts what it stores, so the
                    # off-road and wrong-size boxes are only counted here.
                    off_n += 1
                    continue
                ring = _pix_to_map([(x1, y1), (x2, y1), (x2, y2), (x1, y2), (x1, y1)], wt)
                if aoi_poly is not None and not aoi_poly.intersects(shapely.Polygon(ring)):
                    continue
                geoms.append(shapely.Polygon(ring))
                props.append({"class_name": name, "label": ph.LABELS.get(name, name), "is_pothole": int(is_pothole),
                              "confidence": round(float(c), 4), "on_road": on_road,
                              "road_overlap": round(overlap, 3), "size_m": round(size_m, 2), "size_ok": int(size_ok)})
                if on_road:
                    kept_n += 1
                    lbl = ph.LABELS.get(name, name)
                    totals[lbl] = totals.get(lbl, 0) + 1
                else:
                    off_n += 1
            placed += _place_attrs(geoms, src.crs, survey_ctx, roads_ctx,
                                   props, source_date=ph_date)
            sink.add("road_damage", geoms, props)
            # Only the defects that passed the road filter are drawn. The
            # rejected ones are kept in the GeoPackage for audit, which is a
            # different purpose from showing an operator where to send a
            # crew, and a preview that drew both would be read as a count.
            _live_geoms(out_dir, [g for g, pr in zip(geoms, props)
                                  if pr.get("on_road")],
                        src.crs, "road_damage", done)
            _progress(job["id"], done / n)

    return {"layers": sink.counts,
            "stats": {"counts": totals, "on_road": kept_n, "filtered_off_road": off_n, "conf": conf,
                      "road_filter": bool(road_filter), "min_overlap": min_overlap,
                      "placed": placed,
                      "place_note": ("Every detection carries the ULB, ward, "
                                     "locality and road of the surveyed "
                                     "buildings around it, and the date of "
                                     "the imagery, so a defect can be issued "
                                     "to the ward that has to repair it.")}}


# ── task: landcover ──────────────────────────────────────────────
# Classes worth having as vectors. The other four (unknown, bareland,
# rangeland, agriculture) are wide background regions whose polygons would be
# enormous and are read far better as the raster overlay, so they stay in
# classes.tif only. Add a name here and it starts coming out in the GeoPackage.
#
# EMPTY ON PURPOSE. Land cover is a raster product: every pixel gets one of
# nine classes, and the class map shows all nine. Vectorising turned that into
# outlines of four classes with anything under 20 m^2 dropped, so rangeland,
# agriculture, bareland and developed vanished entirely and a field full of
# rangeland drew as blank ground - the map looked like the model had found
# almost nothing, when it had in fact classified every pixel.
#
# Pass vectorize: ["building", "road"] (or any class names) on the job to get a
# GeoPackage as well; the raster is written either way.
LANDCOVER_VECTOR = ()


def _lc_preview_colours():
    """The land-cover palette, as the server itself writes it."""
    try:
        import landcover as lc
        return {c: lc.PALETTE_HEX[c][0] for c in lc.CLASSES}
    except Exception:
        return {}


class _Lazy(dict):
    """The palette is wanted inside a window loop and the module that holds it
    is imported by the task, not at start-up - so it is read on first use and
    kept."""

    def __init__(self, load):
        super().__init__()
        self._load = load
        self._done = False

    def get(self, k, default=None):
        if not self._done:
            self._done = True
            self.update(self._load() or {})
        return dict.get(self, k, default)


LC_PREVIEW_COLOURS = _Lazy(_lc_preview_colours)
# Below this a polygon is a speck of class noise, not a feature. 20 m^2 is a
# small shed at this resolution; dropping it keeps the GeoPackage usable
# instead of carrying tens of thousands of single-blob artefacts.
LANDCOVER_MIN_AREA_M2 = 20.0
# Memory for the AOI-wide probability stack: nine float16 channels plus a
# float32 weight plane, per pixel. The road job's equivalent ceiling is in
# megapixels; this one is in megabytes because nine channels is what makes it
# bite, and the message can then name the remedy in the same units.
LANDCOVER_MAX_MB = int(os.environ.get("LANDCOVER_JOB_MAX_MB", "900"))
# Past this the job gives up instead of coarsening further. The backbone was
# pretrained on 0.6 m imagery, so 1 m is already beyond where it earns its
# keep; a request needing coarser than this wants a smaller AOI, not a worse
# answer.
LANDCOVER_MAX_GSD = float(os.environ.get("LANDCOVER_MAX_GSD", "1.0"))
# How far inside the survey's nodata edge to stop trusting the answer. 16 px
# is 3.2 m at the 0.20 m working grid - about the distance over which black
# padding in the window still pulls the global-pooled context around.
LANDCOVER_EDGE_PX = int(os.environ.get("LANDCOVER_EDGE_PX", "16"))
# A pixel this dark in every band carries no signal, whatever the alpha band
# claims. Imagery that has been warped, re-tiled or clipped often arrives with
# black fill that is flagged VALID, and the classifier reads black as water
# with high confidence - which is how a dry tank bed came back as "25.6 ha of
# water gained". Dropping these costs nothing real: genuine open water in
# shadow still sits well above this in at least one band.
LANDCOVER_BLACK_MAX = int(os.environ.get("LANDCOVER_BLACK_MAX", "6"))


def _drop_black(rgb, valid):
    """Mark near-black fill as invalid, regardless of the alpha band."""
    if LANDCOVER_BLACK_MAX <= 0:
        return valid
    dark = rgb.max(axis=2) <= LANDCOVER_BLACK_MAX
    return valid & ~dark if dark.any() else valid


def _read_road_epoch(gpkg):
    """Read back one epoch's road surface and centrelines.

    The epoch runs are not re-implemented here: each one writes the same
    results.gpkg the map reads, and this reads that file. So the network
    compared is byte-for-byte the network the single-epoch model publishes -
    which is the whole point of running the extractor twice rather than
    writing a second one.
    """
    import geopandas as gpd

    surf, cl, props = [], [], []
    if not gpkg.exists():
        return surf, cl, props
    # gpd.list_layers, not fiona.listlayers: this environment reads vectors
    # through pyogrio and has no fiona at all, so importing it failed the job
    # after both epochs had already run - the expensive half done and thrown
    # away for a module that was never there.
    try:
        names = set(gpd.list_layers(str(gpkg))["name"])
    except Exception:                                         # noqa: BLE001
        return surf, cl, props
    if "roads" in names:
        g = gpd.read_file(str(gpkg), layer="roads")
        if len(g):
            surf = list(g.to_crs(g.crs).geometry)
    if "road_centrelines" in names:
        g = gpd.read_file(str(gpkg), layer="road_centrelines")
        if len(g):
            cl = list(g.geometry)
            drop = {"geometry"}
            props = [{k: v for k, v in row.items() if k not in drop}
                     for row in g.to_dict("records")]
    return surf, cl, props


def _run_roadchange(job, img, out_dir):
    """Road network change across two epochs.

    The same extractor, the same weights and the same three stages as the
    single-date road product, run once per epoch and then differenced. Nothing
    about the model changes; what changes is that two dates are read.

    Roads are not objects, so the comparison is not the instance matching the
    building product uses - see changeroads for why, and for why a finding is
    attributed to a 25 m piece of centreline rather than to a whole road.
    """
    import changeroads as CR
    import geopandas as gpd

    params = job.get("params") or {}
    other_id = params.get("imagery_id_b")
    if not other_id:
        raise ValueError("road change needs two epochs: pass imagery_id_b")
    other = db.get_imagery(other_id)
    if not other or other["status"] != "ready":
        raise ValueError("the second epoch (%s) is not ready" % other_id)
    if other["id"] == img["id"]:
        raise ValueError("both epochs are the same imagery")

    ya, yb = _epoch_year(img), _epoch_year(other)
    if ya and yb and ya != yb:
        t1, t2 = (img, other) if ya < yb else (other, img)
        order = "capture date (%s then %s)" % (min(ya, yb), max(ya, yb))
    else:
        t1, t2 = img, other
        order = "the order given (dates not readable)"
    print("[roadchange] epochs resolved by %s: T1=%s T2=%s"
          % (order, t1["name"], t2["name"]), flush=True)

    with rasterio.open(t2["cog_path"]) as s2:
        if not s2.crs or not s2.crs.is_projected:
            raise ValueError("this tool needs a projected raster (metre CRS)")
        aoi = _aoi_in_crs(params.get("aoi"), s2.crs)
        px_m = float(abs(s2.transform.a))
        crs_b = s2.crs
    if aoi is None or aoi.is_empty:
        raise ValueError("draw an area first - comparing two whole scenes is "
                         "not something you want to wait for")

    db.update_job(job["id"], stats={"model": "roadchange", "gsd": px_m})
    _progress(job["id"], 0.03)

    # Each epoch keeps its own working resolution: the road model reads a
    # drone epoch at its own scale and a satellite epoch at its own, which is
    # the same thing the single-date product does. Resampling one to the
    # other's grid to make them "comparable" would hand the model imagery it
    # has not been trained on.
    base = {k: v for k, v in params.items()
            if k not in ("imagery_id_b", "seg_m", "cover", "widen_m",
                         "min_run_m")}

    d1, d2 = out_dir / "epoch_t1", out_dir / "epoch_t2"
    d1.mkdir(parents=True, exist_ok=True)
    d2.mkdir(parents=True, exist_ok=True)

    _phase(job["id"], "finding the roads on the earlier date")
    r1 = _run_roadnet(job, t1, d1, params_override=dict(base),
                      progress_span=(0.03, 0.47),
                      phase="earlier date (%s)" % (ya or t1["name"]))
    if r1 is None:
        return None
    _phase(job["id"], "finding the roads on the later date")
    r2 = _run_roadnet(job, t2, d2, params_override=dict(base),
                      progress_span=(0.47, 0.90),
                      phase="later date (%s)" % (yb or t2["name"]))
    if r2 is None:
        return None

    # The recall pass on the earlier date, and why road change needs one.
    #
    # The comparison assumes the detector sees both epochs equally well. It
    # does not. Measured on one AOI: 3.527 km of centreline found on the 2017
    # satellite against 6.480 km on the 2026 - the network did not double, the
    # older imagery is hazier and the model finds less of it. Nearly three
    # kilometres of "new road" was the detector, not the city.
    #
    # So the earlier date is read a SECOND time at a much lower threshold.
    # That output is never published and is not the t1 network anybody sees;
    # it exists only to answer "was there a road here at all", and
    # over-detection is the point. A t2 segment counts as new only when it is
    # absent from the careful read AND from the eager one.
    #
    # Exactly the device building change already uses, for exactly the same
    # failure - see RECALL_PARAMS.
    want_recall = params.get("recall", True)
    recall_thr = float(params.get("recall_threshold") or 0.18)
    surf_recall = []
    if want_recall and str(want_recall).lower() not in ("false", "0", "none"):
        _phase(job["id"], "second look at the earlier date")
        dr = out_dir / "epoch_t1_recall"
        dr.mkdir(parents=True, exist_ok=True)
        try:
            rc = dict(base)
            rc["threshold"] = recall_thr
            # No regularizer: this read is a question, not a product, and
            # rebuilding a tidy network from it would cost minutes to make
            # something nobody looks at look nicer.
            rc["regularize"] = False
            rc["reg_mode"] = "none"
            rr = _run_roadnet(job, t1, dr, params_override=rc,
                              progress_span=(0.90, 0.96),
                              phase="second look at %s" % (ya or t1["name"]))
            if rr is not None:
                surf_recall, _cl, _p = _read_road_epoch(dr / "results.gpkg")
        except Exception as e:                                # noqa: BLE001
            print("[roadchange] recall pass unavailable (%s: %s); new road "
                  "will include anything the first read missed"
                  % (type(e).__name__, str(e)[:120]), flush=True)

    _phase(job["id"], "comparing the two networks")
    surf_a, cl_a, pa = _read_road_epoch(d1 / "results.gpkg")
    surf_b, cl_b, pb = _read_road_epoch(d2 / "results.gpkg")

    # Both epochs were written in EPSG:4326 by the sink, so they are put back
    # on the later epoch's metre grid before anything is measured - a length
    # or a width in degrees is not a number anybody wants.
    def _to_metres(geoms):
        if not geoms:
            return []
        g = gpd.GeoSeries(geoms, crs=4326).to_crs(crs_b)
        return list(g.geometry)

    surf_a, cl_a = _to_metres(surf_a), _to_metres(cl_a)
    surf_b, cl_b = _to_metres(surf_b), _to_metres(cl_b)
    surf_recall = _to_metres(surf_recall)

    same_platform = (str(t1.get("kind") or "").lower()
                     == str(t2.get("kind") or "").lower())
    if not same_platform:
        print("[roadchange] epochs are different platforms (%s vs %s): width "
              "change will not be reported"
              % (t1.get("kind"), t2.get("kind")), flush=True)

    recs, cstats = CR.detect(
        cl_a, cl_b, surf_a, surf_b, props_a=pa, props_b=pb,
        surface_a_recall=surf_recall,
        same_platform=same_platform,
        shift_hint=_image_shift(t1, t2, params),
        seg_m=float(params.get("seg_m") or CR.SEG_M),
        cover=float(params.get("cover") or CR.COVER),
        widen_m=float(params.get("widen_m") or CR.WIDEN_M),
        min_run_m=float(params.get("min_run_m") or CR.MIN_RUN_M))

    # One layer per verdict, named so the data server files them under the
    # right heading when the GeoPackage is published to the layer folder.
    sink = _Sink(out_dir / "results.gpkg", crs_b)
    # Two layers per verdict: the carriageway AREA and the centreline.
    #
    # The surface is written first and under the plain name, because that is
    # what the map draws and what answers "how much road" - a hairline over a
    # 12 m highway and over a 3 m lane look identical, and the difference is
    # the whole question. The centreline keeps the measured width as an
    # attribute so the two never disagree.
    LAYER = {"new": "new_roads", "extended": "extended_roads",
             "demolished": "demolished_roads", "widened": "widened_roads"}
    REMARK = {
        "new": "carriageway where none ran on the earlier date",
        "extended": "an existing road carried further than it went before",
        "demolished": "carriageway on the earlier date, gone on the later",
        "widened": "the same road, measurably wider",
    }
    counts = {}
    for verdict, layer in LAYER.items():
        rows = [r for r in recs if r["change"] == verdict]
        if not rows:
            continue
        props = []
        for r in rows:
            d = {k: v for k, v in r.items()
                 if k not in ("geometry", "surface")}
            # Assigned, not setdefault: the segment inherits REMARKS from the
            # centreline it was cut from, which reads "extracted centreline"
            # and is true of the source and useless on a finding. REMARKS is
            # a department field and has to describe what was found here.
            d["REMARKS"] = REMARK[verdict]
            d["change_type"] = verdict
            d["epoch_t1"] = str(ya or t1["name"])
            d["epoch_t2"] = str(yb or t2["name"])
            props.append(d)
        surfaces = [r["surface"] for r in rows]
        if any(not g.is_empty for g in surfaces):
            sink.add(layer, surfaces, [dict(d) for d in props])
        sink.add(layer + "_centrelines", [r["geometry"] for r in rows],
                 [dict(d) for d in props])
        counts[verdict] = len(rows)

    # The centrelines stay in the GeoPackage - QGIS and the exports want
    # them - but they are taken OUT of the reported layer list, because the
    # map draws every layer it is given and was drawing the surface and the
    # line for the same finding on top of each other. 340 features where
    # there were 170 findings, rendered as overlapping stripes across the
    # whole network.
    sink.counts = {k: v for k, v in sink.counts.items()
                   if not k.endswith("_centrelines")}

    _progress(job["id"], 1.0)
    stats = dict(cstats)
    stats.update({
        "model": "roadchange",
        "gsd": px_m,
        "features": {LAYER[k]: v for k, v in counts.items()},
        "area_m2": {LAYER[k]: round(sum(r["area_m2"] for r in recs
                                        if r["change"] == k), 1)
                    for k in counts},
        "epochs": {"t1": {"name": t1["name"], "year": ya, "kind": t1.get("kind")},
                   "t2": {"name": t2["name"], "year": yb, "kind": t2.get("kind")}},
        "order": order,
        "method": "vector",
        "note": ("Both dates were read by the same road extractor at the same "
                 "threshold, so a difference here is a difference in the "
                 "imagery. Findings are per %g m of centreline: a road "
                 "extended at one end reports only the extension."
                 % stats.get("segment_m", CR.SEG_M)),
    })
    return {"layers": sink.counts, "stats": stats, "crs": crs_b}


def _run_landcover(job, img, out_dir):
    """9-class land cover over a drawn area or a whole mosaic.

    Built the way _run_roadnet is, and for the same reason. The obvious
    approach - classify each window, keep its centre, write it - leaves a
    straight seam everywhere two windows meet, and this head makes that worse
    than most: its PPM branch global-average-pools the whole window, so every
    pixel's answer depends on what else was in frame. Two neighbouring windows
    with different overall content therefore disagree slightly about the same
    ground, and butting their argmaxes together turns that disagreement into a
    ruled line across the map.

    So the class PROBABILITIES are accumulated into one AOI-wide stack with
    feathered window edges, and the argmax is taken once, at the end. Nothing
    is ever cut and re-joined, so there is nothing to show a join. The vectors
    come out of that same single raster, which also means a building that
    crossed an old window boundary is now one polygon rather than two.

    Pixels near the imagery's nodata edge are dropped rather than trusted: a
    window straddling the edge of the survey has black in frame, that black is
    in the global pooling, and the resulting band of confidently-wrong class
    along the border was the most visible artefact in the first version.
    """
    import landcover as lc

    params = job.get("params") or {}
    want_vectors = params.get("vectorize")
    if want_vectors is None:
        names = list(LANDCOVER_VECTOR)
    elif want_vectors in (False, 0, "none", []):
        names = []
    else:
        names = [str(n) for n in want_vectors if str(n) in lc.CLASSES]
    min_area = float(params.get("min_area_m2") or LANDCOVER_MIN_AREA_M2)
    # Which specialist models refine their own class on this run.
    #
    # They are most of the cost: on a 1024 px window at 20 cm this model's
    # own tiling is 0.96 s and the building and road specialists another
    # 3.4 s. A run reporting only water needs neither - measured over dense
    # built-up, a tank shoreline and mixed road, the water class comes back
    # identical with and without them, not one pixel different, at 4.5
    # times the speed.
    #
    # On for everything else. That deliberately includes water CHANGE,
    # which decides encroachment against recession by asking what replaced
    # the water - a question about these very classes. It runs its own pass
    # and is untouched by this.
    spec_want = params.get("specialists")
    if spec_want is None:
        _keep = params.get("only_classes")
        if _keep:
            _keep = [_keep] if isinstance(_keep, str) else list(_keep)
            if not ({"building", "road", "developed"} & set(_keep)):
                spec_want = []

    with rasterio.open(img["cog_path"]) as src:
        native = abs(src.transform.a)
        if not src.crs or not src.crs.is_projected:
            raise ValueError("this area tool needs a projected raster (metre CRS)")
        aoi = _aoi_in_crs(params.get("aoi"), src.crs)
        if aoi is not None and aoi.is_empty:
            raise ValueError("the drawn area is empty")

        win = int(params.get("window") or 1024)
        step = win - 2 * OVERLAP
        ncls = len(lc.CLASSES)
        asked = float(params.get("work_gsd_m") or 0) or lc.WORK_GSD
        fixed_gsd = bool(params.get("work_gsd_m"))

        # Work out the grid, and if the accumulator would not fit the memory
        # budget, COARSEN rather than refuse.
        #
        # Refusing was the first version and it was wrong in practice: a drawn
        # AOI is rarely axis-aligned, so its bounding box can be several times
        # its own area - a 1.28 km^2 rotated rectangle came out as an 87
        # megapixel box, 1.9 GB, and every such run failed outright. The
        # operator sees "only small areas work" and has no idea why.
        #
        # Coarsening is sound here: this backbone was pretrained on 0.6 m
        # imagery, and 0.20 m was chosen as the finest useful setting, not a
        # required one - so dropping to 0.3 or 0.4 m on a big AOI costs little
        # and is reported rather than done silently. An explicit work_gsd_m is
        # honoured as a floor; only the automatic default gets coarsened.
        target, note = asked, None
        for _ in range(8):
            scale = max(target / native, 1.0)
            W, H = int(src.width / scale), int(src.height / scale)
            T = src.transform * Affine.scale(scale)
            gsd = abs(T.a)
            cells = _aoi_cells(aoi, T, W, H, win, step)
            if not cells:
                raise ValueError("the drawn area does not overlap this imagery")
            bx0 = min(c[0] for c in cells)
            by0 = min(c[1] for c in cells)
            bx1 = max(c[0] + c[2] for c in cells)
            by1 = max(c[1] + c[3] for c in cells)
            bw, bh = bx1 - bx0, by1 - by0
            need_mb = bw * bh * (ncls * 2 + 4) / 1e6
            if need_mb <= LANDCOVER_MAX_MB or fixed_gsd:
                break
            # sqrt because memory goes with area; 1.08 of slack so one pass is
            # usually enough instead of creeping up on the budget.
            target = target * math.sqrt(need_mb / LANDCOVER_MAX_MB) * 1.08
            if target > LANDCOVER_MAX_GSD:
                raise ValueError(
                    f"that area needs a working resolution coarser than "
                    f"{LANDCOVER_MAX_GSD:.2f} m/px to fit {LANDCOVER_MAX_MB} MB, "
                    f"which is past the point where this model is useful. Draw a "
                    f"smaller area.")
            note = ("area too large at %.2f m/px - classified at %.2f m/px instead"
                    % (asked, target))

        if need_mb > LANDCOVER_MAX_MB:
            raise ValueError(
                f"that area is {bw * bh / 1e6:.0f} megapixels at {gsd:.2f} m/px, which "
                f"needs {need_mb:.0f} MB and the limit is {LANDCOVER_MAX_MB} MB. "
                f"work_gsd_m was given explicitly so it was not coarsened - drop it "
                f"to let the job pick a resolution that fits, or draw a smaller area.")
        if note:
            print("[landcover] " + note, flush=True)
            db.update_job(job["id"], message=note)

        # float16: argmax is invariant to the shared scale factor, so the
        # accumulator never has to be normalised, and half precision costs
        # nothing that matters while halving the footprint.
        acc = np.zeros((ncls, bh, bw), np.float16)
        wsum = np.zeros((bh, bw), np.float32)
        n, done = len(cells), 0
        db.update_job(job["id"], stats={"windows": n, "gsd": gsd, "model": "landcover"})

        for (x, y, w, h) in cells:
            if _cancelled(job["id"]):
                return None
            src_win = Window(x * scale, y * scale, w * scale, h * scale)
            rgb, valid = _read_rgb(src, src_win, w, h)
            valid = _drop_black(rgb, valid)
            done += 1
            if valid.mean() < 0.02:
                _progress(job["id"], 0.85 * done / n)
                continue

            # gsd, not lc.WORK_GSD: a big AOI is coarsened above, and the
            # specialist models have to be told the scale they are handed or
            # they quietly read the tile at the wrong ground resolution.
            p = np.asarray(_on_gpu(job["id"],
                                   lambda: lc.probabilities(
                                       rgb, gsd, specialists=spec_want)),
                           np.float32)

            # Trust nothing within LANDCOVER_EDGE_PX of the survey's edge. On a
            # window with no nodata in it this erosion is a no-op, so interior
            # windows are untouched.
            v = valid
            if LANDCOVER_EDGE_PX > 0 and not valid.all():
                v = cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8),
                              iterations=LANDCOVER_EDGE_PX).astype(bool)

            # Linear ramp in from each window edge, as the road job does, so
            # neighbours cross-fade instead of meeting at a step.
            fy = np.minimum(np.arange(h), h - 1 - np.arange(h)).astype(np.float32)
            fx = np.minimum(np.arange(w), w - 1 - np.arange(w)).astype(np.float32)
            edge = max(1.0, OVERLAP / 2.0)
            wgt = np.outer(np.clip(fy / edge, 0.02, 1.0), np.clip(fx / edge, 0.02, 1.0))
            wgt = wgt * v

            # This window's own argmax, drawn while the rest of the area is
            # classified.
            #
            # Provisional by construction: the published map is the argmax of
            # probabilities accumulated across every window with feathered
            # edges, taken once at the end, which is the whole reason this task
            # is built the way it is. A per-window argmax shows seams that the
            # finished raster does not have, and can disagree with it near a
            # window boundary. It is a view of progress, replaced by the
            # server's own tiles the moment the job is done.
            _live_classes(out_dir, p.argmax(0).astype(np.uint8) * v,
                          lc.CLASSES, LC_PREVIEW_COLOURS,
                          T * Affine.translation(x, y), src.crs, done, aoi)

            sy, sx = y - by0, x - bx0
            acc[:, sy:sy + h, sx:sx + w] += (p * wgt).astype(np.float16)
            wsum[sy:sy + h, sx:sx + w] += wgt
            _progress(job["id"], 0.85 * done / n)

        lab = acc.argmax(0).astype(np.uint8)
        # The model's own probability for the class it picked, per pixel.
        # Taken here because `acc` is freed on the next line and this is the
        # only confidence this task will ever have - the SOP asks every
        # generated feature for one. `acc` holds probability times window
        # weight, so dividing by the weight is what turns it back into a
        # probability; the argmax above needs no such division, the weight
        # being the same for every class at a pixel.
        top = np.take_along_axis(acc, lab[None].astype(np.intp),
                                 axis=0)[0].astype(np.float32)
        del acc
        with np.errstate(divide="ignore", invalid="ignore"):
            conf_px = np.where(wsum > 1e-6, top / np.maximum(wsum, 1e-6),
                               0.0).astype(np.float32)
        del top
        lab[wsum <= 1e-6] = 0            # never looked at, or entirely eroded
        del wsum

        bt = T * Affine.translation(bx0, by0)
        # Outside the drawn polygon is not an answer. Cutting here, before the
        # geometry, is what makes the raster areas and the vector areas agree.
        if aoi is not None:
            inside = geometry_mask([aoi], out_shape=(bh, bw), transform=bt,
                                   invert=True, all_touched=True)
            lab = np.where(inside, lab, 0).astype(np.uint8)
            del inside

        # One class only, for a product that is about one thing.
        #
        # Water detection is this model with everything but `water` set
        # aside: the same weights, the same pass, the same pixels - which is
        # the point, because water CHANGE is already computed from this
        # class and a separate detector would let the two disagree about
        # where a tank is.
        only = params.get("only_classes")
        if only:
            keep = {lc.CLASSES.index(n) for n in
                    ([only] if isinstance(only, str) else only)
                    if n in lc.CLASSES}
            if keep:
                lab = np.where(np.isin(lab, list(keep)), lab, 0).astype(np.uint8)

        _progress(job["id"], 0.9)

        prof = dict(driver="GTiff", width=bw, height=bh, count=1, dtype="uint8",
                    crs=src.crs, transform=bt, tiled=True, blockxsize=512,
                    blockysize=512, compress="deflate", nodata=0, BIGTIFF="IF_SAFER")
        with rasterio.open(out_dir / "classes.tif", "w", **prof) as dst:
            dst.write(lab, 1)
            # Its own colour table, so it opens already styled in QGIS instead
            # of as a grey 0-8 ramp someone has to classify by hand.
            dst.write_colormap(1, {i: tuple(lc.COLORMAP[i]) for i in range(ncls)})

        counts = np.bincount(lab.ravel(), minlength=ncls)
        px_area = abs(bt.a * bt.e)

        # Vectorised once, from the finished raster: a shape that used to be
        # split across two windows is now a single polygon.
        sink = _Sink(out_dir / "results.gpkg", src.crs)
        # Read once for every class, not once per class: the survey is the
        # expensive load and a land-cover run can write nine layers.
        survey_ctx, _est, roads_ctx = _use_context(aoi, src.crs,
                                                   need=("survey", "roads"))
        lc_date = img.get("captured")
        placed = 0
        totals = {}
        for name in names:
            cls = lc.CLASSES.index(name)
            m = (lab == cls).astype(np.uint8)
            if not m.any():
                continue
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            geoms = [shapely.geometry.shape(g)
                     for g, v in shapes(m, mask=m.astype(bool), transform=bt) if v == 1]
            geoms = [g.simplify(gsd * 0.75) for g in geoms if g.area >= min_area]
            geoms = [g for g in geoms if not g.is_empty]
            if geoms:
                props = [{"class": name, "area_m2": round(g.area, 2)}
                         for g in geoms]
                for pr, c in zip(props, _feature_confidence(geoms, conf_px, bt)):
                    pr["confidence"] = c
                placed += _place_attrs(geoms, src.crs, survey_ctx, roads_ctx,
                                       props, source_date=lc_date)
                sink.add(name, geoms, props)
                totals[name] = len(geoms)
        _progress(job["id"], 1.0)

    # Shares are of the classified pixels. Index 0 is everything outside the
    # drawn polygon as well as the model declining, so counting it would make
    # every share depend on the shape of the AOI's bounding grid.
    total_px = int(counts[1:].sum())
    return {
        "layers": sink.counts,
        "stats": {
            "model": "landcover",
            "work_gsd_m": gsd,
            "windows": n,
            "px_area_m2": px_area,
            "classified_px": total_px,
            "class_pixels": counts.tolist(),
            "class_percent": {c: round(100.0 * int(counts[i]) / max(1, total_px), 2)
                              for i, c in enumerate(lc.CLASSES) if i > 0},
            "class_area_m2": {c: round(int(counts[i]) * px_area, 1)
                              for i, c in enumerate(lc.CLASSES) if i > 0},
            "features": totals,
            "min_area_m2": min_area,
            "edge_drop_px": LANDCOVER_EDGE_PX,
            "blended": True,
            # This result IS the class raster. Said plainly, because the
            # panel decides whether to draw tiles or vectors from these
            # stats, and when the field was absent it had to guess - which
            # it got wrong in the one direction that leaves a finished run
            # with an empty map. Read off the disk rather than assumed, so
            # it stays true if this path ever stops writing one.
            "class_raster": (out_dir / "classes.tif").exists(),
            "method": "raster",
            "placed": placed,
            "place_note": ("Every patch carries the ULB, ward, locality and "
                           "road of the surveyed buildings around it, the "
                           "date of the imagery, and the model's own mean "
                           "probability for the class it was given. It "
                           "carries no building or parcel id: a patch of "
                           "land cover is not a building."),
        },
    }


# ── task: water change (two epochs) ──────────────────────────────
# Vector layers worth having: each is a place someone might be sent to look.
# "retained" is context, not a finding, so it stays in the raster only.
WATERCHANGE_VECTOR = ("encroached", "receded", "gained")


def _epoch_labels(path, crs, transform, W, H, cells, job, lc, weight_of, phase,
                  gsd=None, live=None):
    """Land-cover labels for one epoch, on a grid that is NOT its own.

    The two epochs have different CRSs and resolutions, so each is warped
    onto one shared grid before anything is classified. Differencing maps
    that are not aligned measures the misalignment - with a 0.3 m pixel and
    a 2 m registration error, a shoreline moves seven pixels and every one
    of them reads as change.

    Returns uint8 labels. The float16 probability stack is freed before the
    caller asks for the second epoch, so only one is ever resident.
    """
    from rasterio.vrt import WarpedVRT

    ncls = len(lc.CLASSES)
    acc = np.zeros((ncls, H, W), np.float16)
    wsum = np.zeros((H, W), np.float32)
    n, done = len(cells), 0

    with rasterio.open(path) as src0, WarpedVRT(
            src0, crs=crs, transform=transform, width=W, height=H,
            resampling=Resampling.average) as src:
        for (x, y, w, h) in cells:
            if _cancelled(job["id"]):
                return None
            # Not _read_rgb: it reads boundless, and a WarpedVRT refuses
            # that. The VRT is exactly this grid, so every window is inside
            # it and boundless was never needed.
            win_ = Window(x, y, w, h)
            idx = [1, 2, 3] if src.count >= 3 else [1, 1, 1]
            arr = src.read(idx, window=win_, out_shape=(3, h, w),
                           resampling=Resampling.average)
            valid = src.dataset_mask(window=win_, out_shape=(h, w),
                                     resampling=Resampling.nearest) > 0
            if arr.dtype != np.uint8:
                f = arr.astype(np.float32)
                sel = f[:, valid] if valid.any() else f.reshape(3, -1)
                lo, hi = np.percentile(sel, 2), np.percentile(sel, 98)
                arr = np.clip((f - lo) * 255.0 / max(hi - lo, 1e-6), 0, 255).astype(np.uint8)
            rgb = np.ascontiguousarray(arr.transpose(1, 2, 0))
            valid = _drop_black(rgb, valid)
            done += 1
            if valid.mean() < 0.02:
                _progress(job["id"], phase(done / n))
                continue
            # Every specialist, deliberately. This is the shared-grid pass
            # that water and vegetation change are built on, and their
            # verdict - encroachment against recession, what REPLACED the
            # water - is read from the building, road and developed
            # classes. Turning the specialists off here would change the
            # answer, not just the time.
            p = np.asarray(_on_gpu(job["id"], lambda: lc.probabilities(rgb, gsd)),
                           np.float32)
            v = valid
            if LANDCOVER_EDGE_PX > 0 and not valid.all():
                v = cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8),
                              iterations=LANDCOVER_EDGE_PX).astype(bool)
            wgt = weight_of(h, w) * v
            if live is not None:
                # The subject class as this window sees it, for the epoch
                # being read. Provisional for the same reason land cover's is -
                # the comparison is made from two whole-area argmaxes - and
                # grouped per epoch, so the later date's water replaces the
                # earlier date's on the map instead of being drawn over it.
                _live_classes(live["dir"], p.argmax(0).astype(np.uint8) * v,
                              lc.CLASSES, LC_PREVIEW_COLOURS,
                              transform * Affine.translation(x, y), crs, done,
                              live.get("aoi"), group=live["group"],
                              only=live.get("only"))
            acc[:, y:y + h, x:x + w] += (p * wgt).astype(np.float16)
            wsum[y:y + h, x:x + w] += wgt
            _progress(job["id"], phase(done / n))

    lab = acc.argmax(0).astype(np.uint8)
    del acc
    lab[wsum <= 1e-6] = 0
    del wsum
    return lab


def _run_waterquality(job, img, out_dir):
    """Water quality over detected water, for one Sentinel-2 date.

    Two stages, in this order, because each needs the other's answer:

      1. WHERE the water is, from the land-cover model on this host's own
         imagery - the same weights and the same class that water change is
         computed from, so the two can never disagree about a tank.
      2. WHAT the water looks like on the chosen date, from Sentinel-2 at
         10 m through the Copernicus service.

    Stage 1 is run on the local ortho rather than on Sentinel because 10 m
    is far too coarse to outline an urban tank: a 30 m pond is three pixels
    there and a hundred on the drone survey. Stage 2 has to be Sentinel
    because the red edge at 705 nm, where chlorophyll shows, is not in an
    RGB ortho at all - no amount of resolution substitutes for the band.

    The class raster this writes is the QUALITY grade, so the map draws
    quality over the water and the water polygons stay in the GeoPackage
    underneath it. Running it therefore gives the operator both layers,
    which is what asking for quality implies.
    """
    import sentinel
    import waterquality as wq

    params = dict(job.get("params") or {})
    date = str(params.get("date") or "").strip()
    if not date:
        raise ValueError(
            "water quality needs a date - pick one of the Sentinel-2 passes "
            "over this area.")
    window_days = int(params.get("window_days") or 0)

    if not sentinel.configured():
        raise ValueError(
            "this server has no Copernicus credentials, so water quality "
            "cannot be fetched. Set SH_CLIENT_ID and SH_CLIENT_SECRET on the "
            "node. Water detection on its own needs no credentials.")

    # ── stage 1: where the water is ──────────────────────────────────
    _phase(job["id"], "finding water")
    sub = dict(job)
    sub["params"] = dict(params, only_classes=["water"], vectorize=["water"])
    res = _run_landcover(sub, img, out_dir)
    if res is None:
        return None

    import numpy as np
    import rasterio
    from rasterio.warp import transform_bounds

    cls_path = out_dir / "classes.tif"
    if not cls_path.exists():
        raise ValueError("water detection produced no raster to grade")
    with rasterio.open(cls_path) as c:
        water_lab = c.read(1)
        prof = c.profile
        bt, bcrs = c.transform, c.crs
        bw, bh = c.width, c.height
    import landcover as lc
    water_id = lc.CLASSES.index("water")
    detected = water_lab == water_id
    px_area = abs(bt.a * bt.e)
    if not detected.any():
        # Not a failure. "No water here" is a finding, and a run that raises
        # instead leaves the operator unsure whether the model found nothing
        # or the service did.
        res = dict(res or {})
        # Into res["stats"], not onto res: the caller persists res["layers"]
        # and res["stats"] and drops everything else, so a key added at the
        # top level is written nowhere and the panel shows a finished run
        # with an empty legend.
        st = dict(res.get("stats") or {})
        st["quality"] = {"classes": [], "water_area_m2": 0.0}
        st["quality_note"] = ("no water was detected in this area, so there "
                              "was nothing to grade")
        st["date"] = date
        res["stats"] = st
        return res

    # ── stage 2: what it looks like on that date ─────────────────────
    _phase(job["id"], "reading Sentinel-2 for %s" % date)
    _progress(job["id"], 0.92)
    minx, miny, maxx, maxy = transform_bounds(
        bcrs, "EPSG:4326", *rasterio.transform.array_bounds(bh, bw, bt))
    # 10 m on the ground, capped: Sentinel Hub refuses a request over 2500 px
    # a side, and an AOI big enough to hit that is better served coarser than
    # not at all.
    sw = min(2500, max(16, int(round(abs(bt.a) * bw / 10.0))))
    sh = min(2500, max(16, int(round(abs(bt.e) * bh / 10.0))))
    start = end = date
    if window_days:
        from datetime import date as _d, timedelta
        d0 = _d.fromisoformat(date)
        start = (d0 - timedelta(days=window_days)).isoformat()
        end = (d0 + timedelta(days=window_days)).isoformat()
    arr, _meta = sentinel.process(
        wq.EVALSCRIPT, (minx, miny, maxx, maxy), crs="EPSG:4326",
        start=start, end=end, width=sw, height=sh, n_bands=wq.N_BANDS)

    ndti, ndci, ndwi, valid, scl = arr[0], arr[1], arr[2], arr[3], arr[4]
    if float((valid > 0.5).mean()) < 0.02:
        raise ValueError(
            "Sentinel-2 returned almost nothing usable for %s over this area "
            "- the pass was cloudy or there was no pass. Try another date, or "
            "widen the search with window_days." % date)

    # The two grids differ: the ortho is centimetres, Sentinel is 10 m. The
    # indices are resampled UP to the ortho grid rather than the water mask
    # resampled down, so the water outline stays the one the model drew and
    # only the colouring is coarse - which is honest about where each piece
    # of the answer came from.
    import cv2
    up = lambda a: cv2.resize(a, (bw, bh), interpolation=cv2.INTER_NEAREST)
    ndti_u, ndci_u, ndwi_u, valid_u = up(ndti), up(ndci), up(ndwi), up(valid)
    scl_u = up(scl)

    water = wq.water_mask(ndwi_u, valid_u, detected=detected)
    graded = wq.grade(ndti_u, ndci_u, water)
    # Detected water Sentinel could not grade is drawn grey ("not graded"),
    # not left blank: small ponds would otherwise leave an empty map.
    painted = np.where(detected & (graded == 0), wq.UNGRADED["id"], graded).astype(graded.dtype)

    prof.update(nodata=0)
    with rasterio.open(cls_path, "w", **prof) as dst:
        dst.write(painted, 1)
        dst.write_colormap(1, {i: tuple(v) for i, v in wq.colormap().items()})

    summary = wq.summarise(graded, px_area)
    res = dict(res or {})
    # Into res["stats"]: see the note on the no-water path above.
    st = dict(res.get("stats") or {})
    st["quality"] = summary
    st["indices"] = wq.indices_summary(ndti_u, ndci_u, water)
    conf = wq.confidence(scl_u, water)
    if conf:
        st["confidence"] = conf
    st["date"] = date
    st["date_range"] = [start, end]
    st["sentinel_px_m"] = 10
    st["graded_px"] = int((graded > 0).sum())
    st["detected_water_m2"] = round(float(detected.sum()) * px_area, 1)
    st["unreadable_water_m2"] = round(
        float((detected & (graded == 0)).sum()) * px_area, 1)
    if not st["graded_px"]:
        st["quality_note_short"] = (
            "Water found (%.0f m2), but every water body here is too small or "
            "obscured for Sentinel-2's 10 m pixels to grade - shown grey."
            % st["detected_water_m2"])
    st["quality_note"] = (
        "Water outlines come from the land-cover model on this host's own "
        "imagery; the grades come from Sentinel-2 at 10 m on %s. The grades "
        "are optical indicators of turbidity and chlorophyll, not a "
        "laboratory water quality index." % date)
    res["stats"] = st
    _progress(job["id"], 1.0)
    return res


def _run_waterchange(job, img, out_dir, kind="water"):
    """Two-epoch change for one land-cover class: water, buildings or green.

    Both epochs go through the same land-cover model on the same grid, so the
    comparison is symmetric. Using a better detector on only one epoch - NDWI
    on the one that happens to have a near-infrared band, say - would
    manufacture apparent change wherever the two methods simply disagree.

    `kind` only selects which class is the subject and what the outcomes are
    called. Everything else - the grid, the model, the filters, the vector
    output - is shared, which is why the three products agree with each other.
    """
    import landcover as lc
    import waterchange as wc
    import classchange as cc
    from rasterio.transform import from_origin

    spec = None if kind == "water" else cc.TARGETS[kind]

    params = job.get("params") or {}
    other_id = params.get("imagery_id_b")
    if not other_id:
        raise ValueError("%s change needs two epochs: pass imagery_id_b" % kind)
    other = db.get_imagery(other_id)
    if not other or other["status"] != "ready":
        raise ValueError("the second epoch (%s) is not ready" % other_id)
    if other["id"] == img["id"]:
        raise ValueError("both epochs are the same imagery")

    want_vectors = params.get("vectorize")
    # Retained is context, not a finding, so it is not vectorised for any
    # of the three; everything that actually changed is.
    default_vec = WATERCHANGE_VECTOR if spec is None else tuple(
        n for n in cc.names(kind) if n != "retained")
    names = (list(default_vec) if want_vectors is None
             else [] if want_vectors in (False, 0, "none", [])
             else [str(n) for n in want_vectors])
    min_area = float(params.get("min_area_m2") or LANDCOVER_MIN_AREA_M2)

    with rasterio.open(img["cog_path"]) as a0, rasterio.open(other["cog_path"]) as b0:
        if not a0.crs or not a0.crs.is_projected:
            raise ValueError("this tool needs a projected raster (metre CRS)")
        crs = a0.crs
        native = max(abs(a0.transform.a), abs(b0.transform.a))
        # The coarser epoch sets the floor: upsampling the coarser one would
        # invent detail and then attribute the invention to change.
        target = max(float(params.get("work_gsd_m") or 0) or lc.WORK_GSD, native)

        aoi = _aoi_in_crs(params.get("aoi"), crs)
        if aoi is None or aoi.is_empty:
            raise ValueError("draw an area first - comparing two whole scenes is "
                             "not something you want to wait for")
        bx0, by0, bx1, by1 = aoi.bounds

        win = int(params.get("window") or 1024)
        step = win - 2 * OVERLAP
        ncls = len(lc.CLASSES)

        for _ in range(8):
            W = max(1, int((bx1 - bx0) / target))
            H = max(1, int((by1 - by0) / target))
            need_mb = W * H * (ncls * 2 + 4) / 1e6
            if need_mb <= LANDCOVER_MAX_MB:
                break
            target *= math.sqrt(need_mb / LANDCOVER_MAX_MB) * 1.08
            if target > LANDCOVER_MAX_GSD:
                raise ValueError("that area needs a resolution coarser than %.2f m "
                                 "to fit %d MB - draw a smaller area"
                                 % (LANDCOVER_MAX_GSD, LANDCOVER_MAX_MB))
        T = from_origin(bx0, by1, target, target)
        px_area = target * target

        cells = []
        for yy in _grid(H, win, step):
            for xx in _grid(W, win, step):
                cells.append((xx, yy, min(win, W - xx), min(win, H - yy)))
        db.update_job(job["id"], stats={"windows": len(cells), "gsd": target,
                                        "model": "waterchange"})

        def weight_of(h, w):
            fy = np.minimum(np.arange(h), h - 1 - np.arange(h)).astype(np.float32)
            fx = np.minimum(np.arange(w), w - 1 - np.arange(w)).astype(np.float32)
            edge = max(1.0, OVERLAP / 2.0)
            return np.outer(np.clip(fy / edge, 0.02, 1.0), np.clip(fx / edge, 0.02, 1.0))

        # Which classes are worth drawing while the epochs are read: the
        # subject of this comparison, and nothing else. Showing all nine would
        # bury the one the operator is asking about.
        subject = ("water",) if spec is None else tuple(spec["target"])
        lab_a = _epoch_labels(img["cog_path"], crs, T, W, H, cells, job, lc,
                              weight_of, lambda f: 0.45 * f, gsd=target,
                              live={"dir": out_dir, "group": "epoch_t1",
                                    "aoi": aoi, "only": subject})
        if lab_a is None:
            return None
        lab_b = _epoch_labels(other["cog_path"], crs, T, W, H, cells, job, lc,
                              weight_of, lambda f: 0.45 + 0.45 * f, gsd=target,
                              live={"dir": out_dir, "group": "epoch_t2",
                                    "aoi": aoi, "only": subject})
        if lab_b is None:
            return None

    if spec is None:
        chg, stats = wc.compare(lab_a, lab_b, px_area,
                                params.get("min_water_m2"), params.get("min_change_m2"))
    else:
        chg, stats = cc.compare(kind, lab_a, lab_b, px_area,
                                params.get("min_water_m2"), params.get("min_change_m2"))
    del lab_a

    inside = geometry_mask([aoi], out_shape=(H, W), transform=T,
                           invert=True, all_touched=True)
    chg = np.where(inside, chg, 0).astype(np.uint8)
    del inside
    _progress(job["id"], 0.92)

    prof = dict(driver="GTiff", width=W, height=H, count=1, dtype="uint8", crs=crs,
                transform=T, tiled=True, blockxsize=512, blockysize=512,
                compress="deflate", nodata=0, BIGTIFF="IF_SAFER")
    with rasterio.open(out_dir / "classes.tif", "w", **prof) as dst:
        dst.write(chg, 1)
        cmap = wc.COLORMAP if spec is None else cc.colormap(kind)
        dst.write_colormap(1, {i: tuple(cmap[i]) for i in sorted(cmap)})

    sink = _Sink(out_dir / "results.gpkg", crs)
    # Where each change is. A water body someone has built into is acted on by
    # a ward officer, so the ward and locality are the first thing a reader of
    # one needs; the layer used to carry a class, an area and a sentence.
    survey_ctx, _est, roads_ctx = _use_context(aoi, crs,
                                               need=("survey", "roads"))
    # The later epoch, because a change is reported as of the date it was seen.
    wc_date = other.get("captured") or img.get("captured")
    placed = 0
    totals = {}
    by_name = ({wc.CHANGE[i][0]: i for i in sorted(wc.CHANGE)} if spec is None
               else {v[0]: i for i, v in spec["colours"].items()})
    for name in names:
        k = by_name.get(name)
        if k is None:
            continue
        m = (chg == k).astype(np.uint8)
        if not m.any():
            continue
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        geoms = [shapely.geometry.shape(g)
                 for g, v in shapes(m, mask=m.astype(bool), transform=T) if v == 1]
        geoms = [g.simplify(target * 0.75) for g in geoms if g.area >= min_area]
        # Back inside the drawn shape. The raster mask is `all_touched`, so a
        # boundary pixel only partly inside is kept whole, and simplifying
        # afterwards cuts corners outward as well - together they put about
        # 0.3 % of the reported area outside the polygon the operator drew.
        # Small, but the answer's boundary is the one they asked for.
        if aoi is not None:
            cut = []
            for g in geoms:
                g = g.intersection(aoi)
                if g.is_empty:
                    continue
                cut.extend(x for x in getattr(g, "geoms", [g])
                           if x.geom_type == "Polygon" and x.area >= min_area)
            geoms = cut
        geoms = [g for g in geoms if not g.is_empty]
        if geoms:
            props = [{"change": name, "area_m2": round(g.area, 2),
                      "note": (wc.CHANGE[k][3] if spec is None
                               else spec["notes"].get(k, ""))} for g in geoms]
            placed += _place_attrs(geoms, crs, survey_ctx, roads_ctx, props,
                                   source_date=wc_date)
            sink.add(name, geoms, props)
            totals[name] = len(geoms)
    _progress(job["id"], 1.0)

    counts = np.bincount(chg.ravel(), minlength=6)
    stats.update({
        "model": "waterchange" if spec is None else "%schange" % kind,
        "kind": kind,
        "work_gsd_m": target,
        "windows": len(cells),
        "epoch_a": {"id": img["id"], "name": img["name"]},
        "epoch_b": {"id": other["id"], "name": other["name"]},
        "change_pixels": counts.tolist(),
        "features": totals,
        "min_area_m2": min_area,
        "placed": placed,
        "place_note": ("Every change carries the ULB, ward, locality and road "
                       "of the surveyed buildings around it, and the date of "
                       "the later scene. It carries no confidence score: this "
                       "comparison is a threshold on spectral indices, not a "
                       "model that produces one, and a number invented here "
                       "would read as the model's."),
    })
    return {"layers": sink.counts, "stats": stats}


_EPOCH_DATE = re.compile(r"(19|20)\d{2}")


def _epoch_year(rec):
    """A year for an epoch, from its capture date or failing that its name.

    Only used to decide which of the two is the later one. Returns None when
    nothing in the record says, and the caller then trusts the order it was
    given rather than guessing.
    """
    for field in ("captured", "name"):
        v = rec.get(field)
        if not v:
            continue
        m = _EPOCH_DATE.search(str(v))
        if m:
            return int(m.group(0))
    return None


# How many footprints one height-change pass will measure. Each one is
# measured TWICE - once per epoch - so the real request count is double this.
# 6000 is about a minute against a local height server and well under the
# point where a drawn AOI gets there at all.
HC_MAX_FOOTPRINTS = int(os.environ.get("HC_MAX_FOOTPRINTS", "6000"))
# Unchanged buildings kept for calibration when the AOI is too big to measure
# whole. They are the only population the offset between the two surfaces can
# be measured from, so they are sampled rather than dropped.
HC_CALIB_SAMPLE = int(os.environ.get("HC_CALIB_SAMPLE", "1200"))


def _heightchange(job, gdf, t1, t2, year_t1, year_t2):
    """Height on both dates for the change polygons. -> (per_row, calib, meta).

    `per_row` is keyed by gdf index so the caller can attach the columns to
    whichever subset it is writing out; it is empty whenever nothing could be
    measured, and `meta` then says why in words a user can act on.

    The summary is deliberately NOT produced here. These rows are measured
    before the not-a-building filter runs - the filter needs them - so
    summarising at this point would count rejected detections as findings.
    The caller summarises what survives.

    Never raises on an unreachable height server: footprint change is the
    product and height change is an enrichment of it, exactly as height is an
    enrichment of detection. A dead DSM machine must not fail the job.
    """
    import buildings as B
    import height as H
    import heightchange as HC

    # Which elevation survey describes each date. Resolved from the capture
    # year and platform rather than assumed, because measuring a 2026 frame
    # against the 2022 drone flight would return a four-year-old height under
    # this year's label - the one failure mode that looks like a result.
    try:
        ep1 = H.epoch_for(year_t1, B.variant_for(t1.get("kind")), require=True)
        ep2 = H.epoch_for(year_t2, B.variant_for(t2.get("kind")), require=True)
    except RuntimeError as e:
        return {}, None, {"state": "unavailable", "detail": str(e)}
    if not ep1 or not ep2:
        avail = ", ".join("%s (%s)" % (e.get("key"), e.get("year"))
                          for e in H.epochs()) or "none"
        return {}, None, {"state": "no_epoch",
                          "detail": "no elevation survey matches %s (%s) or "
                                    "%s (%s). This server holds: %s"
                                    % (t1["name"], year_t1, t2["name"],
                                       year_t2, avail)}
    if ep1 == ep2:
        return {}, None, {"state": "same_epoch",
                          "detail": "both dates resolve to the %s elevation "
                                    "survey, so there is no height change to "
                                    "measure" % ep1}

    # Both surveys have to be able to see a storey before a storey is
    # reported. The drone mosaic on this host is 3 m and cannot, so a pair
    # that lands on it is refused with a pointer to the machine that holds
    # the survey-grade pair, rather than answered from a surface that would
    # turn its own sampling noise into floor counts.
    by_key = {e.get("key"): e for e in H.epochs()}
    for ep in (ep1, ep2):
        ok, why = HC.epoch_usable(by_key.get(ep))
        if not ok:
            return {}, None, {"state": "epoch_unusable", "detail": why}

    # Which rows to measure. The three findings are always measured in full;
    # persistent buildings are what calibration needs, and are sampled when
    # measuring all of them would cost more than the finding is worth.
    find = gdf.index[gdf["change_type"] != "PERSISTENT"].tolist()
    pers = gdf.index[gdf["change_type"] == "PERSISTENT"].tolist()
    budget = max(0, HC_MAX_FOOTPRINTS - len(find))
    if len(pers) > min(budget, HC_CALIB_SAMPLE):
        keep = min(budget, HC_CALIB_SAMPLE)
        if keep <= 0:
            return {}, None, {"state": "too_many",
                              "detail": "%d change polygons in this area, past "
                                        "the %d one pass measures. Draw a "
                                        "smaller area."
                                        % (len(gdf), HC_MAX_FOOTPRINTS)}
        # An even stride, not a random draw: the offset between two surfaces
        # can vary across a scene, so the calibration sample has to be spread
        # over it rather than clustered wherever the rows happen to start.
        step = max(1, len(pers) // keep)
        pers = pers[::step][:keep]
    rows_idx = sorted(find + pers)
    if not rows_idx:
        return {}, None, {"state": "empty",
                          "detail": "no change polygons to measure"}

    sub = gdf.loc[rows_idx]
    wgs = sub.to_crs(4326)
    feats = [{"type": "Feature", "geometry": g.__geo_interface__, "properties": {}}
             for g in wgs.geometry]
    # The earlier surface is read where the EARLIER image shows the building.
    # The footprints here sit on the later image; the two dates are offset
    # (1.2 m on the Ongole pair), and reading the 2017 surface at the 2026
    # outline puts a strip of street into every roof - the building then
    # reads shorter in 2017 and "gains a floor" it never gained.
    feats_t1 = feats
    if "reg_dx_m" in sub.columns:
        from shapely import affinity as _aff
        moved = gpd.GeoSeries(
            [_aff.translate(g, -float(sx or 0.0), -float(sy or 0.0))
             for g, sx, sy in zip(sub.geometry, sub["reg_dx_m"], sub["reg_dy_m"])],
            crs=sub.crs).to_crs(4326)
        feats_t1 = [{"type": "Feature", "geometry": g.__geo_interface__,
                     "properties": {}} for g in moved]
    # And the roof edge is trimmed by at least what the alignment could not
    # remove, so the leftover offset falls in the trimmed strip.
    reg = gdf.attrs.get("registration") or {}
    eb = None
    if reg.get("residual_m"):
        eb = round(min(max(0.5, float(reg["residual_m"])), 1.5), 2)
    print("[bldgchange] measuring %d footprints against %s and %s"
          % (len(feats), ep1, ep2), flush=True)

    measured = {}
    for tag, ep in (("t1", ep1), ("t2", ep2)):
        # A fresh copy per epoch: enrich fills properties in place, and the
        # second call would otherwise overwrite the first epoch's answers.
        src = feats_t1 if tag == "t1" else feats
        batch = [{"type": "Feature", "geometry": f["geometry"], "properties": {}}
                 for f in src]
        batch, st = H.enrich(batch, epoch=ep, edge_buffer_m=eb)
        if st.get("state") in ("failed", "not_configured", "error"):
            return {}, None, {
                "state": "unavailable", "epoch_t1": ep1, "epoch_t2": ep2,
                "detail": "the %s heights could not be measured - the height "
                          "server said %s%s"
                          % (ep, st.get("state"),
                             ": " + st["detail"] if st.get("detail") else "")}
        measured[tag] = (batch, st)
        # Below the 0.90 detect_change reports once this hook returns, so
        # the bar never runs backwards.
        _progress(job["id"], 0.84 if tag == "t1" else 0.88)

    b1, s1 = measured["t1"]
    b2, s2 = measured["t2"]

    def _h(f):
        """-> (height, quality, pixel count). The pixel count is what lets a
        flat reading be told apart from a failed one - see
        heightchange.EMPTY_MIN_PIXELS."""
        p = f.get("properties") or {}
        v = p.get("height_m")
        return ((float(v) if isinstance(v, (int, float)) else None),
                p.get("quality"), p.get("n_pixels") or 0)

    h1 = [_h(f) for f in b1]
    h2 = [_h(f) for f in b2]

    # Calibrate on the buildings this same run called unchanged - the only
    # population whose true height delta is known to be about zero.
    pers_set = set(pers)
    pairs = [(h1[i][0], h2[i][0]) for i, ix in enumerate(rows_idx)
             if ix in pers_set
             and h1[i][1] in HC.USABLE and h2[i][1] in HC.USABLE]
    calib = HC.calibrate(pairs)
    print("[bldgchange] height calibration: %s" % calib["note"], flush=True)

    per_row = {}
    for i, ix in enumerate(rows_idx):
        row = HC.classify(gdf.at[ix, "change_type"], h1[i][0], h1[i][1],
                          h2[i][0], h2[i][1], calib,
                          px1=h1[i][2], px2=h2[i][2])
        row["height_epoch_t1"] = ep1
        row["height_epoch_t2"] = ep2
        per_row[ix] = row

    # What the server says about each surface, carried into the summary so
    # the caveat can be specific rather than generic.
    steps = {e["key"]: e.get("quantised_step_m") for e in H.epochs()}
    meta = {
        "state": "ok",
        "epoch_t1": ep1,
        "epoch_t2": ep2,
        "quantised": {k: steps.get(k) for k in (ep1, ep2) if steps.get(k)},
        "measured_rows": len(rows_idx),
        "persistent_sampled": (len(pers) if len(pers) <
                               int((gdf["change_type"] == "PERSISTENT").sum())
                               else None),
        "server": {"t1": s1.get("state"), "t2": s2.get("state"),
                   "measured_t1": s1.get("measured"),
                   "measured_t2": s2.get("measured")},
    }
    return per_row, calib, meta


# ── building change, differenced from the delineation itself ───────
#
# The raster path (bldgchange.detect_change) warps the earlier epoch onto the
# later one's pixel grid, CLAHE-stretches it, shifts it by a correlation peak
# that is flat to about two pixels, and only then shows it to the model. It
# then merges the two polygon sets with a single duplicate test at IoU 0.35
# and skips the regulariser entirely. That is why the same weights that
# delineate cleanly produce ragged outlines and open plots here: by the time
# the model sees 2017 it is looking at a resampled, contrast-stretched copy of
# 2017 on 2026's grid, which is not the picture the delineation pass reads.
#
# This path does the comparison where the good result already lives. Each
# epoch is delineated by _run_hisup - its own raster, its own grid, its own
# regulariser, its own seam repair and size floor - and the two finished
# layers are differenced as geometry. Nothing is resampled across epochs, and
# a co-registration error is corrected once, on the footprints, as a median
# translation in metres.
# The recall pass's settings.
#
# `conf` - SAM 3.1's own confidence - is the one that matters, and that is not
# obvious from the code around it. The acceptance scores and the HiSup prior
# only choose among the masks SAM proposes, so dropping them alone changes
# nothing: measured on a 2017 tile, 0.28/0.20/0.25 and 0.18/0.10/0.12 both
# returned exactly 5 footprints. Lowering `conf` is what makes SAM propose
# more at all - the same tile gives 5 at the default 0.18, 10 at 0.08 and 15
# at 0.03. So all four come down together, and both size floors come off.
#
# This output is never published. It exists only to answer "was anything
# standing here", so over-detection is the point: the fragments and shadows
# it returns are exactly what stops a footprint the ordinary pass missed from
# being reported as a building that appeared.
RECALL_PARAMS = {
    "conf": 0.05,
    "score_hi": 0.12, "score_lo": 0.06, "bldg_thresh": 0.08,
    "min_area_m2": 0, "min_width_m": 0,
    # No heights and no survey attribution on a pass whose output is thrown
    # away after the veto: both cost a lookup per footprint.
    "height": False,
}

LABEL_TO_TYPE = {
    "new": "NEW_CONSTRUCTION", "demolished": "DEMOLISHED",
    "expanded": "EXPANDED", "reduced": "REDUCED",
    "redeveloped": "REDEVELOPED", "unchanged": "PERSISTENT",
}


def _live_geoms(out_dir, geoms, crs, layer, window, group="main",
                simplify_m=0.0):
    """Sketch finished geometry into the job's live feed.

    Sent as a preview even where the window's polygons are the result and
    will not change - segmentation's are. The panel reloads the saved layers
    when the job finishes and draws those, so what is on the map at the end
    is always the GeoPackage rather than whatever the feed happened to carry.
    Treating these as results instead would make the drawn count depend on
    the feed arriving intact, and a feed is allowed to fail: it is a view of
    the job, never the job.
    """
    try:
        import livefeed
        livefeed.preview_from_geoms(out_dir, geoms, crs, layer=layer,
                                    window=window, group=group,
                                    simplify_m=simplify_m)
    except Exception as e:
        print(f"[live] geometry preview skipped: {e}", flush=True)


def _live_mask(out_dir, mask, transform, crs, layer, window, aoi=None,
               group="main"):
    """Sketch one window's mask into the job's live feed.

    Clipped to the drawn area first. A preview that spilled past the polygon
    the operator drew would be read as the model answering about ground nobody
    asked about - the finished result is cut to the AOI, and a preview that is
    not cut disagrees with it for no reason anyone can see.
    """
    try:
        m = np.asarray(mask)
        if not m.any():
            return
        if aoi is not None:
            h, w = m.shape
            inside = geometry_mask([aoi], out_shape=(h, w), transform=transform,
                                   invert=True, all_touched=True)
            m = m & inside
            if not m.any():
                return
        import livefeed
        livefeed.preview_from_mask(out_dir, m, transform, crs, layer=layer,
                                   window=window, group=group)
    except Exception as e:
        print(f"[live] window preview skipped: {e}", flush=True)


# A class preview is a sketch of a sketch: eight classes at once, every
# window, so it is drawn much coarser than a single-layer mask. The final
# raster is the answer; this is only so the operator can see the area filling
# in and tell a working run from a stuck one.
LIVE_CLASS_SCALE = 8
LIVE_CLASS_MIN_PX = 16
LIVE_CLASS_MAX = 40


def _live_classes(out_dir, lab, classes, colours, transform, crs, window,
                  aoi=None, group="main", only=None):
    """Sketch one window's class map, one layer per class.

    `colours` travels with the records because land cover's palette is the
    server's own - the same table the class raster is written with. A colour
    chosen in the browser instead would be a second copy of that palette, free
    to drift, and the preview would then disagree with the finished tiles it
    is replaced by.
    """
    try:
        m0 = np.asarray(lab)
        inside = None
        if aoi is not None:
            h, w = m0.shape
            inside = geometry_mask([aoi], out_shape=(h, w), transform=transform,
                                   invert=True, all_touched=True)
        import livefeed
        for i, name in enumerate(classes):
            if i == 0 or (only is not None and name not in only):
                continue
            m = (m0 == i)
            if inside is not None:
                m = m & inside
            if not m.any():
                continue
            livefeed.preview_from_mask(
                out_dir, m, transform, crs, layer=name, window=window,
                group=group, props={"colour": colours.get(name)},
                scale=LIVE_CLASS_SCALE, min_px=LIVE_CLASS_MIN_PX,
                max_shapes=LIVE_CLASS_MAX)
    except Exception as e:
        print(f"[live] class preview skipped: {e}", flush=True)


def _live_epoch(out_dir, group):
    """Point one epoch's delineation at the change job's own live feed.

    `group` is what tells the map that these footprints replace the previous
    epoch's rather than piling on top of them: the second date's buildings are
    not more buildings, they are the same ground read again.
    """
    return {"dir": out_dir, "kind": "preview", "group": group,
            "layer": group}


def _image_shift(t1, t2, params, min_score=0.12):
    """Co-registration measured on the two IMAGES, for when pairs fail.

    The change pipeline's own estimate is a median over matched roofs,
    which is the better measurement where there are enough of them. It
    needs eight, and on a 2017 scene the detector often finds fewer - in
    which case the run applies no correction at all, and the offset it
    could not measure is what turns one building into a demolition beside
    a new build. This needs no detections.

    Reads both epochs over the drawn area at a common grid, correlates
    them with the v2 package's own estimate_shift, and converts the pixel
    offset to metres. The sign follows the raster: a positive row offset
    is DOWN the image, which on a north-up grid is decreasing northing, so
    dy carries the transform's own (negative) y step rather than a bare
    multiplication by the pixel size.

    Returns (dx_m, dy_m) to move T1 onto T2, or None.

    The confidence floor is deliberately low. The package's own script
    applies this shift with no gate at all; a first attempt here set 0.35
    and refused a real 1.1 m offset measured at 0.30 - which is an
    ordinary correlation for two scenes nine years and a building boom
    apart, not a bad match. The floor exists only to reject a correlation
    that found nothing, and the magnitude is bounded separately by
    MAX_SHIFT_M, which is the check that actually protects against a wild
    answer.
    """
    try:
        import rasterio
        from rasterio.warp import transform_bounds
        from rasterio.windows import from_bounds

        import satbuildings as SB

        aoi = params.get("aoi")
        if not aoi:
            return None
        with rasterio.open(t1["cog_path"]) as s1, rasterio.open(t2["cog_path"]) as s2:
            g = _aoi_in_crs(aoi, s1.crs)
            if g is None or g.is_empty:
                return None
            b = g.bounds
            # One grid for both, at the coarser of the two pixel sizes, so
            # the correlation compares like with like.
            px = max(abs(s1.transform.a), abs(s2.transform.a))
            w = max(64, min(2048, int((b[2] - b[0]) / px)))
            h = max(64, min(2048, int((b[3] - b[1]) / px)))
            a1 = s1.read([1, 2, 3], window=from_bounds(*b, s1.transform),
                         out_shape=(3, h, w), boundless=True, fill_value=0)
            b2 = transform_bounds(s1.crs, s2.crs, *b)
            a2 = s2.read([1, 2, 3], window=from_bounds(*b2, s2.transform),
                         out_shape=(3, h, w), boundless=True, fill_value=0)
        import numpy as np
        r1 = np.ascontiguousarray(a1.transpose(1, 2, 0)).astype("uint8")
        r2 = np.ascontiguousarray(a2.transpose(1, 2, 0)).astype("uint8")
        dy_px, dx_px, score = SB.estimate_shift(r1, r2)
        if score < min_score or (not dx_px and not dy_px):
            print("[bldgchange] image co-registration refused "
                  "(score %.2f, dx %.0f dy %.0f px)" % (score, dx_px, dy_px),
                  flush=True)
            return None
        dx_m = dx_px * px
        dy_m = -dy_px * px
        print("[bldgchange] image co-registration %.2f, %.2f m (score %.2f)"
              % (dx_m, dy_m, score), flush=True)
        return (dx_m, dy_m)
    except Exception as e:                                    # noqa: BLE001
        print("[bldgchange] image co-registration unavailable: %s: %s"
              % (type(e).__name__, str(e)[:140]), flush=True)
        return None


def _change_vector(job, t1, t2, params, out_dir, post_filter=None):
    """Delineate both epochs the way the map does, then difference them."""
    import geopandas as gpd
    import changehisup as CH
    from shapely.ops import transform as _shp_transform

    started = time.time()
    # The delineation parameters, minus everything that belongs to the change
    # job rather than to a single epoch. Each epoch then resolves its own
    # checkpoint, its own working resolution and its own height survey from
    # its own imagery, which is the entire point of not resampling.
    base = {k: v for k, v in (params or {}).items()
            if k not in ("imagery_id_b", "method", "heights", "filter_changes",
                         "vectorize", "conf", "lean_tol_m", "tile_size",
                         "chunk_px", "shift_m", "gpkg_t2", "min_area_m2")}

    geoms_a, geoms_b = [], []
    d1, d2 = out_dir / "epoch_t1", out_dir / "epoch_t2"
    d1.mkdir(parents=True, exist_ok=True)
    d2.mkdir(parents=True, exist_ok=True)

    print("[bldgchange] delineating T1 (%s)" % t1["name"], flush=True)
    _phase(job["id"], "finding the buildings on the earlier date")
    r1 = _run_hisup(job, t1, d1, params_override=dict(base),
                    progress_span=(0.05, 0.48), collect=geoms_a,
                    phase="earlier date (%s)" % (_epoch_year(t1) or t1["name"]),
                    live=_live_epoch(out_dir, "epoch_t1"))
    if r1 is None:
        return None
    print("[bldgchange] delineating T2 (%s)" % t2["name"], flush=True)
    _phase(job["id"], "finding the buildings on the later date")
    r2 = _run_hisup(job, t2, d2, params_override=dict(base),
                    progress_span=(0.48, 0.90), collect=geoms_b,
                    phase="later date (%s)" % (_epoch_year(t2) or t2["name"]),
                    live=_live_epoch(out_dir, "epoch_t2"))
    if r2 is None:
        return None

    crs_a, crs_b = r1.get("crs"), r2.get("crs")
    if crs_a is not None and crs_b is not None and crs_a != crs_b:
        # Both epochs are Ongole UTM 44N in practice, so this is a guard
        # rather than a routine step - but a reprojected comparison that
        # silently compared two different frames would read as change
        # everywhere, which is the worst way for it to fail.
        import pyproj
        tf = pyproj.Transformer.from_crs(crs_a, crs_b, always_xy=True).transform
        geoms_a = [_shp_transform(tf, g) for g in geoms_a]
        print("[bldgchange] reprojected T1 %s -> %s" % (crs_a, crs_b), flush=True)

    # The recall pass, and why a change run needs one.
    #
    # Differencing two delineations inherits the recall of the weaker one.
    # Measured on this AOI: the 2017 pass returns 81 footprints and the 2026
    # pass 157, and every 2017 building the earlier pass missed is reported
    # as a building that appeared - 50 "new" against a raster run's 38, with
    # the gap being roughly the 13 the earlier pass did not find.
    #
    # So each epoch is read a second time, deliberately over-eager: the
    # thresholds are dropped and the size floor removed, which returns
    # fragments and shadows as well as buildings. That output is far too
    # noisy to publish, but it answers the only question being asked of it -
    # "is there anything at all standing here" - and `veto` uses it to hold
    # back a finding the other epoch contradicts. A demolition and a missed
    # detection are the same absence; this is what tells them apart.
    recall = params.get("recall", "t1")
    recall = "t1" if recall is True else ("" if recall in (False, None) else str(recall))
    present_a = present_b = None
    if recall in ("t1", "both") and geoms_b:
        pa = []
        rc = dict(base)
        rc.update(RECALL_PARAMS)
        rt1 = out_dir / "recall_t1"
        rt1.mkdir(parents=True, exist_ok=True)
        print("[bldgchange] recall pass over T1", flush=True)
        _phase(job["id"], "second look at the earlier date")
        if _run_hisup(job, t1, rt1, params_override=rc,
                      progress_span=(0.90, 0.95), collect=pa,
                      phase="second look at the earlier date",
                      live=_live_epoch(out_dir, "recall_t1")) is None:
            return None
        if crs_a is not None and crs_b is not None and crs_a != crs_b:
            pa = [_shp_transform(tf, g) for g in pa]
        present_a = pa
        print("[bldgchange] recall T1 found %d" % len(pa), flush=True)
    if recall == "both" and geoms_a:
        pb = []
        rc = dict(base)
        rc.update(RECALL_PARAMS)
        rt2 = out_dir / "recall_t2"
        rt2.mkdir(parents=True, exist_ok=True)
        print("[bldgchange] recall pass over T2", flush=True)
        _phase(job["id"], "second look at the later date")
        if _run_hisup(job, t2, rt2, params_override=rc,
                      progress_span=(0.95, 0.97), collect=pb,
                      phase="second look at the later date",
                      live=_live_epoch(out_dir, "recall_t2")) is None:
            return None
        present_b = pb
        print("[bldgchange] recall T2 found %d" % len(pb), flush=True)

    print("[bldgchange] differencing %d footprints (T1) against %d (T2)"
          % (len(geoms_a), len(geoms_b)), flush=True)
    _phase(job["id"], "matching the two dates building by building")
    aoi_b = _aoi_in_crs(params.get("aoi"), crs_b)
    out = CH.detect(geoms_a, geoms_b, clip=aoi_b,
                    present_a=present_a, present_b=present_b,
                    shift_hint=_image_shift(t1, t2, params))
    _progress(job["id"], 0.98)

    epoch = "%s → %s" % (_epoch_year(t1) or t1["name"],
                              _epoch_year(t2) or t2["name"])
    rows = []
    for r in out["records"]:
        rows.append({
            "geometry": r["geometry"],
            "change_type": LABEL_TO_TYPE.get(r["change"], "PERSISTENT"),
            "area_sqm": float(r.get("area_m2") or 0.0),
            "match_score": float(r.get("match_score") or 0.0),
            # The vegetation check belongs to the raster path, which reads the
            # later scene's near-infrared band. Left absent rather than zero:
            # a zero NDVI is a claim about the ground, and this path makes no
            # such claim.
            "ndvi_t2": None,
            "epoch": epoch,
            "source": "delineation",
            "area_t1_m2": round(float(r.get("area_t1_m2") or 0.0), 2),
            "area_t2_m2": round(float(r.get("area_t2_m2") or 0.0), 2),
            "delta_m2": round(float(r.get("delta_m2") or 0.0), 2),
            "n_t1": int(r.get("n_t1") or 0),
            "n_t2": int(r.get("n_t2") or 0),
            # How far this building's earlier-date footprint was moved to sit
            # on the later image. The height pass reads the earlier surface
            # back at the unmoved position; a reviewer sees the correction.
            "reg_dx_m": float((r.get("shift_m") or (0.0, 0.0))[0]),
            "reg_dy_m": float((r.get("shift_m") or (0.0, 0.0))[1]),
        })
    gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs=crs_b) if rows else \
        gpd.GeoDataFrame({"geometry": [], "change_type": [], "area_sqm": [],
                          "match_score": [], "ndvi_t2": [], "epoch": [],
                          "source": []}, geometry="geometry", crs=crs_b)

    gdf.attrs["registration"] = (out.get("stats") or {}).get("registration")
    if post_filter is not None and len(gdf):
        gdf = post_filter(gdf)
    gdf = gdf.reset_index(drop=True)

    counts = {k: 0 for k in ("PERSISTENT", "EXPANDED", "DEMOLISHED",
                             "NEW_CONSTRUCTION", "REDUCED", "REDEVELOPED")}
    for t in (gdf["change_type"] if len(gdf) else []):
        counts[str(t)] = counts.get(str(t), 0) + 1

    st = out["stats"]
    dx, dy = st.get("shift_m", [0.0, 0.0])
    return {
        "changes": gdf, "crs": crs_b,
        "px_m": float((r2.get("stats") or {}).get("gsd") or 0.0),
        "chunks": int((r2.get("stats") or {}).get("windows") or 0),
        "t1": geoms_a, "t2": geoms_b,
        "shift_dx_m": dx, "shift_dy_m": dy,
        "has_nir_t2": False,
        "counts": counts,
        "elapsed_s": round(time.time() - started, 1),
        "date_t2": t2.get("captured"),
        "applied": "delineation_vector",
        "vector_stats": st,
        "epoch_delineation": {
            "t1": {"buildings": len(geoms_a),
                   "stats": (r1.get("stats") or {})},
            "t2": {"buildings": len(geoms_b),
                   "stats": (r2.get("stats") or {})},
        },
    }


def _change_v3(job, t1, t2, params, out_dir, post_filter=None):
    """Building change v3 - each building looked up in the other year. See
    bldgchange_v3.py. Returns the dict _run_buildingchange writes from, the
    same shape the other two methods return."""
    import shapely.wkt
    import bldgchange_v3 as BV3
    jid = job["id"]
    started = time.time()
    free_vram()
    _phase(jid, "finding every building on both dates and looking each one up in the other")
    gdf, st = BV3.run(t1, t2, params.get("aoi"), out_dir,
                      progress=lambda f: _progress(jid, 0.05 + 0.80 * f),
                      cancelled=lambda: _cancelled(jid))
    if gdf is None:
        return None
    gdf = gdf.reset_index(drop=True)
    if post_filter is not None and len(gdf):
        gdf = post_filter(gdf)
    gdf = gdf.reset_index(drop=True)
    kinds = ("PERSISTENT", "EXPANDED", "DEMOLISHED", "NEW_CONSTRUCTION", "REDUCED",
             "REDEVELOPED", "NOT_ASSESSED")
    counts = {k: (int((gdf["change_type"] == k).sum()) if len(gdf) else 0) for k in kinds}
    t1_polys = [shapely.wkt.loads(w) for w, ct in
                zip(gdf.get("outline_2017", []), gdf.get("change_type", []))
                if ct != "NEW_CONSTRUCTION" and isinstance(w, str) and w]
    t2_polys = [g for g, ct in zip(gdf.geometry, gdf.get("change_type", [])) if ct != "DEMOLISHED"]
    med = st.get("median_shift_m") or [0.0, 0.0]
    return {
        "changes": gdf, "crs": gdf.crs, "px_m": 0.30, "chunks": 0,
        "t1": t1_polys, "t2": t2_polys,
        "shift_dx_m": med[0], "shift_dy_m": med[1],
        "has_nir_t2": False, "counts": counts,
        "elapsed_s": round(time.time() - started, 1),
        "date_t2": t2.get("captured"),
        "applied": "rectangle_lookup_v3",
        "vector_stats": {
            "shift_source": "per building",
            "v3": {k: st.get(k) for k in ("version", "weights", "corrected",
                                         "failed_windows", "images", "median_shift_m")},
        },
    }


def _run_buildingchange(job, img, out_dir):
    """Instance-matched building change across two epochs.

    HiSup and SAM 3.1 extract individual footprints from each date and the two
    sets are matched as whole buildings, so the finding is "this building is
    new" rather than "these pixels changed class". That distinction is the
    reason this does not go through the land-cover path the water and
    vegetation products share: a demolition and a roof repaint look alike to a
    per-pixel class comparison, and a two-metre off-nadir lean between two
    satellite passes looks like a demolition next to a new build.

    The pass is asymmetric - the later epoch supplies the pixel grid, the
    near-infrared band for the vegetation check, and the frame the classes are
    named against - so which raster is "later" matters, and it is decided from
    the capture dates rather than from the order the two were passed in.
    """
    import bldgchange as BC

    params = job.get("params") or {}
    other_id = params.get("imagery_id_b")
    if not other_id:
        raise ValueError("building change needs two epochs: pass imagery_id_b")
    other = db.get_imagery(other_id)
    if not other or other["status"] != "ready":
        raise ValueError("the second epoch (%s) is not ready" % other_id)
    if other["id"] == img["id"]:
        raise ValueError("both epochs are the same imagery")

    ya, yb = _epoch_year(img), _epoch_year(other)
    if ya and yb and ya != yb:
        t1, t2 = (img, other) if ya < yb else (other, img)
        order = "capture date (%s then %s)" % (min(ya, yb), max(ya, yb))
    else:
        # Nothing to order by: the first imagery is taken as the earlier one,
        # which is the order the webapp sends them in.
        t1, t2 = img, other
        order = "the order given (dates not readable)"
    print("[bldgchange] epochs resolved by %s: T1=%s T2=%s"
          % (order, t1["name"], t2["name"]), flush=True)

    with rasterio.open(t2["cog_path"]) as s2:
        if not s2.crs or not s2.crs.is_projected:
            raise ValueError("this tool needs a projected raster (metre CRS)")
        aoi = _aoi_in_crs(params.get("aoi"), s2.crs)
        px_m = float(abs(s2.transform.a))
    if aoi is None or aoi.is_empty:
        raise ValueError("draw an area first - comparing two whole scenes is "
                         "not something you want to wait for")

    db.update_job(job["id"], stats={"model": "buildingchange", "gsd": px_m})
    _progress(job["id"], 0.04)

    # Measured heights and rejected detections, filled in by _post below. It
    # runs inside detect_change because the counts, the GeoPackage, the raster
    # mask and the preview are all made from the table it returns - filtering
    # afterwards would leave the rejected polygons drawn on the map.
    hc = {"rows": {}, "stats": {"state": "off"}, "filter": {"state": "off"}}
    want_heights = params.get("heights", True)
    want_filter = params.get("filter_changes", True)

    def _post(gdf_in):
        """Height on both dates, then drop what is not a building.

        In that order on purpose: the filter's strongest rule is "the later
        surface reads flat ground here", so the heights have to exist before
        anything can be rejected with them.
        """
        import changefilter as CF
        import heightchange as HC

        rows, calib, meta = {}, None, {"state": "off"}
        if want_heights and len(gdf_in):
            _phase(job["id"], "measuring each finding on both dates")
            try:
                rows, calib, meta = _heightchange(job, gdf_in, t1, t2, ya, yb)
            except Exception as e:
                print("[bldgchange] height change skipped: %s: %s"
                      % (type(e).__name__, e), flush=True)
                meta = {"state": "error",
                        "detail": "%s: %s" % (type(e).__name__, e)}
            if meta.get("state") != "ok":
                print("[bldgchange] no height change: %s - %s"
                      % (meta.get("state"), meta.get("detail", "")), flush=True)

        if want_filter and len(gdf_in):
            _phase(job["id"], "checking each finding is really a building")
            kept, kept_idx, report = CF.apply(gdf_in, heights=rows)
            hc["filter"] = report
            print("[bldgchange] filter dropped %d of %d findings: %s"
                  % (report["n_dropped"], report["n_findings_in"],
                     report["dropped"] or "nothing"), flush=True)
        else:
            kept, kept_idx = gdf_in, list(gdf_in.index)
            hc["filter"] = {"state": "off",
                            "note": "not-a-building filtering was turned off "
                                    "for this run; every detection is reported"}

        # Re-key onto the positions the kept table will have once
        # detect_change resets its index, so the caller can attach the height
        # columns by row position without carrying the old index around.
        hc["rows"] = {i: rows[ix] for i, ix in enumerate(kept_idx) if ix in rows}

        # Summarise what SURVIVED. Summarising before the filter would count
        # a rejected scrub patch as a building that grew.
        if meta.get("state") == "ok":
            survivors = [rows[ix] for ix in kept_idx if ix in rows]
            stats = HC.summarise(survivors, calib,
                                 epoch_t1=meta["epoch_t1"],
                                 epoch_t2=meta["epoch_t2"],
                                 quantised=meta.get("quantised"))
            stats.update(meta)
            hc["stats"] = stats
        else:
            hc["stats"] = meta
        return kept

    # Which comparison. "vector" differences the delineation each epoch gets
    # on its own and is the default, because it is the same pass - same
    # regulariser, same seam repair, same size floor - that produces the
    # footprints the map draws. "raster" is the original suite path, kept so
    # a published run can be reproduced exactly.
    # v3 - each building looked up in the other year - is the default
    # wherever its package is installed; "vector" and "raster" stay reachable.
    import bldgchange_v3 as _BV3
    method = str(params.get("method") or ("v3" if _BV3.available()[0] else "vector")).strip().lower()
    if method == "v3":
        res = _change_v3(job, t1, t2, params, out_dir, post_filter=_post)
        if res is None:
            return None
    elif method in ("vector", "delineation"):
        res = _change_vector(job, t1, t2, params, out_dir, post_filter=_post)
        if res is None:
            return None
    else:
        res = BC.detect_change(
            t1["cog_path"], t2["cog_path"], out_dir,
            aoi_bounds=aoi.bounds, clip_geom=aoi,
            conf=params.get("conf"), lean_tol_m=params.get("lean_tol_m"),
            tile_size=params.get("tile_size"),
            chunk_px=params.get("chunk_px"),
            gpkg_t2=params.get("gpkg_t2"), shift_m=params.get("shift_m"),
            post_filter=_post,
            progress=lambda p: _progress(job["id"], p),
            cancelled=lambda: _cancelled(job["id"]))
        if res is None:
            return None                  # cancelled mid-run

    import datamodel as DM

    gdf = res["changes"]
    hc_rows, hc_stats = hc["rows"], hc["stats"]
    min_area = float(params.get("min_area_m2") or 0)
    _phase(job["id"], "writing the record for each finding")
    sink = _Sink(out_dir / "results.gpkg", res["crs"])
    totals = {}
    # Read once, not once per change class. A missing survey is not fatal:
    # the change layers are still the product, they just carry no record.
    try:
        aoi_ctx = _aoi_in_crs(params.get("aoi"), res["crs"])
    except Exception:
        aoi_ctx = None
    if aoi_ctx is None and len(gdf):
        aoi_ctx = gdf.geometry.union_all().envelope
    survey_ctx, estates_ctx, roads_ctx = _use_context(aoi_ctx, res["crs"])
    # One layer per finding, named as the legend names it. "Persistent" is
    # context rather than a finding, so it is written only when asked for -
    # it is also by far the largest layer, and it is what makes a download
    # of a whole block slow.
    want = params.get("vectorize")
    names = (["new", "demolished", "expanded", "reduced", "redeveloped", "not_assessed"]
             if want is None
             else [] if want in (False, 0, "none", []) else [str(n) for n in want])
    for name in names:
        ctype = {"new": "NEW_CONSTRUCTION", "demolished": "DEMOLISHED",
                 "expanded": "EXPANDED", "persistent": "PERSISTENT",
                 "reduced": "REDUCED",
                 "redeveloped": "REDEVELOPED",
                 "not_assessed": "NOT_ASSESSED"}.get(name)
        if ctype is None or not len(gdf):
            continue
        sub = gdf[gdf["change_type"] == ctype]
        if min_area:
            sub = sub[sub.geometry.area >= min_area]
        if not len(sub):
            continue
        # NDVI is absent whenever the later epoch has no near-infrared band,
        # and pandas renders an all-missing column as NaN rather than None.
        # NaN is not JSON and reads as a number in QGIS, so it is normalised
        # back to a real null here.
        def _num(v):
            try:
                v = float(v)
            except (TypeError, ValueError):
                return None
            return None if v != v else v

        props = [{"change": name, "area_m2": round(_num(r.area_sqm) or 0.0, 2),
                  "match_score": _num(r.match_score) or 0.0,
                  "ndvi_t2": _num(r.ndvi_t2),
                  "epoch": str(r.epoch), "source": str(r.source),
                  # v3 says per building why it decided what it did.
                  "note": (getattr(r, "v3_note", None)
                           or BC.CLASSES[BC.TYPE_TO_ID[ctype]][2]),
                  # Empty dict where this row was not measured - a sampled
                  # persistent layer carries heights on some rows and not
                  # others, and a missing column reads better than a zero.
                  **hc_rows.get(r.Index, {})}
                 for r in sub.itertuples()]

        # The issued attributes, so a change is a change to a *building* the
        # ULB can look up rather than a loose polygon. A demolition that names
        # the building and parcel it removes is a record the department can
        # act on; one that names only a location is a picture.
        attrs = _detected_attrs(list(sub.geometry), res["crs"], survey_ctx,
                                estates_ctx, roads=roads_ctx,
                                source_date=res.get("date_t2"),
                                mint_from=sum(totals.values()))
        if attrs is not None:
            for pr, (_, a) in zip(props, attrs.iterrows()):
                # The issued fields coerced to their issued types, the rest
                # as they are: a change feature and a detected footprint must
                # read the same, because they end up in the same handover.
                pr.update(DM.coerce_record(a.to_dict(), DM.BUILDINGS))
                for f in ("record_match", "match_overlap", "matched_bld_id",
                          "area_m2_recorded", "area_delta_m2", "lu_class",
                          "lu_source", "attr_source", "ulb_name",
                          "source_date"):
                    v = a[f]
                    pr[f] = None if v is None or v != v else v
        sink.add(name, list(sub.geometry), props)
        totals[name] = len(sub)
    _progress(job["id"], 1.0)

    c = res["counts"]
    stats = {
        "model": "buildingchange",
        "kind": "building",
        "work_gsd_m": res["px_m"],
        "windows": res["chunks"],
        "epoch_a": {"id": t1["id"], "name": t1["name"]},
        "epoch_b": {"id": t2["id"], "name": t2["name"]},
        "epoch_order": order,
        "features": totals,
        # The legend and the report both read `classes`; without it every
        # class is filtered out as having no extent and the outcome table
        # comes out empty.
        "classes": BC.class_stats(gdf),
        "px_area_m2": round(res["px_m"] ** 2, 4),
        "buildings_t1": int(len(res["t1"])),
        "buildings_t2": int(len(res["t2"])),
        "new": c["NEW_CONSTRUCTION"], "demolished": c["DEMOLISHED"],
        "expanded": c["EXPANDED"], "persistent": c["PERSISTENT"],
        "reduced": c.get("REDUCED", 0),
        "redeveloped": c.get("REDEVELOPED", 0),
        "not_assessed": c.get("NOT_ASSESSED", 0),
        "area_new_m2": round(float(gdf[gdf.change_type == "NEW_CONSTRUCTION"].area_sqm.sum()) if len(gdf) else 0.0, 1),
        "area_demolished_m2": round(float(gdf[gdf.change_type == "DEMOLISHED"].area_sqm.sum()) if len(gdf) else 0.0, 1),
        "coreg_shift_m": [res["shift_dx_m"], res["shift_dy_m"]],
        # How that shift was arrived at: "pairs" from matched roofs,
        # "image" from correlating the two scenes, "none" when neither
        # could measure one. A measured zero and a failed estimate were
        # both reported as [0, 0] before, which hid the fact that four
        # runs in six had applied no co-registration at all.
        "coreg_source": (res.get("vector_stats") or {}).get("shift_source"),
        "coreg_pairs": (res.get("vector_stats") or {}).get("shift_pairs"),
        "nir_check": res["has_nir_t2"],
        "height_change": hc_stats,
        "rejected": hc["filter"],
        "min_area_m2": min_area,
        "applied": res.get("applied", "change_detection_suite"),
        "method": method,
        # Whether a class raster was written. The delineation path writes
        # vectors only, and a panel that added the class tile layer whatever
        # the method answered every tile request with a 404 and left the map
        # empty under a legend full of real areas. Read off the disk rather
        # than inferred from `method`, so it stays true if either path
        # changes what it writes.
        "class_raster": (out_dir / "classes.tif").exists(),
        "elapsed_s": res["elapsed_s"],
    }
    if res.get("epoch_delineation"):
        stats["epoch_delineation"] = res["epoch_delineation"]
        stats["method_note"] = (
            "Each date was delineated on its own raster, at its own "
            "resolution, by the same pass that produces the footprints on "
            "the map - then the two finished layers were differenced as "
            "geometry. Nothing was resampled from one date onto the other's "
            "pixel grid, and the only cross-epoch correction is a median "
            "translation of %s m applied to the earlier footprints."
            % res.get("vector_stats", {}).get("shift_m"))
    if res.get("vector_stats"):
        stats["vector"] = res["vector_stats"]
        if res["vector_stats"].get("registration"):
            stats["registration"] = res["vector_stats"]["registration"]
        if res["vector_stats"].get("held_back"):
            stats["held_back"] = res["vector_stats"]["held_back"]
    return {"layers": sink.counts, "stats": stats}


# ── worker ───────────────────────────────────────────────────────
def _cancelled(jid):
    return (db.get_job(jid) or {}).get("status") == "cancelled"


_last_progress = {}
_last_phase = {}


def _phase(jid, text):
    """A line saying what the job is doing right now.

    A bar alone cannot tell "reading the 7th of 16 windows" apart from
    "writing the attributes of what it found", and on a large area those are
    minutes apart - which is what made a run look stalled. The row already
    carries `message` for failures; this puts the live phase there too, and
    run_job clears it when the job reaches a terminal state.
    """
    prev, t = _last_phase.get(jid, (None, 0.0))
    now = time.time()
    if text == prev or now - t < 2:
        return
    db.update_job(jid, message=text)
    _last_phase[jid] = (text, now)


def _progress(jid, p):
    now = time.time()
    if now - _last_progress.get(jid, 0) > 2 or p >= 1:
        db.update_job(jid, progress=round(min(p, 1.0), 4))
        _last_progress[jid] = now


def run_job(job):
    jid = job["id"]
    img = db.get_imagery(job["imagery_id"])
    if not img or img["status"] != "ready":
        db.update_job(jid, status="failed", message="imagery not ready", finished=time.time())
        return
    out_dir = RESULTS / jid
    out_dir.mkdir(parents=True, exist_ok=True)
    db.update_job(jid, status="running", started=time.time(), result_dir=str(out_dir),
                  device=json.dumps(gpu.device_info()), message=None)
    try:
        # One job runs at a time, so anything another task left on the card is
        # dead weight. Free it before this task loads, or a 6 GB card runs out
        # the first time someone picks a second model.
        free_vram(keep=_KEEPS.get(job["task"], ()))
        # A TASK ADDED HERE SHOULD SHOW ITS WORK.
        #
        # Every task below streams what it has found into the job's live feed
        # as it goes, so the map fills in while the bar moves instead of
        # staying empty until the run ends. For a new task that is one call
        # per window, from inside its own loop:
        #
        #     _live_mask(out_dir, mask, window_transform, crs, "roads", i, aoi)
        #     _live_classes(out_dir, labels, CLASSES, colours, tf, crs, i, aoi)
        #     livefeed.preview_from_geoms(out_dir, geoms, crs, layer=..., window=i)
        #
        # Everything streamed is a preview, and that is deliberate: the
        # panel reloads the saved layers when a job finishes, so the map ends
        # up showing the GeoPackage rather than the feed. The one exception
        # is building delineation, whose windows ARE the result and have been
        # drawn that way since it was written. livefeed.py has the reasoning.
        if job["task"] in ("segment", "fusion"):
            res = _run_segmentation(job, img, out_dir, fusion=job["task"] == "fusion")
        elif job["task"] == "hisup":
            res = _run_hisup(job, img, out_dir)
        elif job["task"] in ("roadnet", "roadnet_v2", "roadnet_param"):
            # The older names are kept so jobs queued before the retirement
            # still run. One runner, several checkpoints; the run is otherwise
            # identical, so this only picks which weights.
            #
            # This was pinned to "param" and is now the module default
            # (v3dino). Measured over 1.44 km2 of Ongole against the
            # department's own recorded network - 586 segments, 28.4 km of
            # centreline - with recall counted as recorded centreline found
            # within 5 m and precision as detected road lying within 10 m of
            # some recorded road:
            #
            #     param    recall 0.783   precision 0.845   F1 0.813
            #     v2dino   recall 0.797   precision 0.800   F1 0.799
            #     v3dino   recall 0.827   precision 0.810   F1 0.819
            #
            # v3dino finds 4.4 points more of the recorded network than
            # param. Its precision reads lower, but that figure counts a real
            # lane the department never recorded as an error, and v3dino
            # paints 9.95 % of the frame as road against param's 7.10 % - so
            # some unknown part of the gap is unrecorded road being found
            # rather than error. The recall difference is not ambiguous in
            # that way: it is measured only against roads the department does
            # record.
            #
            # ROADNET_VERSION overrides it, and param is still in the
            # registry, so going back is an environment variable.
            #
            # The two older task names exist so a result stays traceable to
            # the weights that produced it, so they must keep resolving to
            # those weights - routing them to the new default would relabel
            # history. Only the plain name follows the default.
            #
            # version=None rather than naming the default here: _run_roadnet
            # imports roadnet itself, and this scope has no handle on it.
            res = _run_roadnet(job, img, out_dir, version={
                "roadnet_v2": "v2dino",
                "roadnet_param": "param",
            }.get(job["task"]))
        elif job["task"] == "landcover":
            res = _run_landcover(job, img, out_dir)
        elif job["task"] == "water":
            # The land-cover model with every class but water set aside. Not
            # a second detector: water change already differences THIS
            # class, and a detector of its own would let the single-date
            # layer and the change layer disagree about where a tank is.
            j2 = dict(job)
            j2["params"] = dict(job.get("params") or {},
                                only_classes=["water"], vectorize=["water"])
            res = _run_landcover(j2, img, out_dir)
        elif job["task"] == "waterquality":
            res = _run_waterquality(job, img, out_dir)
        elif job["task"] == "waterchange":
            res = _run_waterchange(job, img, out_dir)
        elif job["task"] == "buildingchange":
            res = _run_buildingchange(job, img, out_dir)
        elif job["task"] == "roadchange":
            res = _run_roadchange(job, img, out_dir)
        elif job["task"] == "floorchange":
            res = _run_floorchange(job, img, out_dir)
        elif job["task"] == "vegchange":
            res = _run_waterchange(job, img, out_dir, kind="vegetation")
        elif job["task"] == "openplot":
            res = _run_openplot(job, img, out_dir)
        elif job["task"] == "parking":
            res = _run_parking(job, img, out_dir)
        elif job["task"] == "scene3d":
            res = _run_scene3d(job, img, out_dir)
        elif job["task"] == "pothole":
            res = _run_pothole(job, img, out_dir)
        elif job["task"] == "refine":
            import refine
            res = refine.run(job, img, out_dir, on_gpu=lambda fn: _on_gpu(jid, fn),
                             progress=lambda p: _progress(jid, p), cancelled=lambda: _cancelled(jid))
        else:
            raise ValueError(f"unknown task {job['task']}")
        if res is None:
            # status too, not just the message. Without it the row stayed
            # "running" for ever: the webapp polls status, so the panel kept
            # showing a progress bar and a Stop button for a job that had
            # already ended, and never offered "Run again" - which reads
            # exactly like "I cannot re-run anything after one run".
            db.update_job(jid, status="cancelled", message="cancelled",
                          finished=time.time())
            return
        db.update_job(jid, status="done", progress=1.0, layers=res["layers"], stats=res["stats"],
                      message=None, finished=time.time())
        _last_phase.pop(jid, None)
    except Exception as e:
        if _cancelled(jid):
            # Same as the clean cancel above: a terminal status, or the row
            # never leaves "running" and the panel waits on it for ever.
            db.update_job(jid, status="cancelled", message="cancelled",
                          finished=time.time())
            return
        if gpu.is_oom(e) and _oom_tries.get(jid, 0) < OOM_RETRIES:
            # The card is shared: another user filling it is not this job's
            # fault. Put it back in the queue (any server may take it) and
            # make this server wait a little before claiming again, instead
            # of recording a failure the user would have to resume by hand.
            _oom_tries[jid] = _oom_tries.get(jid, 0) + 1
            print("[worker] %s ran out of GPU memory (try %d of %d); back in "
                  "the queue" % (jid, _oom_tries[jid], OOM_RETRIES), flush=True)
            db.update_job(jid, status="queued", owner="", progress=0,
                          message="waiting for GPU memory (the card is shared)")
            _backoff[0] = time.time() + 90
            return
        traceback.print_exc()
        db.update_job(jid, status="failed", message=str(e)[:500], finished=time.time())
    finally:
        gpu.release()


# A shared card can be full for minutes at a time. Jobs that hit that are
# queued again rather than failed, and a server does not take a new job while
# its card has less than SP_MIN_FREE_GB free (its own cached blocks count as
# free - they are released before the next job loads).
OOM_RETRIES = int(os.environ.get("SP_OOM_RETRIES", "8"))
MIN_FREE_GB = float(os.environ.get("SP_MIN_FREE_GB", "2"))
_oom_tries = {}
_backoff = [0.0]


def _room_on_card():
    """(enough, free_gb). Never raises; on a CPU box always enough."""
    try:
        import torch
        if not torch.cuda.is_available() or os.environ.get("SEG_DEVICE", "").startswith("cpu"):
            return True, None
        i = torch.cuda.current_device()
        want = os.environ.get("SEG_DEVICE", "")
        if want.startswith("cuda:"):
            i = int(want.split(":", 1)[1])
        free, _ = torch.cuda.mem_get_info(i)
        free += torch.cuda.memory_reserved(i) - torch.cuda.memory_allocated(i)
        gb = free / 2**30
        return gb >= MIN_FREE_GB, round(gb, 2)
    except Exception:                                        # noqa: BLE001
        return True, None


def worker():
    """Pull one job at a time, for ever.

    Nothing in here is allowed to end the loop. This thread dying is not a
    failed job, it is a server that queues work and never runs it - which is
    exactly what a CUDA out-of-memory used to cause, by way of an exception
    raised inside run_job's `finally`. A job that fails is recorded as failed
    and the next one starts.
    """
    last_sweep = 0.0
    waiting = False
    while not _stop.is_set():
        try:
            # Once a minute: free the jobs of any server that has stopped, so
            # a crash never leaves a piece of a large area waiting for ever.
            if time.time() - last_sweep > 60:
                last_sweep = time.time()
                try:
                    back = db.requeue_orphans()
                    if back:
                        print("[worker] requeued %d job(s) from stopped servers: %s"
                              % (len(back), ", ".join(back[:8])), flush=True)
                except Exception as e:                       # noqa: BLE001
                    print("[worker] orphan sweep failed: %s" % e, flush=True)
            if time.time() < _backoff[0]:
                _stop.wait(5)
                continue
            ok, free_gb = _room_on_card()
            if not ok:
                if not waiting:
                    print("[worker] card has %.1f GB free (< %.1f); waiting before "
                          "taking a job" % (free_gb, MIN_FREE_GB), flush=True)
                waiting = True
                _stop.wait(30)
                continue
            if waiting:
                print("[worker] card has %.1f GB free again; taking jobs" % free_gb,
                      flush=True)
                waiting = False
            job = db.next_queued()
            if job:
                run_job(job)
                if not gpu.healthy():
                    # The context is gone: every later job would fail at its
                    # first allocation. Drop the resident models so a restart
                    # is all that is needed, and say so once, loudly.
                    print("[worker] the CUDA context did not survive job %s - "
                          "every model has been dropped and this process needs "
                          "restarting to use the GPU again" % job.get("id"),
                          flush=True)
                    try:
                        free_vram()
                    except Exception:                        # noqa: BLE001
                        pass
            else:
                _stop.wait(3)
        except Exception:                                    # noqa: BLE001
            traceback.print_exc()
            _stop.wait(2)


_worker = None


def start_worker():
    global _worker
    _worker = threading.Thread(target=worker, name="job-worker", daemon=True)
    _worker.start()
    return _worker


def ensure_worker():
    """Start the worker only if one is not already running.

    start_worker spawns unconditionally, which is right at boot and wrong from
    a request handler: two workers would pull from the same queue and run two
    jobs on one GPU.
    """
    global _worker
    if _worker is None or not _worker.is_alive():
        return start_worker()
    return _worker


# ── keeping the card free enough to load the next model ──────────
#
# Every model module holds its network in a module-level global and never
# lets go, which is right when one model is asked for over and over and wrong
# the moment a second one is. On a 6 GB card a run of building delineation
# followed by open plot failed with CUDA out of memory: the first model was
# still resident, and the second needs 3.5 GB of its own. The queue runs one
# job at a time, so nothing is in use between jobs - the memory is simply
# being hoarded.
#
# Each entry is (module name, the global holding the model). A module that is
# not imported is skipped, so this costs nothing on a server that has only
# ever been asked for one task.
_RESIDENT = [
    # Two checkpoints in a dict, keyed by imagery kind, not one model. It
    # named "_model", which buildings no longer defines - and getattr would
    # have returned None and quietly skipped the biggest thing on the card.
    ("buildings", "_models"),
    ("landcover", "_model"),
    # The building specialist land cover borrows its building class from.
    # It is a third ViT-L resident beside land cover and the road model, so
    # on a job that is not land cover it must be droppable like the rest.
    ("buildings_dino", "_model"),
    # roadnet keeps one entry PER VERSION in a dict, not a single model, so
    # this names the dict. It used to name "_model", which roadnet has never
    # defined: getattr returned None, the loop skipped it, and the road model
    # was the one thing free_vram could not free. Nothing failed loudly - the
    # card just stayed 1.3 GB fuller than the log claimed.
    ("roadnet", "_models"),
    ("pothole", "_model"),
    ("inference", "_MODEL"),
    ("fusion", "_SAM"),
    ("fusion", "_SP"),
    # SAM 3.1 at fp16 plus HiSup is ~2 GB of weights and most of a 6 GB card,
    # so these must be droppable like anything else.
    ("bldgchange_arch", "_HISUP"),
    ("bldgchange_arch", "_SAM"),
    # The parking UNet and its vehicle verifier, in one dict.
    ("parking", "_models"),
]


# What each task needs left alone. A task absent from here keeps nothing, so
# a new task frees everything by default - the safe direction: the cost of
# dropping a model that was about to be reused is a reload, and the cost of
# keeping one that was not is a failed job.
_KEEPS = {
    "segment": ("inference", "fusion"),
    "fusion": ("inference", "fusion"),
    "refine": ("fusion",),
    # Every network a task uses stays resident between jobs. Keeping only some
    # reloaded them from disk on every tile of a district run: about 2 GB of
    # SAM for buildings, and two of land cover's three models.
    "hisup": ("buildings", "bldgchange_arch"),
    "roadnet": ("roadnet",), "roadnet_v2": ("roadnet",), "roadnet_param": ("roadnet",),
    "landcover": ("landcover", "roadnet", "buildings_dino"),
    "water": ("landcover", "roadnet", "buildings_dino"),
    "roadchange": ("roadnet",),
    "waterchange": ("landcover", "roadnet", "buildings_dino"),
    "buildingchange": ("bldgchange_arch", "buildings"),
    "vegchange": ("landcover", "roadnet", "buildings_dino"),
    "openplot": ("openplot",),
    "parking": ("parking",),
    "pothole": ("pothole", "inference"),
}


def free_vram(keep=()):
    """Drop every resident model but `keep`, and give the memory back.

    Returns what was dropped, so a job log says why a reload happened rather
    than leaving someone wondering why the second run was slower.
    """
    dropped = []
    for mod_name, attr in _RESIDENT:
        if mod_name in keep:
            continue
        mod = sys.modules.get(mod_name)
        cur = getattr(mod, attr, None) if mod is not None else None
        if cur is None:
            continue
        if isinstance(cur, dict):
            # A per-version registry (roadnet). Emptying it in place drops
            # every resident checkpoint; rebinding the name would leave the
            # module's own reference pointing at the old dict.
            if not cur:
                continue
            cur.clear()
        else:
            setattr(mod, attr, None)
        info = getattr(mod, "LOAD_INFO", None)
        if isinstance(info, dict):
            info.update(loaded=False)
        loads = getattr(mod, "LOADS", None)
        if isinstance(loads, dict):
            for v in loads.values():
                if isinstance(v, dict):
                    v.update(loaded=False)
        dropped.append(f"{mod_name}.{attr}")
    global _openplot
    if "openplot" not in keep and _openplot is not None:
        _openplot = None
        dropped.append("openplot")
    if dropped:
        import gc
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        print("[vram] released", ", ".join(dropped), flush=True)
    return dropped


# ── task: open plot ──────────────────────────────────────────────
OPENPLOT_WEIGHTS = os.environ.get(
    "OPENPLOT_WEIGHTS", str(Path(__file__).resolve().parent.parent / "weights" / "openplot_m2f.pt"))
_openplot = None


def _openplot_model():
    global _openplot
    if _openplot is None:
        # A ViT-L at 1024 px peaks at 3.5 GB in half precision, which does not
        # fit beside another model on a 6 GB card.
        free_vram(keep=("openplot",))
        import openplot_arch as OP
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _openplot, info = OP.load(OPENPLOT_WEIGHTS, dev)
        print("[openplot] ready", {k: v for k, v in info.items() if k != "metrics"}, flush=True)
    return _openplot


def _real(v):
    """A height as a number, or None - NaN from a pandas column counts as None.

    A missing height arrives as NaN once it has been in a DataFrame column, and
    NaN fails every comparison, so `is None` let it through to be compared."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return None if v != v else v


def _run_floorchange(job, img, out_dir):
    """Floors in the 2017 survey against height from the 2022 DSM.

    Unlike every other task here this one reads no imagery. Its two epochs are
    a vector survey and a surface model, and the AOI is the only thing it takes
    from the map. `img` is accepted so the job plumbing is unchanged, and is
    used only to anchor the CRS.

    The judgement about what the numbers support lives in floorchange.py; this
    function is the plumbing around it.
    """
    import floorchange as FC
    import geopandas as gpd
    import height as H

    params = job.get("params") or {}
    geo = os.environ.get("GEO_DATA_DIR") or r"D:\GEO_SERVE"
    survey_path = params.get("survey_gpkg") or os.path.join(geo, "Ongole_survey_2017.gpkg")
    ctx_path = params.get("context_gpkg") or os.path.join(geo, "_reference", "ongole_context.gpkg")
    if not os.path.exists(survey_path):
        raise ValueError(
            "the 2017 survey layer is not on this machine. Run "
            "local-server/prepare_survey_2017.py, then sync_geo.bat push")

    aoi = _aoi_in_crs(params.get("aoi"), "EPSG:32644")
    if aoi is None or aoi.is_empty:
        raise ValueError("draw an area first - this tool runs building by "
                         "building and the whole city is 48,968 of them")

    _progress(job["id"], 0.04)
    gdf = gpd.read_file(survey_path, layer="buildings_2017", bbox=aoi.bounds)
    # Which surveyed buildings count as "in this area": the ones whose
    # centre is inside it, the same rule the building tool uses, so the
    # two tools mean the same thing by the drawn shape. `intersects`
    # took every record that so much as touched the line, and on an
    # Ongole AOI that put 19 % of the reported area outside it. A
    # surveyed footprint is never cut: it is a record, not a
    # measurement of pixels, so it is in or out whole.
    gdf = gdf[gdf.geometry.centroid.within(aoi)]
    if not len(gdf):
        return {"layers": {}, "stats": {"model": "floorchange", "kind": "building",
                                        "features": {}, "classes": {},
                                        "note": "no surveyed 2017 buildings in that area"}}
    db.update_job(job["id"], stats={"model": "floorchange", "surveyed": int(len(gdf))})

    # The buildings about to be assessed, drawn now rather than at the end.
    #
    # This task reads no imagery and has no window loop: it hands every
    # footprint in the area to the height server in one request and waits,
    # which on a few hundred buildings is the bulk of the run. Until now that
    # wait showed a moving bar over an empty map. These are the surveyed
    # footprints as recorded - not a detection and not a verdict, so they go
    # out as a preview and are replaced by the classified polygons the moment
    # the job finishes.
    try:
        import livefeed
        livefeed.preview_from_geoms(out_dir, list(gdf.geometry), gdf.crs,
                                    layer="buildings", window=1,
                                    max_shapes=1500)
    except Exception as e:
        print(f"[floorchange] live preview skipped: {e}", flush=True)

    industrial = municipal = None
    if os.path.exists(ctx_path):
        try:
            industrial = gpd.read_file(ctx_path, layer="industrial_zones")
            municipal = gpd.read_file(ctx_path, layer="municipal_boundary")
        except Exception as e:
            print(f"[floorchange] context layers unreadable, continuing without: {e}",
                  flush=True)

    # ── which two records are being compared ─────────────────────
    #
    # This model began with one possible answer: floors counted by the ULB in
    # 2017, against height measured from the 2022 drone flight, because that
    # flight was the only elevation surface the host held. The label said
    # "2017 -> 2022" and the note said an epoch pick was meaningless, and
    # both were true at the time.
    #
    # The host now serves three surfaces - a 2017 satellite nDSM, the 2022
    # drone DSM/DTM and a 2026 satellite nDSM - so a floor count can be taken
    # from any of them, and a change can be read between any two. The pick is
    # therefore real, and refusing it would be refusing data we hold.
    #
    # EPOCH_A may be the survey, in which case the earlier floor count is the
    # one the ULB recorded and the comparison is a record against a
    # measurement - the original model, unchanged, still the default, and
    # still the only one where the earlier number was counted rather than
    # inferred. Otherwise both sides are measured, and the comparison is one
    # surface against another.
    SURVEY = "survey_2017"
    epoch_a = str(params.get("epoch_a") or SURVEY)
    epoch_b = params.get("epoch_b")
    if not epoch_b:
        # The drone flight stays the default later epoch: it is the surface
        # this model's thresholds were calibrated against.
        epoch_b = H.epoch_for(year=2022, platform="drone") or "drone22"
    epoch_b = str(epoch_b)
    if epoch_a == epoch_b:
        raise ValueError("pick two different records to compare")

    known = {e.get("key"): e for e in H.epochs() if e.get("ready")}
    for key in ([epoch_a] if epoch_a != SURVEY else []) + [epoch_b]:
        if key not in known:
            raise ValueError(
                "%s is not an elevation survey this host serves. It has %s, "
                "and the 2017 municipal survey as %s."
                % (key, ", ".join(sorted(known)) or "none", SURVEY))

    def _measure(label):
        """Height per surveyed footprint against one elevation survey."""
        wgs_ = gdf.to_crs(4326)
        feats_ = [{"type": "Feature", "geometry": g.__geo_interface__,
                   "properties": {}} for g in wgs_.geometry]
        print("[floorchange] measuring {:,} footprints against {}"
              .format(len(feats_), label), flush=True)
        rows_, status_ = H.enrich(feats_, epoch=label)
        if len(rows_) != len(gdf):
            raise ValueError("height server returned %d rows for %d footprints "
                             "against %s; refusing to join by position"
                             % (len(rows_), len(gdf), label))
        # Without this the job still "succeeds": every height comes back None,
        # every building is filed unassessed, and the map shows a clean empty
        # result for what is actually an unreachable DSM machine.
        # "partial" is the normal state, not a fault: a footprint under a tree
        # or with too few DSM pixels legitimately comes back without a height,
        # and classify() files those as unassessed. Only a dead or absent
        # server is an error - those three states mean nothing got measured.
        if (status_ or {}).get("state") in ("failed", "not_configured", "error"):
            raise ValueError(
                "the %s heights could not be measured - the height server said %s%s"
                ". This tool needs the DSM machine awake; it is the only "
                "source of that epoch."
                % (label, (status_ or {}).get("state"),
                   ": " + status_["detail"] if (status_ or {}).get("detail") else ""))
        return rows_, status_

    # The height server wants EPSG:4326 and answers in input order, so every
    # join back below is positional - see height.enrich.
    _progress(job["id"], 0.10)
    rows, hstatus = _measure(epoch_b)
    _progress(job["id"], 0.60)

    gdf = gdf.reset_index(drop=True)
    # Named for the record they hold, not for a year: the later epoch is a
    # pick now, and a column called height_2022_m holding a 2026 measurement
    # is the kind of thing that survives into a handover unnoticed.
    gdf["height_b_m"] = [r["properties"].get("height_m") for r in rows]
    gdf["quality"] = [r["properties"].get("quality") for r in rows]
    gdf["mean_height_b_m"] = [r["properties"].get("mean_height_m") for r in rows]
    gdf["floors_b_est"] = [FC.floors_from_height(h) for h in gdf["height_b_m"]]
    # The old spellings stay as aliases while the default pair is the old
    # pair, so a saved map style, a report template or a QGIS project that
    # reads height_2022_m keeps working.
    if epoch_b in ("drone22", "dsm_2022"):
        gdf["height_2022_m"] = gdf["height_b_m"]
        gdf["mean_height_2022_m"] = gdf["mean_height_b_m"]
        gdf["floors_2022_est"] = gdf["floors_b_est"]

    if epoch_a == SURVEY:
        # The original comparison: a counted floor against a measured height.
        # classify() knows that the earlier number is a CLASS, not a
        # measurement, and only calls a building grown where the later height
        # is an outlier for that class - which is the right test when one
        # side was counted and the other inferred.
        gdf["floors_a"] = gdf["floors_2017"]
        gdf["height_a_m"] = None
        verdicts = [FC.classify(fa, h, q, m) for fa, h, q, m
                    in zip(gdf["floors_a"], gdf["height_b_m"], gdf["quality"],
                           gdf["mean_height_b_m"])]
        calib = None
    else:
        # Two measured surfaces. The earlier number is now an estimate too, so
        # the class-outlier test no longer applies: both sides carry the same
        # kind of error, and what separates a real storey from that error is
        # the scatter of the buildings that did not change. That is exactly
        # what the change pass calibrates, so the same code does it here
        # rather than a second rule that could disagree with the first.
        import heightchange as HC
        rows_a, hstatus_a = _measure(epoch_a)
        gdf["height_a_m"] = [r["properties"].get("height_m") for r in rows_a]
        gdf["quality_a"] = [r["properties"].get("quality") for r in rows_a]
        gdf["floors_a"] = [FC.floors_from_height(h) for h in gdf["height_a_m"]]
        hstatus = {"epoch_b": hstatus, "epoch_a": hstatus_a}
        calib = HC.calibrate([(a, b) for a, b in
                              zip(gdf["height_a_m"], gdf["height_b_m"])
                              if _real(a) is not None and _real(b) is not None])
        bar = float(calib.get("bar_m") or HC.MIN_DELTA_M)
        off = float(calib.get("offset_m") or 0.0)
        verdicts = []
        for a, b, q in zip(gdf["height_a_m"], gdf["height_b_m"], gdf["quality"]):
            a, b = _real(a), _real(b)
            if str(q or "").startswith("copied_from"):
                verdicts.append(("unassessed", "none",
                                 "the later elevation surface here is a copy of the "
                                 "earlier one, not a new measurement"))
                continue
            if a is None or b is None:
                verdicts.append(("unassessed", "none",
                                 "not measurable on both surfaces"))
                continue
            # The offset between the two surfaces is removed before the
            # comparison; what is left is the part that is about the building.
            d = (b - a) - off
            if abs(d) < bar:
                verdicts.append(("consistent", "medium",
                                 "the two surfaces agree to within this "
                                 "scene's own noise (%.2f m)" % bar))
            elif d > 0:
                verdicts.append(("vertical-growth", "medium",
                                 "stands %.2f m taller on %s, past the "
                                 "%.2f m bar" % (d, epoch_b, bar)))
            else:
                verdicts.append(("possible-removal", "medium",
                                 "stands %.2f m shorter on %s, past the "
                                 "%.2f m bar" % (-d, epoch_b, bar)))
    gdf["verdict"] = [v[0] for v in verdicts]
    gdf["confidence"] = [v[1] for v in verdicts]
    gdf["note"] = [v[2] for v in verdicts]
    # Shown only where a verdict rests on it, so nobody reads a delta of +1 as
    # a finding when the module has just called the building consistent.
    gdf["floor_delta"] = [
        (int(e) - int(f)) if (e is not None and f is not None
                              and e == e and f == f and str(v) != "unassessed")
        else None
        for e, f, v in zip(gdf["floors_b_est"], gdf["floors_a"], gdf["verdict"])]

    # How much, in metres and in storeys, said in words on every feature.
    #
    # "Vertical growth" is a verdict about method; it does not tell an
    # operator whether a building gained one floor or three, and that is the
    # thing a notice is written about. The verdict stays - it carries the
    # confidence and the noise bar - and the magnitude is reported beside it
    # rather than instead of it.
    def _height_delta(a_m, b_m):
        try:
            a_m, b_m = float(a_m), float(b_m)
        except (TypeError, ValueError):
            return None
        if a_m != a_m or b_m != b_m:
            return None
        return round(b_m - a_m, 2)

    gdf["height_delta_m"] = [_height_delta(a_m, b_m) for a_m, b_m
                             in zip(gdf["height_a_m"], gdf["height_b_m"])]

    def _label(d, verdict):
        if verdict == "unassessed" or d is None or d != d:
            return "not assessed"
        d = int(d)
        if d == 0:
            return "no floor change"
        return "%+d floor%s" % (d, "" if abs(d) == 1 else "s")

    gdf["change_label"] = [_label(d, v) for d, v
                           in zip(gdf["floor_delta"], gdf["verdict"])]
    # A coarse band, so the map can colour by size of change rather than by
    # verdict alone. Everything past two floors shares a band: the surfaces
    # resolve a storey, not a storey and a half, so +4 against +5 is a
    # distinction the measurement cannot actually support.
    def _band(d, verdict):
        if verdict == "unassessed" or d is None or d != d:
            return "unassessed"
        d = int(d)
        if d >= 2:
            return "up_2plus"
        if d == 1:
            return "up_1"
        if d <= -2:
            return "down_2plus"
        if d == -1:
            return "down_1"
        return "same"

    gdf["change_band"] = [_band(d, v) for d, v
                          in zip(gdf["floor_delta"], gdf["verdict"])]

    gdf = FC.enrich_context(gdf, industrial, municipal)
    _progress(job["id"], 0.80)

    sink = _Sink(out_dir / "results.gpkg", gdf.crs)
    totals, classes = {}, {}
    CLASS_NOTE = {
        "vertical-growth": "measured taller in 2022 than its recorded class supports",
        "possible-removal": "measured far shorter than its recorded class, or nothing found",
        "consistent": "2022 height sits inside the range for its recorded 2017 class",
        "unassessed": "no 2017 floor count, or no usable 2022 measurement",
    }
    for name in ("vertical-growth", "possible-removal", "consistent", "unassessed"):
        sub = gdf[gdf["verdict"] == name]
        if not len(sub):
            continue
        # A python list holding None and ints becomes a float column, and the
        # Nones come back as NaN - which int() refuses and JSON cannot carry.
        # Both conversions have to treat NaN as the missing value it is.
        def _i(v):
            try:
                v = float(v)
            except (TypeError, ValueError):
                return None
            return None if v != v else int(v)

        def _f(v):
            try:
                v = float(v)
            except (TypeError, ValueError):
                return None
            return None if v != v else round(v, 2)

        # The issued data model, as the survey spells it. Resolved once per
        # layer rather than per feature, and tolerant of a survey GeoPackage
        # built before the preparation script carried the whole model - a
        # field that is not there comes out empty rather than failing the job.
        import datamodel as DM
        lower = {str(c).lower(): c for c in sub.columns}
        dm_cols = {f: lower[f.lower()] for f in DM.FIELDS[DM.BUILDINGS]
                   if f.lower() in lower}

        props = []
        for r in sub.itertuples():
            rec = {f: getattr(r, col, None) for f, col in dm_cols.items()}
            rec["ULB_CODE"] = rec.get("ULB_CODE") or DM.ULB_CODE
            props.append({
                **DM.coerce_record(rec),
                "verdict": name, "confidence": r.confidence, "note": r.note,
                "floors_2017": _i(r.floors_2017) or 0,
                # The pair actually compared, named on every feature so a
                # popup, a report and a handover file can never attribute a
                # measurement to the wrong survey.
                "epoch_a": epoch_a, "epoch_b": epoch_b,
                "floors_a": _i(getattr(r, "floors_a", None)),
                "floors_b_est": _i(getattr(r, "floors_b_est", None)),
                "floor_delta": _i(r.floor_delta),
                # The marking asked for: how many storeys, which way, how
                # many metres that was measured from, and a phrase that can
                # go straight onto a map label or into a notice.
                "change_label": getattr(r, "change_label", None),
                "change_band": getattr(r, "change_band", None),
                "height_delta_m": _f(getattr(r, "height_delta_m", None)),
                "height_a_m": _f(getattr(r, "height_a_m", None)),
                "height_b_m": _f(getattr(r, "height_b_m", None)),
                # Kept under the old names too while the default pair is the
                # old pair, so nothing downstream that reads them breaks.
                "floors_2022_est": _i(getattr(r, "floors_2022_est", None)),
                "height_2022_m": _f(getattr(r, "height_2022_m", None)),
                "mean_height_2022_m": _f(getattr(r, "mean_height_2022_m", None)),
                "measurement_quality": r.quality,
                "lu_class": r.lu_class, "luse_det": r.luse_det,
                "industrial_zone": r.industrial_zone,
                "in_industrial_zone": bool(r.in_industrial_zone),
                "inside_municipal_limit": (None if r.inside_municipal_limit is None
                                           else bool(r.inside_municipal_limit)),
                "ward_no": _i(r.ward_no),
                "locality": r.locality, "road_name": r.road_name,
                "old_h_no": r.old_h_no, "bld_id": r.bld_id,
                "area_m2_2017": _f(r.area_m2_2017) or 0.0,
            })
        sink.add(name, list(sub.geometry), props)
        totals[name] = len(sub)
        area = float(sub.geometry.area.sum())
        classes[name] = {"count": len(sub), "area_m2": round(area, 2),
                         "area_ha": round(area / 1e4, 4), "note": CLASS_NOTE[name]}

    # The roll-up the module argues is the trustworthy reading. The flag bar is
    # set so ~15% of any class clears it, so a ward near 15% is unremarkable
    # and one well above it is worth a visit.
    by_ward, by_use = {}, {}
    assessed = gdf[gdf["verdict"] != "unassessed"]
    for key, col, dest in (("ward", "ward_no", by_ward), ("use", "lu_class", by_use)):
        if col not in assessed.columns:
            continue
        for val, grp in assessed.groupby(col):
            n = len(grp)
            flagged = int((grp["verdict"] == "vertical-growth").sum())
            if col == "ward_no":
                if val != val:
                    continue          # NaN ward: nothing to roll up under
                k = str(int(val))
            else:
                k = str(val)
            dest[k] = {"assessed": n, "growth_flagged": flagged,
                       "pct": round(100.0 * flagged / n, 1) if n else 0.0}

    _progress(job["id"], 1.0)
    def _ep(key):
        if key == SURVEY:
            return {"key": key, "name": "2017 municipal survey",
                    "source": "surveyed floor count", "year": 2017}
        e = known.get(key) or {}
        return {"key": key, "name": e.get("label") or key,
                "source": "height measured from the surface model",
                "year": e.get("year"), "platform": e.get("platform"),
                "gsd_m": e.get("gsd_m"), "note": e.get("note")}

    if epoch_a == SURVEY:
        caveat = ("2017 floors were surveyed, the later floors are estimated "
                  "from a surface model. One side was counted and the other "
                  "inferred, so a per-building disagreement cannot be "
                  "separated into real growth and measurement error. Read "
                  "the ward table, not the pins.")
        calibration = {"cuts_m": FC.CUTS, "baseline_flag_rate_pct": 15,
                       "exact_agreement_pct": 54,
                       "basis": "recorded floor class vs measured height"}
    else:
        caveat = ("Both floor counts are estimated from surface models, so "
                  "neither side was counted on the ground. The bar a change "
                  "must clear is measured from the buildings that did not "
                  "change in this scene, which is the only thing that "
                  "separates a real storey from the difference between two "
                  "surfaces. Where the two surfaces were built the same way "
                  "- a storey count at a fixed height per floor - the "
                  "calibration says so rather than reporting a perfect "
                  "agreement it has not earned.")
        calibration = dict(calib or {},
                           basis="measured height on both surfaces")

    stats = {
        "model": "floorchange", "kind": "building",
        "epoch_a": _ep(epoch_a),
        "epoch_b": _ep(epoch_b),
        "surveyed_in_aoi": int(len(gdf)),
        "assessed": int(len(assessed)),
        "features": totals,
        "classes": classes,
        # How many buildings changed by how much, which is the question a
        # verdict breakdown cannot answer. Ordered as a reader would say it:
        # biggest gain down to biggest loss.
        "by_floor_change": {
            k: int((gdf["change_band"] == k).sum())
            for k in ("up_2plus", "up_1", "same", "down_1", "down_2plus",
                      "unassessed")
            if int((gdf["change_band"] == k).sum())
        },
        "floor_change_note": (
            "up_1 is one storey taller, up_2plus two or more. The surfaces "
            "resolve a storey and not a half, so larger gains share a band "
            "rather than being reported to a precision the measurement does "
            "not have. Every feature also carries floor_delta as a signed "
            "number, height_delta_m in metres, and change_label as text."),
        "by_ward": dict(sorted(by_ward.items(), key=lambda kv: -kv[1]["pct"])),
        "by_land_use": by_use,
        "in_industrial_zone": int(gdf["in_industrial_zone"].sum()),
        "calibration": calibration,
        "height_server": hstatus,
        "caveat": caveat,
    }
    return {"layers": totals, "stats": stats}


def _run_openplot(job, img, out_dir):
    """Vacant and undeveloped plots, as separate polygons.

    The model has only ever seen plots at 0.195 m, and a plot is defined by
    how big it is, so the imagery is resampled to that whatever it arrives
    as - running a 3 cm ortho at native scale shows it a world where every
    parcel is forty times too large.
    """
    import openplot_arch as OP
    import shapely.geometry
    from rasterio.features import shapes
    from rasterio.transform import from_origin

    params = job.get("params") or {}
    score_thr = float(params.get("threshold") or OP.SCORE_THR)
    net = _openplot_model()

    with rasterio.open(img["cog_path"]) as src:
        if not src.crs or not src.crs.is_projected:
            raise ValueError("open plot needs projected imagery")
        aoi = _aoi_in_crs(params.get("aoi"), src.crs)
        if aoi is None:
            raise ValueError("open plot runs inside a drawn area: pass an aoi")
        bx0, by0, bx1, by1 = aoi.bounds
        work = OP.WORK_GSD
        W = max(OP.TILE, int(round((bx1 - bx0) / work)))
        H = max(OP.TILE, int(round((by1 - by0) / work)))
        T = from_origin(bx0, by1, work, work)
        step = OP.TILE - 128                       # overlap, so a plot on a seam survives
        cells = [(x, y) for y in _grid(H, OP.TILE, step) for x in _grid(W, OP.TILE, step)]
        db.update_job(job["id"], stats={"windows": len(cells), "gsd": work, "model": "openplot"})

        from rasterio.vrt import WarpedVRT
        geoms, props = [], []
        with WarpedVRT(src, crs=src.crs, transform=T, width=W, height=H,
                       resampling=Resampling.average) as vrt:
            for n, (x, y) in enumerate(cells):
                if _cancelled(job["id"]):
                    return None
                w_ = min(OP.TILE, W - x)
                h_ = min(OP.TILE, H - y)
                arr = vrt.read([1, 2, 3], window=Window(x, y, w_, h_),
                               out_shape=(3, OP.TILE, OP.TILE), resampling=Resampling.average)
                rgb = np.ascontiguousarray(arr.transpose(1, 2, 0)).astype(np.uint8)
                _progress(job["id"], 0.9 * (n + 1) / len(cells))
                if rgb.max() < 10:
                    continue
                x_t = OP.normalise(rgb)
                if getattr(net, "_half", False):
                    x_t = x_t.half()
                x_t = x_t.to(net._device)
                scores, masks = _on_gpu(job["id"], lambda: OP.infer(net, x_t, score_thr))
                if len(scores) == 0:
                    continue
                sx, sy = w_ / OP.TILE, h_ / OP.TILE
                first = len(geoms)
                for s_, m_ in zip(scores.tolist(), (masks > OP.MASK_THR).cpu().numpy()):
                    mm = m_.astype(np.uint8)
                    if not mm.any():
                        continue
                    tt = from_origin(bx0 + x * work, by1 - y * work, work * sx, work * sy)
                    for g, v in shapes(mm, mask=mm.astype(bool), transform=tt):
                        if v != 1:
                            continue
                        poly = shapely.geometry.shape(g)
                        if not poly.is_valid:
                            poly = poly.buffer(0)
                        poly = poly.intersection(aoi).simplify(work)
                        if poly.is_empty or poly.area < 120:
                            continue
                        geoms.append(poly)
                        props.append({"score": round(float(s_), 3),
                                      # The SOP's confidence score. Same
                                      # number as `score`, under the name the
                                      # attribute table asks for, so a plot
                                      # answers that row like every other
                                      # feature the platform reports.
                                      "confidence": round(float(s_), 4),
                                      "area_m2": round(poly.area, 1)})
                # This tile's plots, while the next tiles are read.
                #
                # Provisional: tiles overlap by 128 px so that a plot on a
                # seam survives, which means the same plot is found twice and
                # one copy is dropped afterwards - and every boundary here is
                # a 19.5 cm staircase off the segmenter, squared up only at
                # the end. What is drawn now is therefore more plots, and
                # rougher ones, than the result will contain.
                if len(geoms) > first:
                    import livefeed
                    livefeed.preview_from_geoms(
                        out_dir, geoms[first:], src.crs, layer="openareas",
                        window=n + 1, simplify_m=work)

    # Plots found twice on overlapping tiles are one plot.
    keep_g, keep_p = [], []
    for g, p in sorted(zip(geoms, props), key=lambda t: -t[1]["score"]):
        if any(g.intersection(k).area > 0.5 * min(g.area, k.area) for k in keep_g):
            continue
        keep_g.append(g); keep_p.append(p)

    # Square the boundaries up, the same way a building footprint is squared.
    #
    # A mask traced straight off the segmenter is a staircase of 19.5 cm
    # pixels with tree and shadow bumps along every edge, and a plot drawn
    # that way does not look like a parcel - which is what it is. The same
    # regularizer HiSup's footprints go through fits here for the same
    # reason: a plot boundary is a surveyed line, so it is straight, and its
    # corners are square far more often than not.
    #
    # Three differences from the building call, all because a plot is bigger
    # than a roof and its neighbours are a whole block:
    #   neighbour_m 40, not 25 - plots in one block share an orientation over
    #     a longer span than houses on one street
    #   min_edge 2.0 m, not 0.8 - a 1 m jog in a 600 m2 parcel is mask noise
    #   open_m 0.8 m - trims the bumps a tree canopy leaves on an edge
    # Run after the de-duplication so the neighbour vote sees every plot that
    # survived, not a tile's worth at a time.
    #
    # Geometries here are already in the raster's metre CRS (the shapes() call
    # above is given a map transform), so these are metres, not pixels - the
    # building call divides by gsd because it regularizes in pixel space.
    reg_tally = {}
    if bool(params.get("regularize", True)) and keep_g:
        try:
            from regularize import regularize_all
            reg, methods = regularize_all(keep_g, neighbour_m=40.0, simplify=0.5,
                                          min_edge=2.0, min_iou=0.65, open_m=0.8)
            for i, (r, m) in enumerate(zip(reg, methods)):
                if r is None or r.is_empty or r.geom_type != "Polygon":
                    keep_p[i]["boundary"] = "traced"
                    continue
                # Clip back inside the drawn area: squaring a corner can push
                # an edge out past the AOI the operator drew.
                r = r.intersection(aoi)
                if r.is_empty or r.geom_type != "Polygon":
                    keep_p[i]["boundary"] = "traced"
                    continue
                keep_g[i] = r
                keep_p[i]["area_m2"] = round(r.area, 1)
                keep_p[i]["boundary"] = m
                reg_tally[m] = reg_tally.get(m, 0) + 1
        except Exception as e:
            print(f"[openplot] boundary regularization skipped: {e}", flush=True)
    else:
        for p in keep_p:
            p["boundary"] = "traced"

    # Where each plot is. A vacant plot is acted on by a ward officer, so the
    # ward is the first thing anyone reading one needs, and until now the
    # layer carried a score and an area and nothing that placed it.
    survey_ctx, _est, roads_ctx = _use_context(aoi, src.crs,
                                               need=("survey", "roads"))
    placed = _place_attrs(keep_g, src.crs, survey_ctx, roads_ctx, keep_p,
                          source_date=img.get("captured"))

    sink = _Sink(out_dir / "results.gpkg", src.crs)
    sink.add("open_plots", keep_g, keep_p)
    _progress(job["id"], 1.0)
    total = round(sum(p["area_m2"] for p in keep_p), 1)
    return {"layers": sink.counts,
            "stats": {"model": "openplot", "work_gsd_m": work, "windows": len(cells),
                      "plots": len(keep_g), "area_m2": total,
                      "placed": placed, "data_model": "place fields only",
                      "place_note": ("Each plot carries the ULB, ward, "
                                     "locality and road of the surveyed "
                                     "buildings around it, and the date of "
                                     "the imagery it was found on. It carries "
                                     "no building or parcel id: a plot is not "
                                     "a building, and an id voted from "
                                     "neighbours would be invented."),
                      "area_ha": round(total / 1e4, 3), "score_thr": score_thr,
                      "boundary": dict(
                          reg_tally,
                          note=("Plot boundaries are squared up the same way "
                                "building footprints are: the traced mask is "
                                "simplified, turned to its own dominant "
                                "direction, rebuilt from straight edges, and "
                                "kept only where it still matches the traced "
                                "shape. `rectilinear` means that worked, "
                                "`rectangle` that the plot was near enough a "
                                "box to use one, `simplified` that the "
                                "straightened outline disagreed with the "
                                "trace and the smoothed trace was kept "
                                "instead. Every plot says which, in "
                                "`boundary`.")) if reg_tally else
                                {"state": "off"}}}


class _ProgressSpan:
    """Map a sub-run's own 0..1 onto a slice of this job's bar.

    For a task called from inside another that has no `progress_span` of its
    own: without this the bar runs to the end once per sub-run and starts
    again. One job runs at a time in this process, so swapping the module's
    progress function for the duration is safe.
    """

    def __init__(self, jid, lo, hi):
        self.jid, self.lo, self.hi = jid, lo, hi

    def __enter__(self):
        g = globals()
        self.orig = g["_progress"]
        orig, jid, lo, hi = self.orig, self.jid, self.lo, self.hi
        g["_progress"] = lambda j, p: orig(j, lo + (hi - lo) * min(max(p, 0.0), 1.0)
                                           if j == jid else p)
        return self

    def __exit__(self, *a):
        globals()["_progress"] = self.orig


def _patient(jid, label, fn):
    """Run one step of a 3D city model job, waiting out a full card.

    The cards are shared: someone else's work filling one is not this job
    failing. Out of memory frees what this process holds, waits - longer
    each time, up to two minutes - and runs the step again; anything else is
    a real error and is raised. Cancelling the job ends the wait.
    """
    wait = 20
    while True:
        try:
            return fn()
        except Exception as e:                                       # noqa: BLE001
            t = (type(e).__name__ + " " + str(e)).lower()
            if "out of memory" not in t and "outofmemory" not in t:
                raise
            if _cancelled(jid):
                return None
            free_vram()
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:                                        # noqa: BLE001
                pass
            _phase(jid, "%s: waiting for room on the graphics card (in use by other work)" % label)
            print("[scene3d] %s: card full, retrying in %d s" % (label, wait), flush=True)
            time.sleep(wait)
            wait = min(120, wait * 2)


def _run_scene3d(job, img, out_dir):
    """3D city model of the drawn area. See scene3d.py.

    Buildings come from this platform's building delineation and open plots
    from its open plot model; trees, cars, trucks and buses are found by
    name with the object finder. Every object is streamed to the map as it
    is found, then rebuilt by the 3D model - its own shape, texture and
    proportions - fitted to its outline. Each open plot gets a fence.

    The 3D step does not wait for the other detectors: it starts on the
    buildings as soon as they are found, and the rest join its list.
    """
    import threading
    import scene3d as S3
    jid = job["id"]
    params = job.get("params") or {}
    max_models = int(params.get("max_models") or S3.MAX_MODELS)
    if max_models <= 0:
        max_models = 10 ** 9           # no limit: every object gets its model
    work = out_dir / "scene3d"
    work.mkdir(parents=True, exist_ok=True)
    final_flag = work / "objects.final"
    if final_flag.exists():
        final_flag.unlink()

    def _layer(path, name, crs):
        try:
            import pyogrio
            if not path.exists() or name not in list(pyogrio.list_layers(str(path))[:, 0]):
                return []
            g = gpd.read_file(str(path), layer=name).to_crs(crs)
        except Exception as e:                                       # noqa: BLE001
            print("[scene3d] could not read %s/%s: %s" % (path, name, e), flush=True)
            return []
        out = []
        for x in g.geometry:
            if x is None or x.is_empty:
                continue
            if x.geom_type == "MultiPolygon":
                out.extend(p for p in x.geoms if not p.is_empty)
            elif x.geom_type == "Polygon":
                out.append(x)
        return out

    # 1. Buildings: the delineation run itself, streamed into THIS job's feed.
    _phase(jid, "finding buildings")
    bdir = out_dir / "run_buildings"
    bdir.mkdir(parents=True, exist_ok=True)
    # Version 3 - the paired segmenter - unless the run asks otherwise: it
    # separates touching roofs, which is what the 3D models are fitted to
    # (operator's choice, 2026-12-23). hisup_only: true asks for the single
    # detector instead.
    bjob = dict(job, params=dict(params, hisup_only=bool(params.get("hisup_only", False))))
    r1 = _patient(jid, "finding buildings", lambda: _run_hisup(
        bjob, img, bdir, progress_span=(0.0, 0.35), phase="finding buildings",
        live={"dir": out_dir, "kind": "final"}))
    if r1 is None:
        return None

    res3d, t3d = {}, None
    with rasterio.open(img["cog_path"]) as src:
        crs = src.crs
        aoi = _aoi_in_crs(params.get("aoi"), crs)
        if aoi is None or aoi.is_empty:
            raise ValueError("draw an area first")
        # The buildings with every attribute the delineation run gave them -
        # record match, ward, land use, floors, the issued fields - so this
        # run's buildings answer a click exactly as that task's do.
        bld_rows = []
        try:
            import pyogrio
            bp = bdir / "results.gpkg"
            if bp.exists() and "buildings" in list(pyogrio.list_layers(str(bp))[:, 0]):
                bg = gpd.read_file(str(bp), layer="buildings").to_crs(crs)
                for _, row in bg.iterrows():
                    g = row.geometry
                    if g is None or g.is_empty:
                        continue
                    if g.geom_type == "MultiPolygon":
                        g = max(g.geoms, key=lambda q: q.area)
                    if g.geom_type == "Polygon" and aoi.contains(g.centroid):
                        pr = {k: (None if (isinstance(v, float) and v != v) else v)
                              for k, v in row.drop(labels="geometry").items()}
                        bld_rows.append((g, pr))
        except Exception as e:                                       # noqa: BLE001
            print("[scene3d] building attributes unavailable: %s" % e, flush=True)
            bld_rows = [(g, {"area_m2": round(g.area, 2)})
                        for g in _layer(bdir / "results.gpkg", "buildings", crs)
                        if aoi.contains(g.centroid)]
        blds = [g for g, _ in bld_rows]

        # 1b. The 3D step starts on the buildings now, while the rest is found.
        objects = [{"cls": "building", "geom": g, "score": 1.0}
                   for g in sorted(blds, key=lambda g: -g.area)]
        cap = max_models
        for i, o in enumerate(objects):
            o["id"] = i
            o["how"] = "sam3d" if cap > 0 else None
            cap -= 1 if cap > 0 else 0
            o["model"] = o["how"] is not None
        S3.write_crops(src, objects, str(work))
        free_vram()

        def _run3d():
            res3d.update(S3.build_models(
                str(work), cancelled=lambda: _cancelled(jid),
                progress=lambda f: _progress(jid, 0.58 + 0.415 * f),
                phase=lambda t: _phase(jid, t)))
        t3d = threading.Thread(target=_run3d, name="scene3d-%s" % jid, daemon=True)
        t3d.start()

        # 2. Open plots: the open plot model, its own weights and script.
        _phase(jid, "finding open plots (3D buildings are being made meanwhile)")
        odir = out_dir / "run_openplots"
        odir.mkdir(parents=True, exist_ok=True)
        with _ProgressSpan(jid, 0.35, 0.43):
            r4 = _patient(jid, "finding open plots", lambda: _run_openplot(job, img, odir))
        plots = [g for g in _layer(odir / "results.gpkg", "open_plots", crs)
                 if aoi.contains(g.representative_point()) and g.area >= 20] if r4 is not None else []
        if plots:
            _live_geoms(out_dir, plots, crs, "open_plots", 0, simplify_m=0.2)

        # 3. Trees, cars, trucks and buses, found by name.
        _phase(jid, "finding trees and vehicles (3D buildings are being made meanwhile)")
        with _ProgressSpan(jid, 0.43, 0.56):
            found = _patient(jid, "finding trees and vehicles", lambda: S3.things(
                src, aoi, buildings=blds, cancelled=lambda: _cancelled(jid),
                progress=lambda f: _progress(jid, f)))
        if found is None:
            return None
        trees = [g for c, g, _ in found if c == "tree"]
        vehs = [(c, g, sc) for c, g, sc in found if c != "tree"]
        for i in range(0, len(trees), 200):
            _live_geoms(out_dir, trees[i:i + 200], crs, "trees", i // 200, simplify_m=0.1)
        if vehs:
            _live_geoms(out_dir, [g for _, g, _ in vehs], crs, "vehicles", 0)

        sink = _Sink(out_dir / "results.gpkg", crs)
        if bld_rows:
            sink.add("buildings", [g for g, _ in bld_rows], [pr for _, pr in bld_rows])
        if trees:
            sink.add("trees", trees, [{"area_m2": round(g.area, 2)} for g in trees])
        if vehs:
            sink.add("vehicles", [g for _, g, _ in vehs],
                     [{"kind": c, "area_m2": round(g.area, 2), "score": round(sc, 3)}
                      for c, g, sc in vehs])
        if plots:
            sink.add("open_plots", plots, [{"area_m2": round(g.area, 1)} for g in plots])

        # 4. The rest joins the 3D step's list: vehicles then trees within
        # the model limit; each open plot gets a fence.
        rest = ([{"cls": c, "geom": g, "score": sc} for c, g, sc in vehs]
                + [{"cls": "tree", "geom": g, "score": 1.0} for g in trees]
                + [{"cls": "openplot", "geom": g, "score": 1.0} for g in plots])
        for k, o in enumerate(rest):
            o["id"] = len(objects) + k
            if o["cls"] == "openplot":
                o["how"] = "fence"
            elif cap > 0:
                o["how"] = "sam3d"
                cap -= 1
            else:
                o["how"] = None
            o["model"] = o["how"] is not None
        objects += rest
        S3.write_crops(src, objects, str(work))
        final_flag.write_text(str(len(objects)))
        _progress(jid, 0.58)

    # 5. The 3D step finishes the list it was given.
    while t3d.is_alive():
        t3d.join(timeout=5)
        if _cancelled(jid):
            t3d.join(timeout=60)
            return None
    if res3d.get("state") == "cancelled":
        return None

    # The models go to the R2 bucket now, so the map loads them from Cloudflare
    # rather than through the tunnel (in the background; the run is done).
    try:
        import buildings as _B
        threading.Thread(target=_B.models_to_r2, args=(jid,), daemon=True).start()
    except Exception:                                                # noqa: BLE001
        pass
    n_sam = sum(1 for o in objects if o.get("how") == "sam3d")
    counts = {"buildings": len(blds), "trees": len(trees),
              "cars": sum(1 for c, _, _ in vehs if c == "car"),
              "trucks": sum(1 for c, _, _ in vehs if c == "truck"),
              "buses": sum(1 for c, _, _ in vehs if c == "bus"),
              "open_plots": len(plots)}
    stats = {
        "model": "scene3d", "features": counts, "objects": len(objects),
        # Chips where the object finder came within 10 of its 200-slot ceiling
        # (empty = no ceiling was reached, nothing was cut off).
        "sam_ceiling_chips": list(S3.SATURATED),
        "modelled": n_sam, "scene3d": res3d,
        "gsd": (r1.get("stats") or {}).get("gsd"),
        "note": ("Buildings come from this platform's building delineation and open plots "
                 "from its open plot model; trees and vehicles were found by name. %d objects "
                 "were rebuilt as 3D models fitted to their outlines, each open plot has a "
                 "fence, and anything past a model limit, if one is set, stands as a raised outline. Heights "
                 "come from the 3D model's reading of a top-down photograph, so treat them as "
                 "approximate." % n_sam),
    }
    if (r1.get("stats") or {}).get("align"):
        stats["align"] = r1["stats"]["align"]
    return {"layers": sink.counts, "stats": stats}


def _run_parking(job, img, out_dir):
    """Parking lots in the drawn area - the parking bundle's hybrid v4. See parking.py."""
    import parking as PK
    params = job.get("params") or {}
    if not PK.available():
        raise ValueError("the parking weights are not on this server (weights/parking/)")
    with rasterio.open(img["cog_path"]) as src:
        if not src.crs or not src.crs.is_projected:
            raise ValueError("parking detection needs projected imagery")
        aoi = _aoi_in_crs(params.get("aoi"), src.crs)
        if aoi is None:
            raise ValueError("parking detection runs inside a drawn area: pass an aoi")
        db.update_job(job["id"], stats={"model": "parking"})
        sink = _Sink(out_dir / "results.gpkg", src.crs)
        lots = _on_gpu(job["id"], lambda: PK.detect(
            src, aoi, cancelled=lambda: _cancelled(job["id"]),
            progress=lambda f: _progress(job["id"], f)))
        if lots is None:
            return None
        if lots:
            sink.add("parking", [g for g, _ in lots],
                     [dict(p, captured=img.get("captured")) for _, p in lots])
    total = round(sum(p["area_m2"] for _, p in lots), 1)
    return {"layers": sink.counts,
            "stats": {"model": "parking", "features": {"parking": len(lots)},
                      "lots": len(lots), "area_m2": total,
                      "note": ("Parking surface found at 0.20 m, kept where it is "
                               "not a street and holds at least two vehicles "
                               "seen at 0.06 m; lots closer than 10 m merged.")}}
