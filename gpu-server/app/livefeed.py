"""The job's live feed: what a run has found so far, while it is still running.

Building delineation has streamed its footprints window by window since it was
written - the map fills in as the job works instead of showing a bar for
minutes and everything at once at the end. Every other task wrote its layers
only when it finished, so the operator watched a progress bar over an empty
map and had no way to tell a long run from a stuck one.

This module is that streaming, taken out of the building task and made
general, so every task can feed the map and a task added later gets it by
calling one function.

TWO KINDS OF RECORD, AND WHY THE DISTINCTION MATTERS
----------------------------------------------------
`final`   - this feature is part of the result. The window that produced it
            produced it for keeps, so the map can count it, measure it and
            export it. Building delineation is the one task whose windows
            work this way.

`preview` - provisional. Most models here deliberately do NOT finish a window
            on its own: road extraction and land cover accumulate class
            probabilities across the whole area and take one argmax at the
            end, precisely so that no seam appears where two windows meet;
            open plot finds the same plot on two overlapping tiles and keeps
            one; building change cannot judge anything until both epochs are
            delineated. For those, what a window knows is a provisional view
            of its own patch, worth showing and worth nothing else.

A preview is therefore drawn, and only drawn. It is never counted, never
measured, never exported, and it is removed when the authoritative result
arrives. That rule is what makes this safe to add everywhere: a run's numbers
and files are exactly what they were before this existed.

Line-delimited JSON, appended and flushed per window. A reader takes the whole
lines it finds and comes back for the rest - no locking, and no chance of
reading a half-written record.
"""
import json

import numpy as np

# A preview is a sketch of the window, not a tracing of it. These caps are
# what stop a 1024 px window of scattered vegetation from putting ten
# thousand rings through the tunnel on every tick: the feed is a view of the
# job and must never become a cost the job can feel.
SCALE = 4              # downsample the mask this much before tracing it
MAX_SHAPES = 300       # biggest N shapes per window; the rest are specks
MIN_PX = 40            # at SCALE, so ~640 full-resolution pixels


def feed_path(out_dir):
    return out_dir / "live.jsonl"


def write(out_dir, recs):
    """Append records to the feed. Never raises: the feed is not the job."""
    if not recs:
        return 0
    try:
        with open(feed_path(out_dir), "a", encoding="utf-8") as fh:
            for r in recs:
                fh.write(json.dumps(r) + "\n")
            fh.flush()
        return len(recs)
    except Exception as e:
        print(f"[live] feed skipped: {e}", flush=True)
        return 0


def _to_wgs84(xs, ys, src_crs):
    from rasterio.warp import transform as warp_transform
    if src_crs is None:
        return list(xs), list(ys)
    lon, lat = warp_transform(src_crs, "EPSG:4326", list(xs), list(ys))
    return lon, lat


def preview_from_mask(out_dir, mask, transform, src_crs, *, layer,
                      window=0, group="main", props=None,
                      scale=SCALE, min_px=MIN_PX, max_shapes=MAX_SHAPES):
    """Sketch a boolean mask as a few rings and append them as previews.

    `transform` is the affine of `mask` at its own resolution; the
    downsampling applied here is undone against it, so the rings land on the
    ground where the mask says they are.

    Contours rather than rasterio.features.shapes: shapes() walks every pixel
    boundary and returns a staircase with a vertex per pixel edge, which for a
    sketch is thousands of times more detail than is wanted and costs more to
    produce. OpenCV gives the outline of each blob directly.

    Holes are traced too, and this is not a refinement. A road network is one
    connected blob whose outer boundary encloses every city block inside it -
    so an outer-contour-only sketch of a road mask paints the blocks solid and
    claims the model called a whole neighbourhood road. Measured on an Ongole
    2017 window: one outer ring, and the ground it covered was mostly
    buildings. RETR_CCOMP gives each blob with its holes, which is what the
    mask actually says.
    """
    try:
        import cv2
        m = np.asarray(mask)
        if m.dtype != np.uint8:
            m = m.astype(np.uint8)
        if not m.any():
            return 0
        s = max(1, int(scale))
        if s > 1:
            h, w = m.shape
            m = cv2.resize(m, (max(1, w // s), max(1, h // s)),
                           interpolation=cv2.INTER_NEAREST)
            if not m.any():
                return 0
        cnts, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts or hier is None:
            return 0
        hier = hier[0]
        # Each blob with the holes punched in it. A hole smaller than the
        # same floor as a blob is left filled: at this scale it is a gap of a
        # few pixels, and drawing it costs more than it tells anyone.
        holes = {}
        for i, h in enumerate(hier):
            parent = int(h[3])
            if parent >= 0 and abs(cv2.contourArea(cnts[i])) >= min_px:
                holes.setdefault(parent, []).append(cnts[i])
        keep = []
        for i, h in enumerate(hier):
            if int(h[3]) >= 0:
                continue                     # a hole, handled with its parent
            c = cnts[i]
            if len(c) < 3:
                continue
            a = abs(cv2.contourArea(c))
            if a < min_px:
                continue
            keep.append((a, i, c))
        if not keep:
            return 0
        keep.sort(key=lambda t: -t[0])
        recs = []
        for _a, i, c in keep[:max_shapes]:
            rings = []
            for raw in [c] + holes.get(i, []):
                # A sketch outline, simplified in pixels before projecting.
                r = cv2.approxPolyDP(raw, 1.5, True)
                if len(r) < 3:
                    continue
                px = r[:, 0, 0].astype(np.float64) * s + s * 0.5
                py = r[:, 0, 1].astype(np.float64) * s + s * 0.5
                xs, ys = transform * (px, py)
                lon, lat = _to_wgs84(xs, ys, src_crs)
                ring = [[round(float(u), 7), round(float(v), 7)]
                        for u, v in zip(lon, lat)]
                ring.append(ring[0])
                rings.append(ring)
            if not rings:
                continue
            recs.append(_rec(layer, group, window,
                             {"type": "Polygon", "coordinates": rings}, props))
        return write(out_dir, recs)
    except Exception as e:
        print(f"[live] mask preview skipped: {e}", flush=True)
        return 0


def preview_from_geoms(out_dir, geoms, src_crs, *, layer, window=0,
                       group="main", props=None, simplify_m=0.0,
                       max_shapes=MAX_SHAPES):
    """Append shapely geometries, already in `src_crs`, as previews."""
    try:
        import geopandas as gpd
        gl = [g for g in geoms if g is not None and not g.is_empty]
        if not gl:
            return 0
        if len(gl) > max_shapes:
            gl = sorted(gl, key=lambda g: -g.area)[:max_shapes]
            props = None          # the pairing is gone, so send no attributes
        gs = gpd.GeoSeries(gl, crs=src_crs)
        if simplify_m:
            gs = gs.simplify(simplify_m)
        gs = gs.to_crs(4326)
        recs = []
        for i, g in enumerate(gs):
            gj = _geojson(g)
            if gj is None:
                continue
            recs.append(_rec(layer, group, window, gj,
                             props[i] if props and i < len(props) else None))
        return write(out_dir, recs)
    except Exception as e:
        print(f"[live] geometry preview skipped: {e}", flush=True)
        return 0


def _round(o):
    """Seven decimal places is about a centimetre of longitude. Carrying the
    other nine of a float64 would triple the size of the feed to describe a
    sketch to a precision the sketch does not have."""
    if isinstance(o, (list, tuple)):
        return [_round(v) for v in o]
    if isinstance(o, float):
        return round(o, 7)
    return o


def _geojson(g):
    """A plain dict, so the feed carries geometry and not shapely objects."""
    try:
        import shapely.geometry
        gj = shapely.geometry.mapping(g)
        t = gj.get("type")
        if t not in ("Polygon", "MultiPolygon", "LineString", "MultiLineString"):
            return None
        return {"type": t, "coordinates": _round(gj["coordinates"])}
    except Exception:
        return None


def _rec(layer, group, window, geom, props):
    rec = {"kind": "preview", "layer": layer, "group": group,
           "w": int(window), "geom": geom}
    if props:
        for k, v in props.items():
            if v is not None and k not in rec:
                rec[k] = v
    return rec
