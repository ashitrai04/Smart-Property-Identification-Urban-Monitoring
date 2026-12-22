"""Straighten and regularise building outlines, using the drone image itself.

    python align_buildings.py --gpkg results.gpkg --ortho Ongole_ORI_V3.tif --out aligned.gpkg

Two faults, fixed together; everything else is passed through untouched.

1. Turned outlines. Some footprints come out off the building's real axis -
   a roof seen at an angle, a blurred eave, a shadow pulling the mask. On the
   5 km drone run, 8.8% sit 6+ degrees off their neighbours, and against the
   2017 survey 62-80% of those are wrong. The neighbours alone cannot fix
   them, since some buildings really are turned; the image can. The roof-edge
   direction read from the 3 cm ortho agrees with the survey to 1.8 degrees
   (median). An outline off its neighbours is turned to that angle about its
   own centre - unless the image agrees with it, i.e. it really is turned.

2. Irregular outlines - any shape a building is not: a triangle, a skewed
   four-sided outline, a ragged edge (more than 15% of the perimeter off the
   building's axis), or a staircase of short jogs (two or more sides under
   2 m). Each is rebuilt with square corners on its axis, ignoring jogs - so a
   real L, T or U building keeps its shape - or, where that no longer fits,
   replaced by the tightest rectangle on that axis that still covers it.
   Either way the new shape must keep at least 92% of the outline the model
   drew (and be at most 1.6x its size): an earlier best-IoU rectangle slid off
   part of the building to fit tighter, keeping a median 83% of it.
   (The server's own regularize() handed the image angle was tried first and
   measured worse: it falls back to the shape's own rectangle.)

Neighbours: no correction pushes into another building. A sliver of up to 3%
is given up; a regular shape packed in by regular neighbours may be trimmed to
them if it stays square-cornered; otherwise the outline is left as drawn. A
final pass then guarantees no two outlines share ground - the smaller gives up
the shared strip, the run's own overlap rule.

Measured on the 5 km drone run (47,443 buildings): 4,657 outlines changed;
off-axis irregular 950 -> 294, stair-stepped 2,816 -> 1,140; every regularised
shape keeps >= 92% of its outline (median 93-97%); changed outlines wrong by
more than 6 degrees against the survey 52% -> 15%; overlapping pairs 0; total
built area 4.403 -> 4.420 km2; untouched outlines byte-identical.

Every attribute is copied. Two fields record what was done: angle_fix_deg
(0 where not turned) and angle_note. No model runs here.
"""
import argparse
import math
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gpu-server" / "app"))

OFF_NEIGHBOURS_DEG = 6.0    # only outlines this far off their neighbours are looked at
IMAGE_DISAGREES_DEG = 2.0   # ...and turned only when the image disagrees by this much
MAX_TURN_DEG = 40.0
NEIGHBOUR_M = 25.0
READ_GSD = 0.12             # the ortho is read at 12 cm: a 7 m roof edge is ~60 px
SQUARE = True               # irregular outlines are made regular (square corners; L/T/U shapes kept)
IRREGULAR_SHARE = 0.15      # an outline with more than this share of its perimeter off its axis is irregular
OFF_AXIS_DEG = 12.0         # ...where an edge more than this far from the axis or its right angle is off it
RECTILINEAR_IOU = 0.72      # a square-cornered rebuild must still match the outline this well
COVER = 0.92                # a regularised shape must keep this share of the outline the model drew
MAX_GROW = 1.6              # ...and be no larger than this many times it
JOG_M = 2.0                 # sides shorter than this are jogs; two or more make an outline jagged
MIN_RECT_IOU = 0.5          # the best rectangle must still share this much with the outline


def _main_poly(p):
    from shapely import make_valid
    p = p if p.is_valid else make_valid(p)
    if p.geom_type != "Polygon":
        ps = [q for q in getattr(p, "geoms", []) if q.geom_type == "Polygon"]
        p = max(ps, key=lambda q: q.area) if ps else p.buffer(0)
    return p


def _signed(a, b):
    """b - a on the 90-degree circle, radians in [-pi/4, pi/4)."""
    return ((b - a + math.pi / 4) % (math.pi / 2)) - math.pi / 4


def image_angle(src, poly):
    """Dominant edge direction along the outline (mod 90deg) and its agreement 0..1."""
    import rasterio
    from rasterio.features import rasterize
    from rasterio.windows import from_bounds
    from scipy import ndimage
    x0, y0, x1, y1 = poly.buffer(1.5).bounds
    h = max(8, int(round((y1 - y0) / READ_GSD)))
    w = max(8, int(round((x1 - x0) / READ_GSD)))
    img = src.read(indexes=[1, 2, 3], window=from_bounds(x0, y0, x1, y1, src.transform),
                   out_shape=(3, h, w), resampling=rasterio.enums.Resampling.average,
                   boundless=True, fill_value=0).astype(np.float32)
    g = ndimage.gaussian_filter(img.mean(0), 1.0)
    gx = ndimage.sobel(g, axis=1)
    gy = -ndimage.sobel(g, axis=0)
    mag = np.hypot(gx, gy)
    tf = rasterio.transform.from_bounds(x0, y0, x1, y1, w, h)
    m = rasterize([(poly.boundary.buffer(1.2), 1)], out_shape=(h, w), transform=tf).astype(bool)
    if m.sum() < 30:
        return None, 0.0
    th = np.arctan2(gy, gx)[m] + math.pi / 2
    wgt = mag[m] ** 2
    c, s = (wgt * np.cos(4 * th)).sum(), (wgt * np.sin(4 * th)).sum()
    return (math.atan2(s, c) / 4) % (math.pi / 2), math.hypot(c, s) / max(wgt.sum(), 1e-9)


def _frame_box(geom, theta):
    """The rectangle enclosing geom, with sides along theta (radians, mod 90)."""
    from shapely import affinity
    from shapely.geometry import box
    c = geom.centroid
    r = affinity.rotate(geom, -theta, origin=c, use_radians=True)
    return affinity.rotate(box(*r.bounds), theta, origin=c, use_radians=True)


def _fill(geom, theta):
    b = _frame_box(geom, theta)
    return geom.area / b.area if b.area else 1.0


def _best_rect(geom, theta, others=(), steps=(0.0, 0.05, 0.1, 0.15, 0.2, 0.3)):
    """The tightest rectangle with sides along theta that still keeps COVER of the
    outline the model drew - so it sits on the building rather than sliding off
    part of it - no larger than MAX_GROW times it, and taking no more than a 3%
    sliver of a neighbouring building. Found by pulling each side of the
    enclosing rectangle inwards. None when no rectangle qualifies."""
    from shapely import affinity
    from shapely.geometry import box
    c = geom.centroid
    r = affinity.rotate(geom, -theta, origin=c, use_radians=True)
    x0, y0, x1, y1 = r.bounds
    w, h = x1 - x0, y1 - y0
    env = box(x0, y0, x1, y1)
    near = [affinity.rotate(o, -theta, origin=c, use_radians=True) for o in others]
    near = [o for o in near if o.intersects(env)]
    had = [r.intersection(o).area for o in near]
    best = None
    for a in steps:
        for b in steps:
            for cc in steps:
                for d in steps:
                    q = box(x0 + a * w, y0 + cc * h, x1 - b * w, y1 - d * h)
                    if q.area <= 0 or q.area > MAX_GROW * r.area:
                        continue
                    if best is not None and q.area >= best.area:
                        continue
                    if q.intersection(r).area < COVER * r.area:
                        continue
                    if near and sum(q.intersection(o).area - h0 for o, h0 in zip(near, had)) > 0.03 * q.area:
                        continue
                    best = q
    if best is None:
        return None
    return affinity.rotate(best, theta, origin=c, use_radians=True)


def _no_new_overlap(cand, src_geom, others):
    """cand, trimmed of a sliver it would newly share with a neighbour (at most 3%
    of it), or None when it would push further into one. The run's outlines share
    no ground - its overlap repair - and that must still hold."""
    import shapely
    near = [q for q in others if q.intersects(cand)]
    new_ov = sum(cand.intersection(q).area for q in near) - sum(
        src_geom.intersection(q).area for q in near if q.intersects(src_geom))
    if new_ov > 0.03 * cand.area:
        return None
    if near and new_ov > 0.01:
        cut = cand.difference(shapely.union_all(near))
        if cut.geom_type == "MultiPolygon":
            cut = max(cut.geoms, key=lambda q: q.area)
        if cut.is_empty or cut.geom_type != "Polygon" or cut.area < 0.9 * cand.area:
            return None
        return cut
    return cand


def _off_axis(geom, theta):
    """Share of the outline's perimeter running more than OFF_AXIS_DEG off the
    axis theta and its right angle. 0 for a rectangle and for any L / T / U
    building with square corners; high for a triangle, a skewed four-sided
    outline or a ragged edge."""
    ring = np.asarray(geom.simplify(0.3).exterior.coords)
    d = np.diff(ring, axis=0)
    ln = np.hypot(d[:, 0], d[:, 1])
    if not ln.sum():
        return 0.0
    th = np.arctan2(d[:, 1], d[:, 0])
    off = np.abs(((th - theta + math.pi / 4) % (math.pi / 2)) - math.pi / 4)
    return float(ln[off > math.radians(OFF_AXIS_DEG)].sum() / ln.sum())


def _jagged(geom):
    """Stair-stepped: two or more sides shorter than JOG_M once pixel noise is
    simplified away. A real L / T / U building has 6-8 corners with long sides;
    a staircase of short jogs is the mask's edge, not the building's."""
    ring = np.asarray(geom.simplify(0.3).exterior.coords)
    d = np.diff(ring, axis=0)
    return int((np.hypot(d[:, 0], d[:, 1]) < JOG_M).sum()) >= 2


def _rectilinear_on(geom, theta, min_edge=1.0):
    """geom rebuilt with every edge on theta or its right angle (keeps an L, T or U
    shape), or None when that no longer matches it (IoU < RECTILINEAR_IOU)."""
    from shapely import affinity
    from shapely.geometry import Polygon
    from regularize import _rectilinear
    base = geom.buffer(0).simplify(0.4, preserve_topology=True)
    if base.geom_type != "Polygon" or base.is_empty:
        return None
    c = base.centroid
    ring = _rectilinear(affinity.rotate(base, -theta, origin=c, use_radians=True).exterior.coords, min_edge)
    if not ring:
        return None
    cand = Polygon(ring)
    if not cand.is_valid:
        cand = cand.buffer(0)
    if cand.geom_type == "MultiPolygon":
        cand = max(cand.geoms, key=lambda q: q.area)
    if cand.is_empty or cand.geom_type != "Polygon":
        return None
    cand = affinity.rotate(cand, theta, origin=c, use_radians=True)
    inter = cand.intersection(geom).area
    iou = inter / (cand.area + geom.area - inter)
    if (iou < RECTILINEAR_IOU or _off_axis(cand, theta) > 0.02 or _jagged(cand)
            or inter < COVER * geom.area or cand.area > MAX_GROW * geom.area):
        return None
    return cand


def _regular_on(geom, theta, others):
    """geom made regular on the axis theta: its square-cornered rebuild if that
    still matches it, else its best-matching rectangle; either one only if it does
    not push into a neighbour. (shape, how) or (None, why)."""
    import shapely
    full = _best_rect(geom, theta)                  # ignoring the neighbours
    for cand, how in ((_rectilinear_on(geom, theta, min_edge=JOG_M + 0.5), "square-cornered"),
                      (_best_rect(geom, theta, others), "rectangle"),
                      (full, "rectangle, trimmed to its neighbours")):
        if cand is None:
            continue
        ok = _no_new_overlap(cand, geom, others)
        if ok is not None:
            return ok, how
        # Packed in by neighbours that are themselves regular: cut away what it
        # would share with them, and keep the cut only if it is still
        # square-cornered and still matches the outline as drawn.
        near = [q for q in others if q.intersects(cand)]
        if near:
            cut = cand.difference(shapely.union_all(near))
            if cut.geom_type == "MultiPolygon":
                cut = max(cut.geoms, key=lambda q: q.area)
            if (not cut.is_empty and cut.geom_type == "Polygon"
                    and _off_axis(cut, theta) <= IRREGULAR_SHARE
                    and cut.intersection(geom).area >= COVER * geom.area):
                return cut, how + ("" if "trimmed" in how else ", trimmed to its neighbours")
    return None, "no regular shape fits without overlapping a neighbour"


def resolve_overlaps(geoms):
    """No two outlines share ground: where two overlap, the smaller gives up the
    shared strip - the rule the run's own overlap repair uses. Returns the new
    list and how many outlines were trimmed."""
    import shapely
    out = list(geoms)
    tree = shapely.STRtree(out)
    trimmed = 0
    for i in sorted(range(len(out)), key=lambda k: out[k].area):     # smallest first
        g = out[i]
        if g is None or g.is_empty:
            continue
        hits = [j for j in tree.query(g, predicate="intersects") if j != i and out[j] is not None]
        bigger = [out[j] for j in hits if out[j].area >= g.area and g.intersection(out[j]).area > 0.01]
        if not bigger:
            continue
        cut = g.difference(shapely.union_all(bigger))
        if cut.geom_type == "MultiPolygon":
            cut = max(cut.geoms, key=lambda q: q.area)
        if not cut.is_empty and cut.geom_type == "Polygon":
            out[i] = cut
            trimmed += 1
    return out, trimmed


def align(gdf, ortho, log=print):
    """gdf in a metric CRS. Returns (geometries, fix_deg, notes, summary)."""
    import rasterio
    import shapely
    from shapely import affinity
    from regularize import dominant_angle
    geoms = [_main_poly(g) for g in gdf.geometry]
    ang = np.array([dominant_angle(g.simplify(0.3)) for g in geoms])
    tree = shapely.STRtree(geoms)
    # Untouched outlines are passed through exactly as drawn.
    out, fix, notes = list(gdf.geometry), np.zeros(len(geoms)), [""] * len(geoms)
    n = {"looked_at": 0, "turned": 0, "regularised": 0, "irregular": 0, "image_agrees": 0,
         "would_overlap": 0, "no_edges": 0, "overlaps_trimmed": 0}
    with rasterio.open(ortho) as src:
        for i, g in enumerate(geoms):
            nb = [j for j in tree.query(g.buffer(NEIGHBOUR_M)) if j != i]
            dev = (float(np.median([_signed(ang[i], ang[j]) for j in nb])) if len(nb) >= 3 else 0.0)
            off_nb = abs(math.degrees(dev)) >= OFF_NEIGHBOURS_DEG
            irregular = SQUARE and (_off_axis(g, ang[i]) > IRREGULAR_SHARE or _jagged(g))
            if not off_nb and not irregular:
                continue                              # straight and in line: left alone
            n["looked_at"] += 1
            if irregular:
                n["irregular"] += 1
            ia, strength = image_angle(src, g)
            if ia is None:
                n["no_edges"] += 1
                notes[i] = "too few edges in the image to judge - left as drawn"
                continue
            turn = _signed(ang[i], ia)
            # The axis to straighten on: the roof edges in the image, when this
            # outline is off its neighbours and the image says it is wrong;
            # otherwise its own axis (it is in line, or really is turned).
            do_turn = off_nb and IMAGE_DISAGREES_DEG <= abs(math.degrees(turn)) <= MAX_TURN_DEG
            theta = ia if do_turn else ang[i]
            cand = affinity.rotate(g, math.degrees(turn), origin=g.centroid) if do_turn else g
            others = [out[j] for j in nb]
            how = ""
            def _irr(x, axis):
                if _jagged(x):
                    return 1.0
                return max(_off_axis(x, axis), _off_axis(x, dominant_angle(x.simplify(0.3))))
            if SQUARE and _irr(cand, theta) > IRREGULAR_SHARE:
                reg, how = _regular_on(g, theta, others)
                if reg is not None:
                    cand = reg
                else:
                    how = ""
                    if not do_turn:
                        n["would_overlap"] += 1
                        notes[i] = "irregular, but no regular shape fits without overlapping a neighbour - left as drawn"
                        continue
            if do_turn and not how:
                turned_ok = _no_new_overlap(cand, g, others)
                if turned_ok is None:
                    # The turn does not fit; an irregular outline is still made
                    # regular on its own axis where that fits.
                    reg, how2 = (_regular_on(g, ang[i], others) if SQUARE and irregular else (None, ""))
                    if reg is None:
                        n["would_overlap"] += 1
                        notes[i] = "off its neighbours; turning it would overlap the next building - left as drawn"
                        continue
                    cand, how, do_turn = reg, how2, False
                else:
                    cand = turned_ok
            if not do_turn and not how:
                n["image_agrees"] += 1
                notes[i] = "off its neighbours, but the image shows it really is at this angle - left as drawn"
                continue
            out[i] = cand
            if do_turn:
                fix[i] = round(math.degrees(turn), 2)
                n["turned"] += 1
            if how:
                n["regularised"] += 1
            notes[i] = "; ".join(x for x in (
                ("turned %.1f deg to the roof-edge direction in the drone image" % math.degrees(turn)) if do_turn else "",
                ("irregular outline made %s" % how) if how else "") if x)
            if n["looked_at"] % 1000 == 0:
                log("  ... %d looked at, %d turned, %d regularised" % (n["looked_at"], n["turned"], n["regularised"]))
    # Last, and for every outline: no two share ground.
    fixed, n["overlaps_trimmed"] = resolve_overlaps(out)
    for i, (a_, b_) in enumerate(zip(out, fixed)):
        if a_ is not b_:
            notes[i] = (notes[i] + "; " if notes[i] else "") + "overlap with a larger neighbour trimmed"
    return fixed, fix, notes, n


def apply(df, ortho, log=print):
    """The whole correction on a buildings GeoDataFrame in any CRS. Returns a new
    GeoDataFrame in the same CRS: untouched outlines exactly as they came (never
    reprojected), corrected ones valid, two fields added. And the summary."""
    import geopandas as gpd
    from shapely import make_valid
    m = df.to_crs(df.estimate_utm_crs())
    geoms, fix, notes, n = align(m, ortho, log=log)
    changed = np.array([bool(t) and "left as drawn" not in t for t in notes])
    new = gpd.GeoSeries(geoms, crs=m.crs).to_crs(df.crs)
    final = []
    for k, (orig, g) in enumerate(zip(df.geometry, new)):
        if not changed[k]:
            final.append(orig)
            continue
        if not g.is_valid:
            g = _main_poly(make_valid(g))
        final.append(g)
    out = df.copy()
    out = out.set_geometry(gpd.GeoSeries(final, crs=df.crs, index=df.index))
    out["angle_fix_deg"] = fix
    out["angle_note"] = notes
    n["changed"] = int(changed.sum())
    return out, n


def main():
    import geopandas as gpd
    import pyogrio
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpkg", required=True)
    ap.add_argument("--layer", default="buildings")
    ap.add_argument("--ortho", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-square", action="store_true", help="only turn outlines; leave irregular ones irregular")
    a = ap.parse_args()
    global SQUARE
    SQUARE = not a.no_square
    df = pyogrio.read_dataframe(a.gpkg, layer=a.layer)
    out, n = apply(df, a.ortho)
    pyogrio.write_dataframe(out, a.out, layer=a.layer, driver="GPKG")
    print("buildings %d | looked at %d (irregular %d) | turned %d | regularised %d | really angled, regular (left) %d | "
          "no fit without overlap (left) %d | no edges (left) %d | overlaps trimmed %d"
          % (len(df), n["looked_at"], n["irregular"], n["turned"], n["regularised"], n["image_agrees"],
             n["would_overlap"], n["no_edges"], n["overlaps_trimmed"]))
    print("->", a.out)


if __name__ == "__main__":
    main()
