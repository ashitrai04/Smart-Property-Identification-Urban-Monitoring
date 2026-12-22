"""Straighten building outlines that came out turned, using the drone image itself.

    python align_buildings.py --gpkg results.gpkg --ortho Ongole_ORI_V3.tif --out aligned.gpkg

Some footprints come out a few to tens of degrees off the building's real
axis - a roof seen at an angle, a blurred eave, a shadow pulling the mask.
Measured on the 5 km drone run against the 2017 survey's own outlines: 87%
of buildings sit within 3 degrees of their neighbours and are right; of the
8.8% turned 6 degrees or more from their neighbours, 62% are wrong by more
than 6 degrees.

The neighbours alone cannot fix them, because some buildings really are
turned (a corner plot, a curved road). The image can: the direction of the
roof edges and walls along each outline is read from the 3 cm ortho, and on
900 such buildings it agreed with the survey to 1.8 degrees (median), against
9.6 for the outline as drawn. So a building is turned to the image's angle
when it is off its neighbours AND the image disagrees with it; where the image
agrees with the outline it is left alone - that one really is turned.

A rotation alone leaves a triangle a triangle, so an outline that is still
irregular on that axis (under 92% of its enclosing rectangle) is replaced by the
rectangle on the image's axis that best matches what the model drew - its
highest-IoU rectangle among those that do not push into a neighbour - so a
triangle becomes the rectangle over its solid part, not one twice its size.
(The server's own regularize() handed the image angle was tried first and
measured worse: it falls back to the shape's own rectangle on irregular input.)

Measured on the 5 km drone run: 3,043 outlines changed (1,659 squared);
against the survey, wrong by more than 6 degrees 80% -> 10%; outlines under
0.85 rectangularity 955 -> 18; total built area 4.40 km2 before and after.

Every attribute is copied. Outlines still share no ground afterwards (the
run's overlap repair): a corrected outline gives up a sliver it would share
with a neighbour (at most 3% of its area), and a correction that would push
further into a neighbouring building is not made. Two fields record what was
done: angle_fix_deg (0 where not turned) and angle_note.
No model runs here.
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
SQUARE = True               # irregular outlines become a rectangle on the image's axis
IRREGULAR_FILL = 0.92       # outline area / its enclosing rectangle on that axis, below which it is irregular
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


def _best_rect(geom, theta, others=(), steps=(0.0, 0.1, 0.2, 0.3, 0.4)):
    """The rectangle with sides along theta that best matches geom (IoU), found by
    pulling each side of the enclosing rectangle inwards, among those that take no
    more than a 3% sliver of a neighbouring building; None if even the best
    shares less than MIN_RECT_IOU with it."""
    from shapely import affinity
    from shapely.geometry import box
    c = geom.centroid
    r = affinity.rotate(geom, -theta, origin=c, use_radians=True)
    env = box(*r.bounds)
    near = [affinity.rotate(o, -theta, origin=c, use_radians=True) for o in others]
    near = [o for o in near if o.intersects(env)]
    had = [r.intersection(o).area for o in near]
    x0, y0, x1, y1 = r.bounds
    w, h = x1 - x0, y1 - y0
    best, best_iou = None, 0.0
    for a in steps:
        for b in steps:
            if a + b > 0.6:
                continue
            for cc in steps:
                for d in steps:
                    if cc + d > 0.6:
                        continue
                    q = box(x0 + a * w, y0 + cc * h, x1 - b * w, y1 - d * h)
                    if near and sum(q.intersection(o).area - h0 for o, h0 in zip(near, had)) > 0.03 * q.area:
                        continue
                    inter = q.intersection(r).area
                    iou = inter / (q.area + r.area - inter) if q.area else 0.0
                    if iou > best_iou:
                        best, best_iou = q, iou
    if best is None or best_iou < MIN_RECT_IOU:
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


def align(gdf, ortho, log=print):
    """gdf in a metric CRS. Returns (geometries, fix_deg, notes, summary)."""
    import rasterio
    import shapely
    from shapely import affinity
    from regularize import dominant_angle
    geoms = [_main_poly(g) for g in gdf.geometry]
    ang = np.array([dominant_angle(g.simplify(0.3)) for g in geoms])
    tree = shapely.STRtree(geoms)
    out, fix, notes = list(gdf.geometry), np.zeros(len(geoms)), [""] * len(geoms)
    n = {"looked_at": 0, "turned": 0, "squared": 0, "image_agrees": 0, "would_overlap": 0, "no_edges": 0}
    with rasterio.open(ortho) as src:
        for i, g in enumerate(geoms):
            nb = [j for j in tree.query(g.buffer(NEIGHBOUR_M)) if j != i]
            if len(nb) < 3:
                continue
            dev = float(np.median([_signed(ang[i], ang[j]) for j in nb]))
            if abs(math.degrees(dev)) < OFF_NEIGHBOURS_DEG:
                continue
            n["looked_at"] += 1
            ia, _ = image_angle(src, g)
            if ia is None:
                n["no_edges"] += 1
                notes[i] = "off its neighbours; too few edges in the image to judge - left as drawn"
                continue
            turn = _signed(ang[i], ia)
            src_geom = out[i]
            really_angled = (abs(math.degrees(turn)) < IMAGE_DISAGREES_DEG
                             or abs(math.degrees(turn)) > MAX_TURN_DEG)
            theta = ang[i] if really_angled else ia          # the axis to square on
            rot = src_geom if really_angled else affinity.rotate(
                src_geom, math.degrees(turn), origin=g.centroid)
            cands = []
            # Irregular - a triangle or a skewed four-sided outline, which a
            # rotation leaves irregular: replaced by the rectangle on the image's
            # axis that best matches what the model drew (highest IoU with it),
            # so a triangle becomes the rectangle over its solid part rather
            # than one twice its size.
            if SQUARE and _fill(rot, theta) < IRREGULAR_FILL:
                best = _best_rect(src_geom, theta, [out[j] for j in nb])
                if best is not None:
                    cands.append((best, "squared"))
            if not really_angled:
                cands.append((rot, "rotated"))
            if not cands:
                n["image_agrees"] += 1
                notes[i] = "off its neighbours, but the image shows it really is at this angle - left as drawn"
                continue
            done = None
            for cand, how in cands:
                ok = _no_new_overlap(cand, src_geom, [out[j] for j in nb])
                if ok is not None:
                    done = (ok, how)
                    break
            if done is None:
                n["would_overlap"] += 1
                notes[i] = "off its neighbours; correcting it would overlap the next building - left as drawn"
                continue
            out[i], how = done
            fix[i] = 0.0 if really_angled else round(math.degrees(turn), 2)
            if how == "squared":
                n["squared"] += 1
            if not really_angled:
                n["turned"] += 1
            notes[i] = ("%s%s" % ("" if really_angled else
                                   "turned %.1f deg to the roof-edge direction in the drone image" % math.degrees(turn),
                                   ("" if how != "squared" else
                                    ("; " if not really_angled else "") + "irregular outline squared to a rectangle on that axis")))
            if n["looked_at"] % 500 == 0:
                log("  ... %d looked at, %d turned" % (n["looked_at"], n["turned"]))
    return out, fix, notes, n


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
    crs = df.crs
    m = df.to_crs(df.estimate_utm_crs())
    geoms, fix, notes, n = align(m, a.ortho)
    m = m.set_geometry(gpd.GeoSeries(geoms, crs=m.crs))
    m["angle_fix_deg"] = fix
    m["angle_note"] = notes
    out = m.to_crs(crs)
    pyogrio.write_dataframe(out, a.out, layer=a.layer, driver="GPKG")
    print("buildings %d | off their neighbours %d | turned %d | squared %d | really angled, regular (left) %d | "
          "would overlap (left) %d | no edges (left) %d"
          % (len(df), n["looked_at"], n["turned"], n["squared"], n["image_agrees"], n["would_overlap"], n["no_edges"]))
    print("->", a.out)


if __name__ == "__main__":
    main()
