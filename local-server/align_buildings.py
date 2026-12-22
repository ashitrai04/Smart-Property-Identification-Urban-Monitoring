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

Nothing else changes: the outline is rotated about its own centre, so its
shape, area and position are kept, and every attribute is copied. (Re-squaring
the corners on the image's angle was tried as well and measured worse: 39% of
turned outlines still more than 6 degrees off, against 11% for rotation.) Outlines
still share no ground afterwards: a turned outline gives up a sliver it would
share with a neighbour (at most 3% of its area), and a turn that would push
further into a neighbouring building is not made. Two fields
record what was done: angle_fix_deg (0 where untouched) and angle_note.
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
SQUARE = False              # rotate only; squaring on the image angle measured worse (39% vs 11% still >6deg off)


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


def align(gdf, ortho, log=print):
    """gdf in a metric CRS. Returns (geometries, fix_deg, notes, summary)."""
    import rasterio
    import shapely
    from shapely import affinity
    from regularize import dominant_angle, regularize
    geoms = [_main_poly(g) for g in gdf.geometry]
    ang = np.array([dominant_angle(g.simplify(0.3)) for g in geoms])
    tree = shapely.STRtree(geoms)
    out, fix, notes = list(gdf.geometry), np.zeros(len(geoms)), [""] * len(geoms)
    n = {"looked_at": 0, "turned": 0, "image_agrees": 0, "would_overlap": 0, "no_edges": 0}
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
            if abs(math.degrees(turn)) < IMAGE_DISAGREES_DEG or abs(math.degrees(turn)) > MAX_TURN_DEG:
                n["image_agrees"] += 1
                notes[i] = "off its neighbours, but the image shows it really is at this angle - left as drawn"
                continue
            src_geom = out[i]
            # Squared up again on the image's angle - the server's own
            # regularize(), handed the angle the roof edges show instead of the
            # one it guessed from the mask. That straightens a skewed
            # four-sided outline, which a rotation alone leaves skewed. Where
            # it cannot keep the shape (its own IoU >= 0.72 test), the outline
            # is only rotated.
            rot, how = (None, "")
            if SQUARE:
                sq, how = regularize(src_geom, angle=ia)
                if how in ("rectilinear", "rectangle") and sq is not None and sq.geom_type == "Polygon":
                    rot = sq
            if rot is None:
                rot, how = affinity.rotate(src_geom, math.degrees(turn), origin=g.centroid), "rotated"
            # Not into a neighbour. The run's outlines share no ground (its
            # overlap repair: areas can be added up), and that must still hold.
            # A sliver of new overlap - up to 3% of the outline - is given up by
            # the turned outline, the run's own rule; anything more and the turn
            # is not made.
            near = [out[j] for j in nb if out[j].intersects(rot)]
            new_ov = sum(rot.intersection(q).area for q in near) - sum(
                src_geom.intersection(q).area for q in near if q.intersects(src_geom))
            if new_ov > 0.03 * src_geom.area:
                n["would_overlap"] += 1
                notes[i] = "off its neighbours; turning it would overlap the next building - left as drawn"
                continue
            if near and new_ov > 0.01:
                cut = rot.difference(shapely.union_all(near))
                if cut.geom_type == "MultiPolygon":
                    cut = max(cut.geoms, key=lambda q: q.area)
                if cut.is_empty or cut.geom_type != "Polygon" or cut.area < 0.9 * src_geom.area:
                    n["would_overlap"] += 1
                    notes[i] = "off its neighbours; turning it would overlap the next building - left as drawn"
                    continue
                rot = cut
            out[i], fix[i] = rot, round(math.degrees(turn), 2)
            notes[i] = ("turned %.1f deg to the roof-edge direction in the drone image%s"
                        % (math.degrees(turn), "" if how == "rotated" else ", corners squared"))
            n["turned"] += 1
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
    ap.add_argument("--square", action="store_true", help="also square corners on the image angle (measured worse)")
    a = ap.parse_args()
    global SQUARE
    SQUARE = a.square
    df = pyogrio.read_dataframe(a.gpkg, layer=a.layer)
    crs = df.crs
    m = df.to_crs(df.estimate_utm_crs())
    geoms, fix, notes, n = align(m, a.ortho)
    m = m.set_geometry(gpd.GeoSeries(geoms, crs=m.crs))
    m["angle_fix_deg"] = fix
    m["angle_note"] = notes
    out = m.to_crs(crs)
    pyogrio.write_dataframe(out, a.out, layer=a.layer, driver="GPKG")
    print("buildings %d | off their neighbours %d | turned %d | really angled (left) %d | "
          "would overlap (left) %d | no edges (left) %d"
          % (len(df), n["looked_at"], n["turned"], n["image_agrees"], n["would_overlap"], n["no_edges"]))
    print("->", a.out)


if __name__ == "__main__":
    main()
