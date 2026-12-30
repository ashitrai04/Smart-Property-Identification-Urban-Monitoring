"""Check a finished building result, and repair it if asked.

    python audit_footprints.py --gpkg results.gpkg
    python audit_footprints.py --gpkg results.gpkg --fix --out results.clean.gpkg

Why this exists when three things already remove overlaps
---------------------------------------------------------
A drone run is already cleaned three times over: the detector's own
zero-overlap resolution, the per-window core rule (a footprint belongs to the
window holding its centre), and align_buildings.py, whose last pass
guarantees no two outlines share ground. On the 5 km run that produced
0 overlapping pairs.

But jobs.py calls align inside a try/except that records {"error": ...} in
the run's stats and carries on. A run whose align step failed therefore looks
finished and is not cleaned. This tool is how you find that out, instead of
discovering it in QGIS. It reads the file and reports; it changes nothing
unless --fix is given, and even then it writes a NEW file.

What it does NOT claim to fix
-----------------------------
Merged blocks, missed buildings and incomplete outlines. Those are detection
faults, not geometry faults - no post-process can invent a building the model
did not draw, and splitting a merged block on a mask dip was tried on this
project and lost, because the dips are not on party walls. Version 4 is the
training answer to that gap. This tool is honest about the difference: it
counts suspected merges so you can see them, and refuses to guess at them.
"""
import argparse
import sys


def _load():
    try:
        import geopandas as gpd
        from shapely.geometry import MultiPolygon, Polygon
        from shapely.strtree import STRtree
        return gpd, Polygon, MultiPolygon, STRtree
    except ImportError as e:
        sys.exit("needs geopandas and shapely: %s" % e)


def audit(gdf, Polygon, MultiPolygon, STRtree, min_area, over_lo, over_hi, dup_iou):
    geoms = list(gdf.geometry)
    n = len(geoms)
    bad_type = [i for i, g in enumerate(geoms)
                if g is None or g.is_empty or g.geom_type not in ("Polygon", "MultiPolygon")]
    invalid = [i for i, g in enumerate(geoms)
               if g is not None and not g.is_empty and not g.is_valid]
    small = [i for i, g in enumerate(geoms)
             if g is not None and not g.is_empty and g.area < min_area]

    ok = [i for i in range(n) if i not in set(bad_type)]
    live = [geoms[i] for i in ok]
    tree = STRtree(live) if live else None
    ov_lo = ov_hi = contained = dups = 0
    pairs_lo = []
    if tree is not None:
        for a in range(len(live)):
            ga = live[a]
            for b in tree.query(ga):
                b = int(b)
                if b <= a:
                    continue
                gb = live[b]
                if not ga.intersects(gb):
                    continue
                try:
                    inter = ga.intersection(gb).area
                except Exception:
                    continue
                if inter <= 0:
                    continue
                frac = inter / (min(ga.area, gb.area) + 1e-9)
                if frac > over_lo:
                    ov_lo += 1
                    if len(pairs_lo) < 12:
                        pairs_lo.append((ok[a], ok[b], round(frac, 3)))
                if frac > over_hi:
                    ov_hi += 1
                if ga.contains(gb.centroid) or gb.contains(ga.centroid):
                    contained += 1
                union = ga.area + gb.area - inter
                if union > 0 and inter / union > dup_iou:
                    dups += 1
    return {
        "features": n,
        "total_area_m2": round(sum(g.area for g in live), 1),
        "empty_or_wrong_type": len(bad_type),
        "invalid_geometry": len(invalid),
        f"slivers_under_{min_area}_m2": len(small),
        f"overlapping_pairs_over_{int(over_lo*100)}pct": ov_lo,
        f"overlapping_pairs_over_{int(over_hi*100)}pct": ov_hi,
        "centroid_inside_another": contained,
        f"near_duplicates_iou_over_{dup_iou}": dups,
        "worst_overlaps": pairs_lo,
    }


def repair(gdf, Polygon, MultiPolygon, STRtree, min_area, over_lo):
    """Make valid, drop rubbish, then give the shared strip to the larger.

    The same rule align_buildings.py uses, restated here so a run whose align
    step errored can be brought to the same state without re-running the model.
    """
    from shapely.validation import make_valid
    rows = []
    for idx, row in gdf.iterrows():
        g = row.geometry
        if g is None or g.is_empty:
            continue
        if not g.is_valid:
            g = make_valid(g)
        if g.geom_type == "MultiPolygon":
            g = max(g.geoms, key=lambda q: q.area)
        if g.geom_type != "Polygon" or g.is_empty or g.area < min_area:
            continue
        rows.append((g.area, g, row))
    # Largest first: a big building keeps its shape, the small neighbour
    # gives up the strip. Same direction as the run's own rule.
    rows.sort(key=lambda t: -t[0])
    kept, kept_rows = [], []
    for _, g, row in rows:
        cur = g
        for other in kept:
            if not cur.intersects(other):
                continue
            try:
                inter = cur.intersection(other).area
            except Exception:
                continue
            if inter <= 0:
                continue
            if inter / (min(cur.area, other.area) + 1e-9) > over_lo:
                cur = cur.difference(other)
                if cur.is_empty:
                    break
                if cur.geom_type == "MultiPolygon":
                    cur = max(cur.geoms, key=lambda q: q.area)
                if cur.geom_type != "Polygon":
                    cur = None
                    break
        if cur is None or cur.is_empty or cur.area < min_area:
            continue
        kept.append(cur)
        r = row.copy()
        r.geometry = cur
        kept_rows.append(r)
    import geopandas as gpd
    return gpd.GeoDataFrame(kept_rows, crs=gdf.crs).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpkg", required=True)
    ap.add_argument("--layer", default=None, help="default: the first layer")
    ap.add_argument("--fix", action="store_true")
    ap.add_argument("--out", default=None, help="required with --fix; never overwrites --gpkg")
    ap.add_argument("--min-area", type=float, default=4.0, help="m2 (projected CRS)")
    ap.add_argument("--overlap", type=float, default=0.01, help="share of the smaller area")
    ap.add_argument("--overlap-bad", type=float, default=0.05)
    ap.add_argument("--dup-iou", type=float, default=0.90)
    a = ap.parse_args()

    gpd, Polygon, MultiPolygon, STRtree = _load()
    gdf = gpd.read_file(a.gpkg, layer=a.layer) if a.layer else gpd.read_file(a.gpkg)
    print("file  :", a.gpkg)
    print("layer :", a.layer or "(first)")
    print("crs   :", gdf.crs)
    # A finished run is written in EPSG:4326, where .area is square degrees -
    # so every threshold here (min-area, slivers, the overlap share) would be
    # measured in the wrong unit, and a sliver check in square degrees passes
    # everything. Measure in metres instead, and say so.
    native = gdf.crs
    if native is not None and native.is_geographic:
        metric = gdf.estimate_utm_crs()
        gdf = gdf.to_crs(metric)
        print("      geographic, so measured in", metric.to_string(),
              "- areas below are square metres")
        if a.fix:
            print("      --fix output will be written in that CRS, not",
                  native.to_string(), "(repairing in degrees would move "
                  "corners by metres)")

    before = audit(gdf, Polygon, MultiPolygon, STRtree, a.min_area, a.overlap,
                   a.overlap_bad, a.dup_iou)
    print("\n--- before ---")
    for k, v in before.items():
        print(f"  {k}: {v}")

    if not a.fix:
        clean = (before["invalid_geometry"] == 0
                 and before[f"overlapping_pairs_over_{int(a.overlap*100)}pct"] == 0
                 and before["empty_or_wrong_type"] == 0)
        print("\nCLEAN - nothing to do." if clean
              else "\nIssues found. Re-run with --fix --out <newfile> to repair.")
        return

    if not a.out:
        sys.exit("--fix needs --out; this tool never overwrites its input")
    fixed = repair(gdf, Polygon, MultiPolygon, STRtree, a.min_area, a.overlap)
    after = audit(fixed, Polygon, MultiPolygon, STRtree, a.min_area, a.overlap,
                  a.overlap_bad, a.dup_iou)
    print("\n--- after ---")
    for k, v in after.items():
        print(f"  {k}: {v}")
    print(f"\n  features {before['features']} -> {after['features']}")
    print(f"  area m2  {before['total_area_m2']} -> {after['total_area_m2']}")
    fixed.to_file(a.out, driver="GPKG")
    print("written:", a.out)


if __name__ == "__main__":
    main()
