"""Floor change between the 2017 municipal survey and the 2022 DSM.

Two epochs, measured two completely different ways:

  2017  `floors_2017` from the ULB survey - a number somebody wrote down after
        standing in front of the building. Authoritative.
  2022  height from the drone DSM minus the DTM, turned into a floor count.
        A measurement, with a measurement's error.

That asymmetry is the whole difficulty, and pretending it away is the one thing
this module must not do.

WHAT THE NUMBERS ACTUALLY SUPPORT
---------------------------------
Measured on 2,255 surveyed buildings, stratified by recorded floor count, with
their 2022 heights from the height server:

    recorded 2017   n     p25    p50    p75    p85    p90      (height, m)
        1 floor    348   3.91   4.70   6.77   8.17   8.63
        2 floors   300   6.69   8.21  10.20  11.09  12.04
        3 floors   240   7.78  10.58  12.87  13.54  14.43
        4 floors   194   6.88   9.64  14.46  16.08  16.83

Three things follow, and each one shaped the code below.

1. The height server's own floor rule (`floors = n where h < n*3.0 + 1.2`)
   reproduces the surveyed count for only 22.3% of buildings, and its errors
   are not symmetric: +1 floor for 34.8% of them. A single-storey house with a
   parapet and a water tank measures 4.3-5.5 m, and 4.2 m is where that rule
   starts calling it two storeys. Run naively over a neighbourhood it reports
   that half the houses gained a floor. They did not. CUTS below is fitted to
   this survey instead, which lifts exact agreement to ~54%.

2. ~54% is the ceiling, not a shortfall in the fitting. Searching all monotone
   cut points tops out there, because the classes genuinely overlap: recorded
   1-floor buildings run 3.9-6.8 m interquartile, recorded 2-floor ones
   6.7-10.2 m. Above 3 floors it stops being monotone at all - recorded 4-floor
   buildings have a LOWER median height than recorded 3-floor ones, which is
   why MAX_RELIABLE_FLOORS exists.

3. Most of all: there is no 2017 DSM. So a disagreement between the survey and
   the 2022 height is either real growth or measurement error, and nothing in
   the data separates them for an individual building. A bare per-building
   delta would be false precision.

WHAT THIS MODULE REPORTS INSTEAD
--------------------------------
A building is only called grown when its 2022 height is an outlier *for its own
recorded class* - above BAND[floors_2017]["p85"] - and then graded by how far
past it goes. Everything else is "consistent": no evidence of change, which is
not the same claim as "no change".

Read the per-building verdict as a flag for someone to check, not a finding.
Read the ward-level roll-up as the finding: the bar is calibrated so ~15% of
*any* class clears it, so a ward at 15% is unremarkable and a ward at 40% is
worth a visit. That comparison is sound even where the individual calls are not.
"""
import os

import datamodel as _DM

# Floor cut points, metres of measured height. Fitted to the 2017 survey by
# exhaustive search over monotone cuts; see the table above. The generic
# 3.0 m/floor + 1.2 m rule the height server uses for its own display is left
# alone - it is not wrong for a quick look, it is just not calibrated to Ongole.
CUTS = [float(x) for x in os.environ.get("FC_CUTS", "6.5,11.0,15.0").split(",")]

# Above this the height->floors relation stops being monotone in the survey
# (4-floor median sits below 3-floor median), so a count is not claimed.
MAX_RELIABLE_FLOORS = int(os.environ.get("FC_MAX_FLOORS", "4"))

# Per recorded-class height distribution, from the same 2,255-building sample,
# good-quality measurements only. p85 is the "this is an outlier for its class"
# bar; p25 is the matching bar underneath, for buildings that now measure far
# shorter than their class (collapse, demolition and rebuild, or a bad match).
BAND = {
    1: {"p25": 3.91, "p50": 4.70, "p75": 6.77, "p85": 8.17},
    2: {"p25": 6.69, "p50": 8.21, "p75": 10.20, "p85": 11.09},
    3: {"p25": 7.78, "p50": 10.58, "p75": 12.87, "p85": 13.54},
    4: {"p25": 6.88, "p50": 9.64, "p75": 14.46, "p85": 16.08},
}

# The same p85 bar on MEAN height over the footprint, from the same sample.
# This is what separates a building that grew from a tree hanging over one that
# did not. `height_m` is the maximum nDSM value inside the footprint, so one
# branch clears any bar; the mean cannot be moved that way.
#
# Measured, among footprints already over their class's MAX bar:
#     clean roof  78% are also over the MEAN bar  (the whole roof is high)
#     rough roof  44% are      - the other 56% are tall at a point only
#
# So "over on max, not on mean" is the overhang signature, and it is the
# condition that earns low confidence - not roughness by itself, which was
# knocking a 1-floor house measuring 15 m down to "low" alongside the trees.
BAND_MEAN = {
    1: {"p85": 6.18},
    2: {"p85": 8.73},
    3: {"p85": 11.41},
    4: {"p85": 13.45},
}
BAND_MEAN_SLOPE_M = 2.4
# Beyond the table, extrapolate on the fitted slope rather than refusing: the
# survey has only a handful of buildings above 4 floors, too few to band.
BAND_SLOPE_M = 2.6

# lu_code is the department's own land-use taxonomy, all 37 codes of it, and
# it now lives in one place with the rest of the issued data model. Collapsed
# to something a report can group by; the full `luse_det` string is carried
# through untouched for anyone who needs the distinction between a lodge and
# a star hotel.
#
# Re-exported under the old name because callers import FC.LU_CLASS. Two codes
# were wrong while this table was maintained by hand: 12 was labelled
# "assembly" where the issued table says Recreational, and 27 was swept into
# "other" where the issued table says Forest. Both were invisible in a report
# that only ever printed the class.
LU_CLASS = _DM.LU_CLASS
LU_NAME = _DM.LU_NAME
lu_class = _DM.lu_class


def band_for(floors_2017, table=None, slope=None):
    """The height distribution a building of this recorded class sits in."""
    table = BAND if table is None else table
    slope = BAND_SLOPE_M if slope is None else slope
    f = int(floors_2017)
    if f in table:
        return table[f]
    if f < 1:
        return None
    top = table[max(table)]
    extra = (f - max(table)) * slope
    return {k: v + extra for k, v in top.items()}


def floors_from_height(h):
    """Calibrated floor count, or None where a count is not defensible.

    Capped at MAX_RELIABLE_FLOORS. The default CUTS already stop there, but
    the cuts are overridable from the environment and the cap is the finding,
    not the cut list: above four floors the survey's own height distributions
    stop increasing with floor count, so a taller answer would be arithmetic
    rather than evidence.
    """
    if h is None:
        return None
    n = 1
    for c in CUTS:
        if h >= c:
            n += 1
    return min(n, MAX_RELIABLE_FLOORS)


def classify(floors_2017, height_m, quality, mean_height_m=None):
    """-> (verdict, confidence, note). The honest part of this module.

    Order matters: everything that cannot support a verdict is removed first,
    so the remaining labels mean what they say.
    """
    f17 = int(floors_2017 or 0)
    if f17 <= 0:
        return "unassessed", "none", "no floor count in the 2017 survey"
    # Copied first: the later surface holds the earlier survey's own storey
    # value here (the 2026 nDSM was partly filled from the 2017 layer, which
    # was drawn from these very footprints), so there is nothing to compare.
    if str(quality or "").startswith("copied_from"):
        return "unassessed", "none", (
            "the later elevation surface here is a copy of the 2017 storey "
            "layer, not a new measurement - nothing to compare against")
    # A missing height reaches here as NaN from a pandas column, not None, and
    # NaN fails every comparison below - which filed a building with no height
    # at all as "consistent". Both mean the same thing.
    if height_m is None or quality in (None, "error") or (
            isinstance(height_m, float) and height_m != height_m):
        return "unassessed", "none", "no later height could be measured here"
    if quality == "below_min_height":
        return "possible-removal", "low", (
            "nothing above ground height in 2022 where the survey recorded a "
            "building - worth checking, but low cloud of points reads the same way")
    if quality == "low_pixels":
        return "unassessed", "none", "too few DSM pixels on this footprint"

    band = band_for(f17)

    if height_m > band["p85"]:
        # An outlier for its class on the maximum. Whether the whole roof is
        # high, or only one point of it, decides how much that is worth.
        mband = band_for(f17, BAND_MEAN, BAND_MEAN_SLOPE_M)
        whole_roof = mean_height_m is not None and mean_height_m > mband["p85"]
        excess = (height_m - band["p85"]) / BAND_SLOPE_M

        if mean_height_m is not None and not whole_roof:
            return "vertical-growth", "low", (
                f"one point of this footprint reaches {height_m:.1f} m, past the "
                f"{band['p85']:.1f} m top of its recorded {f17}-floor class, but "
                f"the roof averages only {mean_height_m:.1f} m - a tree hanging "
                f"over an unchanged building reads exactly like this")
        conf = "high" if (whole_roof and excess >= 1.0) else "medium"
        return "vertical-growth", conf, (
            f"measures {height_m:.1f} m against {band['p85']:.1f} m for the top "
            f"of its recorded {f17}-floor class"
            + (f", and averages {mean_height_m:.1f} m across the roof rather "
               f"than peaking at one point" if whole_roof else ""))

    if height_m < band["p25"] and f17 >= 2:
        return "possible-removal", "low", (
            f"measures {height_m:.1f} m, below the bottom quarter of its "
            f"recorded {f17}-floor class")

    return "consistent", "n/a", (
        "2022 height sits inside the range for its recorded class - no evidence "
        "of change, which is not the same as none")


def enrich_context(gdf, industrial=None, municipal=None):
    """Attach land-use class, industrial estate and municipal-limit flags.

    Spatial joins are done on representative points, not centroids: a centroid
    of an L-shaped or crescent footprint can land outside the building, and on
    a zone edge that silently moves a building into or out of an estate.
    """
    import geopandas as gpd

    gdf = gdf.copy()
    gdf["lu_class"] = gdf.get("lu_code").map(LU_CLASS).fillna("other") \
        if "lu_code" in gdf.columns else "unknown"

    pts = gpd.GeoDataFrame(geometry=gdf.geometry.representative_point(), crs=gdf.crs)

    if industrial is not None and len(industrial):
        ind = industrial.to_crs(gdf.crs)
        name_col = "locality" if "locality" in ind.columns else ind.columns[0]
        hit = gpd.sjoin(pts, ind[[name_col, ind.geometry.name]],
                        how="left", predicate="within")
        # sjoin can return several rows for one input where zones overlap;
        # keep the first so the frame keeps its length and its index.
        hit = hit[~hit.index.duplicated(keep="first")]
        gdf["industrial_zone"] = hit[name_col].reindex(gdf.index).values
    else:
        gdf["industrial_zone"] = None

    # A building inside a notified estate is industrial in fact, whatever the
    # survey's land-use code says about the individual structure - an office
    # inside an industrial estate is still industrial land. Recorded as a
    # separate column rather than overwriting lu_class, so both are visible.
    gdf["in_industrial_zone"] = gdf["industrial_zone"].notna()

    if municipal is not None and len(municipal):
        mun = municipal.to_crs(gdf.crs)
        shape = mun.geometry.union_all() if hasattr(mun.geometry, "union_all") \
            else mun.geometry.unary_union
        gdf["inside_municipal_limit"] = pts.geometry.within(shape).values
    else:
        gdf["inside_municipal_limit"] = None

    return gdf


def infer_use_for_new(new_gdf, survey_gdf, industrial=None, radius_m=60.0):
    """Land use for a building the 2017 survey does not contain.

    A building detected in 2022 that is not in the survey has no recorded use,
    so it is inferred, and labelled as inferred. Two sources, in order of how
    much they are worth: a notified industrial estate is a statement of fact
    about the land, while the neighbours are only a reasonable guess.
    """
    from collections import Counter

    # to_crs copies even when the CRS already matches, and a copy throws away
    # the spatial index built on it. The building detector calls this once per
    # window against the same survey frame, so that copy would be rebuilt a
    # few hundred times over one AOI. Reproject only when it is really needed.
    def _same_frame(g, crs):
        return g if (g.crs is not None and crs is not None and g.crs == crs) \
            else g.to_crs(crs)

    out = new_gdf.copy()
    out["lu_class"] = "unknown"
    out["lu_source"] = "none"
    if not len(out):
        return out

    pts = out.geometry.representative_point()

    if industrial is not None and len(industrial):
        ind = _same_frame(industrial, out.crs)
        shape = ind.geometry.union_all() if hasattr(ind.geometry, "union_all") \
            else ind.geometry.unary_union
        inside = pts.within(shape).values
        out.loc[inside, "lu_class"] = "industrial"
        out.loc[inside, "lu_source"] = "inside a notified industrial estate"

    todo = out["lu_source"] == "none"
    if todo.any() and survey_gdf is not None and len(survey_gdf):
        s = _same_frame(survey_gdf, out.crs)
        if "lu_class" not in s.columns and "lu_code" in s.columns:
            s = s.assign(lu_class=s["lu_code"].map(LU_CLASS).fillna("other"))
        tree = s.sindex
        for i in out.index[todo]:
            p = pts.loc[i]
            near = list(tree.query(p.buffer(radius_m), predicate="intersects"))
            if not near:
                continue
            votes = Counter(s.iloc[near]["lu_class"])
            top, n = votes.most_common(1)[0]
            out.at[i, "lu_class"] = top
            out.at[i, "lu_source"] = (
                f"most common use among {n} surveyed building(s) within "
                f"{radius_m:.0f} m")
    return out
