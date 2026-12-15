"""Reject building-change detections that elevation and shape say are not buildings.

The change pass finds footprints in two images and compares them. On 30 cm
satellite over Ongole's outskirts that produces a long tail of small, confident,
wrong detections: a scrub patch, a tin sheet, a field boundary, a tree crown,
a bright patch of bare soil. Each one is reported as NEW CONSTRUCTION, because
in plan view, on one date, it does look like a roof.

None of them are buildings, and all of them have the same tell: **nothing
stands there**. A building is a thing with height. The nDSM knows that and the
RGB does not, so this module puts the two together.

WHY THIS IS A SEPARATE FILE
---------------------------
bldgchange.py is a verified port of the Satellite_Change_Detection_Suite and
has to stay one - its numbers are comparable with the suite's only while its
method is the suite's. So nothing here edits detection. This runs on the
finished table, through the `post_filter` hook, and every rejection is counted
and reported with its reason. An operator can see exactly how many detections
were dropped and why, and can turn any rule off.

THE RULES, AND WHY EACH ONE IS SAFE
-----------------------------------
Each rule only fires on positive evidence that something is NOT a building.
None of them fire on missing data: a footprint the elevation surface could not
measure is kept, not dropped, because "we could not check" and "we checked and
it is flat" are different findings and only the second is grounds for
rejection. That asymmetry is the whole design - a filter that drops what it
cannot see would quietly delete every real building in a nodata gap.

  area        Below MIN_AREA_M2 there is no building. The detector's own floor
              is 35 pixels, which at 30 cm is 3.15 m2 - a bush.
  width       A long thin sliver with enough area to pass is a field boundary
              or a road edge, not a roof.
  height      A NEW building that the later surface reads as flat ground, with
              enough pixels to be sure it is flat, was not built. Likewise a
              DEMOLISHED one the earlier surface read as flat was never there.
  vegetation  A NEW building that is green in the later image is a tree or a
              crop. Not applied to demolitions: a footprint that has gone back
              to vegetation is evidence FOR the demolition, not against it.

Only the three findings - NEW_CONSTRUCTION, DEMOLISHED, EXPANDED - are
filtered. PERSISTENT is context, not a claim, and dropping it would change
the baseline the change rate is measured against.
"""
import os

# A building in Ongole's outskirts is 40-150 m2. 15 m2 keeps a shed and a
# single-room structure, and rejects everything the detector picks off scrub.
MIN_AREA_M2 = float(os.environ.get("CF_MIN_AREA_M2", "15"))

# 4 * area / perimeter: the side length of a square of the same ratio, so it
# reads as a width in metres. A 2.5 m-wide structure is a shed; anything
# narrower that still has 15 m2 of area is 30 m long and 1 m wide.
MIN_WIDTH_M = float(os.environ.get("CF_MIN_WIDTH_M", "2.5"))

# Below this the surface saw no structure. Same value as the height server's
# own HS_MIN_HEIGHT, so the two agree on what counts as standing.
MIN_HEIGHT_M = float(os.environ.get("CF_MIN_HEIGHT_M", "2.0"))

# How many valid nDSM pixels a footprint needs before "it reads flat" is a
# statement about the ground rather than about the data. At 30 cm, 40 pixels
# is 3.6 m2 of surface actually seen.
HEIGHT_MIN_PIXELS = int(os.environ.get("CF_HEIGHT_MIN_PIXELS", "40"))

# Mean NDVI over the footprint in the later image. 0.25 is well above bare
# soil, a tin roof, concrete or a tiled roof, and well below a tree crown or a
# standing crop. Only applied where the later image actually has a
# near-infrared band; without one, ndvi_t2 is null and the rule never fires.
NDVI_MAX = float(os.environ.get("CF_NDVI_MAX", "0.25"))

FILTERED_TYPES = ("NEW_CONSTRUCTION", "DEMOLISHED", "EXPANDED")

REASONS = {
    "too_small": "smaller than a building",
    "too_narrow": "a sliver, not a footprint",
    "no_height_t2": "the later surface reads flat ground here - nothing was built",
    "no_height_t1": "the earlier surface read flat ground here - nothing stood there",
    "vegetation": "green in the later image - a tree or a crop, not a roof",
}


def thresholds():
    return {
        "min_area_m2": MIN_AREA_M2,
        "min_width_m": MIN_WIDTH_M,
        "min_height_m": MIN_HEIGHT_M,
        "height_min_pixels": HEIGHT_MIN_PIXELS,
        "ndvi_max": NDVI_MAX,
        "applies_to": list(FILTERED_TYPES),
    }


def _width_m(geom):
    """4A/P - the side of the square with the same area-to-perimeter ratio."""
    try:
        per = float(geom.length)
        if per <= 0:
            return None
        return 4.0 * float(geom.area) / per
    except Exception:
        return None


def _num(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return None if v != v else v


def judge(change_type, geom, ndvi_t2=None, height=None,
          rules=None):
    """-> (keep: bool, reason: str|None) for one change polygon.

    `height` is the dict heightchange.classify() produced for this row, or
    None where it was not measured. Only the raw per-epoch heights and pixel
    counts are read from it, never the verdict: the verdict is a finding and
    this is a filter, and chaining one off the other would let a change in how
    growth is judged silently change what gets detected at all.
    """
    ct = str(change_type or "").upper()
    if ct not in FILTERED_TYPES:
        return True, None
    on = rules if rules is not None else set(REASONS)

    area = _num(getattr(geom, "area", None))
    if "too_small" in on and area is not None and area < MIN_AREA_M2:
        return False, "too_small"

    w = _width_m(geom)
    if "too_narrow" in on and w is not None and w < MIN_WIDTH_M:
        return False, "too_narrow"

    if height:
        # Which date has to show something depends on what is being claimed.
        # A demolition is a claim about the EARLIER date, so it is the earlier
        # surface that has to have seen a building; checking the later one
        # would reject every true demolition, since by definition nothing
        # stands there now.
        if ct in ("NEW_CONSTRUCTION", "EXPANDED"):
            slot, reason = "t2", "no_height_t2"
        else:
            slot, reason = "t1", "no_height_t1"
        h = _num(height.get("height_%s_m" % slot))
        px = height.get("px_%s" % slot) or 0
        if (reason in on and h is not None and px >= HEIGHT_MIN_PIXELS
                and h < MIN_HEIGHT_M):
            return False, reason

    # Vegetation, later image. Not applied to a demolition - see the module
    # docstring - and not applied at all without a near-infrared band, where
    # ndvi_t2 is null.
    if "vegetation" in on and ct in ("NEW_CONSTRUCTION", "EXPANDED"):
        nd = _num(ndvi_t2)
        if nd is not None and nd > NDVI_MAX:
            return False, "vegetation"

    return True, None


def apply(gdf, heights=None, rules=None):
    """Filter a change table. -> (kept_gdf, kept_original_index, report).

    `heights` maps gdf index -> the height dict for that row, and may be
    empty: without elevation the area, width and vegetation rules still run,
    and the report says the height rule did not.
    """
    heights = heights or {}
    keep_mask, kept_idx = [], []
    dropped = {}
    dropped_by_type = {}
    for ix, row in zip(gdf.index, gdf.itertuples()):
        ok, why = judge(row.change_type, row.geometry,
                        ndvi_t2=getattr(row, "ndvi_t2", None),
                        height=heights.get(ix), rules=rules)
        keep_mask.append(ok)
        if ok:
            kept_idx.append(ix)
        else:
            dropped[why] = dropped.get(why, 0) + 1
            key = str(row.change_type)
            dropped_by_type.setdefault(key, {})
            dropped_by_type[key][why] = dropped_by_type[key].get(why, 0) + 1

    kept = gdf[keep_mask]
    n_findings = int(sum(1 for t in gdf["change_type"] if str(t) in FILTERED_TYPES))
    n_dropped = sum(dropped.values())
    report = {
        "state": "ok",
        "n_in": int(len(gdf)),
        "n_out": int(len(kept)),
        "n_findings_in": n_findings,
        "n_dropped": int(n_dropped),
        "dropped_pct_of_findings": (round(100.0 * n_dropped / n_findings, 1)
                                    if n_findings else 0.0),
        "dropped": {k: v for k, v in sorted(dropped.items())},
        "dropped_by_type": dropped_by_type,
        "reasons": REASONS,
        "thresholds": thresholds(),
        "height_rule_ran": bool(heights),
        "note": (
            "Detections rejected as not-buildings, with the reason for each. "
            "Only the three change findings are filtered; buildings standing "
            "on both dates are left alone. Nothing is rejected for missing "
            "data - a footprint the elevation surface could not measure is "
            "kept."
            + ("" if heights else " No elevation was available for this run, "
                                 "so the height rule did not run and flat "
                                 "ground was not rejected.")),
    }
    return kept, kept_idx, report
