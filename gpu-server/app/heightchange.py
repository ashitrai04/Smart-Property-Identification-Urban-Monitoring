"""Height change between two epochs, for the building-change pass.

Building change detection already answers "is there a building here now that
was not here before". This answers the question that follows: of the buildings
that were there both times, which ones got TALLER - a floor added on top of an
existing footprint, which no plan-view detector can see, because the outline
does not move.

    new footprint          -> bldgchange sees it            (change.py)
    footprint grew sideways-> bldgchange sees it            (EXPANDED)
    footprint grew upwards -> nothing sees it               (this module)

That last case is the common one in Ongole. A ground-floor house becomes G+1
with the same walls, and the only evidence in the imagery is a slightly longer
shadow. In elevation it is a 3 m step.

WHAT MAKES THIS HARD, AND WHAT IS DONE ABOUT IT
-----------------------------------------------
The two elevation surfaces are not the same instrument. The 2017 and 2026
satellite nDSMs come from different stereo pairs years apart; the 2022 drone
pair is a different platform again. Measured over 200 real Ongole footprints:

    epoch     measured   median height
    2017 sat    90/200       3.40 m
    2026 sat   175/200       4.73 m

The 2017 surface simply resolves less of a roof than the 2026 one does. So a
raw per-building delta of +1.3 m is mostly the difference between two sensors,
and reporting it as growth would report the sensors as growth across the whole
city at once.

Two defences, and neither is optional:

1. **The offset is measured and removed, from the data itself.** Buildings
   that change detection calls PERSISTENT - same footprint, both dates - did
   not, as a population, grow. The median of their deltas is therefore the
   systematic offset between the two surfaces, and it is subtracted from every
   delta before anything is called change. This is calibration against the
   scene in hand, not against a number someone wrote down once.

2. **The noise floor is measured too, and sets the bar.** The spread of those
   same persistent deltas is how much two measurements of an unchanged roof
   disagree. A building is only called changed when its corrected delta clears
   both an absolute floor (one storey) and K times that spread. On a noisy
   pair the bar rises by itself and fewer buildings are flagged, which is the
   correct response to a noisier pair.

Below MIN_CALIB persistent pairs there is no population to calibrate against,
and this module says so and reports raw deltas marked `uncalibrated` rather
than inventing an offset from twelve buildings.

HOW TO READ THE OUTPUT
----------------------
Per building: a flag for someone to check. `floor_delta_est` is two storey
estimates subtracted, so its error is both of theirs.

Per area: the finding. `summarise()` returns the counts and the calibration
that produced them, and the calibration block is part of the finding - a run
whose persistent spread is 3 m supports a much weaker claim than one whose
spread is 0.6 m, and the number is right there to show it.
"""
import os
import statistics

import floorchange as FC

# Storey height used to turn a metre delta into "a floor was added". The same
# 3.0 m the height server's own floor rule uses, so the two agree on what one
# storey is even though they disagree on where the cut points sit.
FLOOR_M = float(os.environ.get("HC_FLOOR_M", "3.0"))

# The absolute floor under the flag bar: a change smaller than most of one
# storey is not a storey, however quiet the pair is.
MIN_DELTA_M = float(os.environ.get("HC_MIN_DELTA_M", "2.0"))

# Multiples of the persistent-population spread that a delta must also clear.
# 2.0 puts the bar near the 95th percentile of "unchanged" if the deltas were
# normal; they are not quite, which is why the absolute floor is there too.
K_SIGMA = float(os.environ.get("HC_K_SIGMA", "2.0"))

# Persistent pairs needed before an offset and a spread mean anything.
MIN_CALIB = int(os.environ.get("HC_MIN_CALIB", "30"))

# Qualities the height server returns that are good enough to difference.
# "rough" is deliberately included: a parapet or a water tank makes a roof
# rough on both dates, so it cancels in the delta, and excluding it would drop
# a third of real buildings. "below_min_height" is NOT - it means the surface
# saw nothing standing, which is a real observation for a vacant plot but not
# a roof measurement.
USABLE = {"good", "rough"}

# A footprint the earlier surface saw as flat. On an nDSM this means one of
# two things and the data does not say which: bare ground, so whatever stands
# there now was built in between - or a stereo pair that failed to resolve the
# roof, which the 2017 satellite surface does for a third of Ongole's
# footprints. Promoting these to growth would turn that failure into a finding
# across the whole city, so they are counted and named instead, with the
# ambiguity stated. EMPTY_MIN_PIXELS is the one thing that can be checked:
# plenty of valid pixels, all near zero, is ground; a handful is a failure.
EMPTY_MIN_PIXELS = int(os.environ.get("HC_EMPTY_MIN_PIXELS", "60"))

# A delta this large is not a building changing; it is a mismatch - two
# different roofs matched to each other, or a tree that arrived over one.
# Reported as `implausible` rather than as a 12-storey addition.
MAX_DELTA_M = float(os.environ.get("HC_MAX_DELTA_M", "20.0"))
# Whether a standing building measured shorter is reported as a floor loss.
# Off by default: see classify(). Set HC_REDUCTIONS_CONFIRMED=1 for a pair of
# surfaces known to resolve tall roofs (a survey-grade DSM on both dates).
REDUCTIONS_CONFIRMED = os.environ.get("HC_REDUCTIONS_CONFIRMED", "0") == "1"

# WHICH SURVEYS MAY DRIVE A FLOOR VERDICT
# ---------------------------------------
# Satellite only on this host, and for a measured reason rather than a
# preference. The drone mosaic registered here is a 3 m surface: an Ongole
# house is about nine pixels across on it, and a 200-footprint trial measured
# nine of them. Differencing that against anything produces a number, and the
# number would be noise wearing a storey count.
#
# The survey-grade drone DTM/DSM does exist, at the resolution this needs, on
# the other laptop. Until it is registered here, a drone epoch is refused with
# a pointer to where the data lives - not answered badly. Set
# HC_FLOOR_PLATFORMS to widen this once that pair is served locally.
FLOOR_PLATFORMS = tuple(
    p.strip().lower()
    for p in os.environ.get("HC_FLOOR_PLATFORMS", "satellite").split(",")
    if p.strip())

# A storey is 3 m. A surface sampled coarser than this cannot resolve one,
# whatever platform it was flown on, so the resolution rule is kept separate
# from the platform rule: a fine drone pair registered here later passes on
# its own merits, and a coarse satellite one would still be refused.
FLOOR_MAX_GSD_M = float(os.environ.get("HC_FLOOR_MAX_GSD_M", "1.0"))


def epoch_usable(ep):
    """-> (ok, reason) for whether an epoch may drive a floor-change verdict.

    `ep` is an epoch dict as /epochs returns it. The reason is written for
    someone who has to decide what to do about it, so it names the survey,
    the measurement that disqualified it, and where the usable data is.
    """
    if not isinstance(ep, dict):
        return False, "no description of this elevation survey"
    key = ep.get("key") or "?"
    label = ep.get("label") or key
    if not ep.get("ready"):
        return False, "%s is not ready on the height server" % label
    plat = str(ep.get("platform") or "").strip().lower()
    gsd = ep.get("gsd_m")
    try:
        gsd = float(gsd) if gsd is not None else None
    except (TypeError, ValueError):
        gsd = None
    if gsd is not None and gsd > FLOOR_MAX_GSD_M:
        extra = ""
        if plat == "drone":
            extra = (" The survey-grade drone DTM/DSM is on the other laptop "
                     "at the resolution this needs; register it here to use "
                     "it.")
        return False, ("%s is sampled at %.2f m, too coarse to resolve a "
                       "%.1f m storey (limit %.2f m).%s"
                       % (label, gsd, FLOOR_M, FLOOR_MAX_GSD_M, extra))
    if FLOOR_PLATFORMS and plat not in FLOOR_PLATFORMS:
        return False, ("floor change is measured from %s surveys only on this "
                       "host; %s is a %s survey."
                       % (" or ".join(FLOOR_PLATFORMS), label, plat or "unknown")
                       + (" The survey-grade drone DTM/DSM is on the other "
                          "laptop." if plat == "drone" else ""))
    return True, ""

VERDICTS = {
    "vertical-growth": "measured taller on the later date by more than the pair's own noise",
    "vertical-reduction": "measured shorter on the later date by more than the pair's own noise",
    "reduction-unconfirmed": ("measured shorter on the later date, on a footprint "
                              "that is still standing - more often a surface "
                              "that under-reads tall roofs than a floor taken "
                              "down, so it is a check, not a finding"),
    "height-consistent": "the two dates agree within the pair's own noise",
    "built-up": "no building on the earlier date; this is the height it now stands at",
    "height-removed": "stood this tall on the earlier date and is gone",
    "earlier-surface-empty": ("the earlier surface saw flat ground here and "
                              "something stands here now - either built in "
                              "between, or the earlier surface failed to "
                              "resolve the roof"),
    "unassessed": "one or both dates returned no usable roof measurement",
    "implausible": "the two dates differ by more than any single building plausibly changes",
}


def _spread(vals):
    """Robust sigma from the median absolute deviation.

    Not the standard deviation: a handful of genuinely-grown buildings sit in
    the persistent population (change detection is not perfect), and they
    would inflate an SD enough to raise the bar above themselves. The MAD does
    not move for them. 1.4826 is the consistency constant that makes MAD
    comparable with an SD on normal data.
    """
    if len(vals) < 3:
        return None
    med = statistics.median(vals)
    mad = statistics.median([abs(v - med) for v in vals])
    return 1.4826 * mad


def calibrate(pairs):
    """Offset and noise floor from unchanged buildings. -> dict.

    `pairs` is [(h1, h2), ...] for buildings standing on BOTH dates, which is
    the only population whose true delta is known to be about zero.

    Returns `state`:
      "calibrated"   enough pairs; offset and bar are from this scene
      "uncalibrated" too few pairs; deltas are reported raw and the absolute
                     floor is the only bar
    """
    d = [b - a for a, b in pairs
         if a is not None and b is not None and abs(b - a) <= MAX_DELTA_M]
    if len(d) < MIN_CALIB:
        return {
            "state": "uncalibrated",
            "n_persistent": len(d),
            "offset_m": 0.0,
            "spread_m": None,
            "bar_m": round(MIN_DELTA_M, 2),
            "note": ("only %d unchanged buildings were measured on both dates, "
                     "fewer than the %d needed to measure the offset between "
                     "the two surfaces. Deltas below are raw: part of each one "
                     "is the difference between the two sensors, and this run "
                     "cannot say how much." % (len(d), MIN_CALIB)),
        }
    offset = float(statistics.median(d))
    sigma = _spread(d)
    # Ties AT THE MEDIAN, not at zero. What collapses the MAD is a majority of
    # the population sharing one delta, and that shared delta is not always
    # 0.00: on the Ongole satellite pair a sub-area tied at exactly +1.05 m,
    # a constant offset between the two surfaces rather than no difference at
    # all. Counting zeros there reported 48 ties when 61 buildings were
    # actually locked together, and described them as "the same height" when
    # they were a metre apart on every roof.
    ties = sum(1 for v in d if abs(v - offset) < 1e-6)

    # A spread of exactly zero is not two surfaces agreeing perfectly; it is a
    # tied population. Both of these nDSMs were partly synthesised from a
    # storey count at the same 3.4 m per floor - the 2017 layer entirely, the
    # 2026 layer for about a fifth of its built-up pixels - so a roof whose
    # pixels are mostly on that grid reports the identical multiple of 3.4 on
    # both dates and differences to exactly 0.00. Measured on this scene, 73
    # of 131 usable pairs tied that way, which puts the median AND the median
    # absolute deviation at zero.
    #
    # Reported as "calibrated, spread 0.00 m" that reads as an immaculate pair
    # and sets the tightest possible bar, when the truth is the opposite: the
    # unchanged population cannot measure the noise here, because it shares a
    # quantisation grid with the thing being measured. Say so, and fall back
    # to the absolute floor rather than inventing a bar from a degenerate
    # statistic.
    if sigma is not None and sigma < 1e-6:
        return {
            "state": "degenerate",
            "n_persistent": len(d),
            "tied_pairs": ties,
            "offset_m": round(offset, 2),
            "spread_m": None,
            "bar_m": round(MIN_DELTA_M, 2),
            "note": ("%d of the %d unchanged buildings differ by exactly the "
                     "same amount (%+.2f m) on the two dates, so the scatter "
                     "of the unchanged population is zero and cannot set a "
                     "noise floor. That is a property of the surfaces, not of "
                     "the city: both were partly built from a storey count at "
                     "the same step, so a roof lands on the identical value "
                     "twice. The bar falls back to %.2f m, and anything "
                     "flagged here should be read as a floor count differenced "
                     "rather than a height measured."
                     % (ties, len(d), offset, MIN_DELTA_M)),
        }

    bar = max(MIN_DELTA_M, K_SIGMA * sigma) if sigma is not None else MIN_DELTA_M
    return {
        "state": "calibrated",
        "n_persistent": len(d),
        "tied_pairs": ties,
        "offset_m": round(offset, 2),
        "spread_m": round(sigma, 2) if sigma is not None else None,
        "bar_m": round(bar, 2),
        "note": ("the %d buildings standing on both dates differ by a median of "
                 "%+.2f m, which is taken as the offset between the two "
                 "elevation surfaces and removed from every delta. They scatter "
                 "by %s m about that, so a building is only called changed past "
                 "%.2f m." % (len(d), offset,
                              "%.2f" % sigma if sigma is not None else "?", bar)),
    }


def classify(change_type, h1, q1, h2, q2, calib, px1=None, px2=None):
    """-> dict of the height columns for one change polygon.

    `change_type` is bldgchange's own label, because what a height means
    depends on it: for a demolition there is no later height to compare, and
    reporting its delta as a 6 m reduction would double-count a finding the
    footprint pass already made.
    """
    ct = str(change_type or "").upper()
    usable1 = h1 is not None and q1 in USABLE
    usable2 = h2 is not None and q2 in USABLE
    # "Flat, and enough pixels to be sure it is flat" - see EMPTY_MIN_PIXELS.
    empty1 = (q1 == "below_min_height" and h1 is not None
              and (px1 or 0) >= EMPTY_MIN_PIXELS)
    out = {
        "height_t1_m": round(float(h1), 2) if h1 is not None else None,
        "height_t2_m": round(float(h2), 2) if h2 is not None else None,
        "height_quality_t1": q1,
        "height_quality_t2": q2,
        # Carried so changefilter can tell "flat ground" from "not enough
        # surface to say". Without the count, a footprint in a nodata gap
        # reads exactly like one over an empty plot.
        "px_t1": int(px1 or 0),
        "px_t2": int(px2 or 0),
        "height_delta_m": None,
        "height_delta_raw_m": None,
        "floors_t1_est": FC.floors_from_height(h1) if usable1 else None,
        "floors_t2_est": FC.floors_from_height(h2) if usable2 else None,
        "floor_delta_est": None,
        "height_contradicts_footprint": None,
        "height_verdict": "unassessed",
        "height_confidence": None,
        "height_note": VERDICTS["unassessed"],
    }

    # A building that is new, or gone, has only one height by definition. The
    # footprint pass has already made the finding; the height says how much
    # building it is, which is what a department needs to cost it.
    bar = float(calib.get("bar_m") or MIN_DELTA_M)

    if ct == "NEW_CONSTRUCTION":
        if not usable2:
            return out
        out["height_verdict"] = "built-up"
        out["height_confidence"] = "medium" if q2 == "good" else "low"
        out["height_note"] = ("new building standing %.1f m, about %s"
                              % (h2, _storeys(out["floors_t2_est"])))
        # Elevation is independent evidence about a footprint finding, and
        # worth reporting when it disagrees: a building called NEW that
        # already stood its full height on the earlier date was not built in
        # between, it was missed by the earlier detection. Flagged rather than
        # overruled - the footprint pass sees colour and texture this does not.
        if usable1 and float(h1) >= float(h2) - bar:
            out["height_contradicts_footprint"] = True
            out["height_confidence"] = "low"
            out["height_note"] += ("; but it already measured %.1f m on the "
                                   "earlier date, so check whether the earlier "
                                   "detection missed it" % h1)
        else:
            out["height_contradicts_footprint"] = False
        return out

    if ct == "DEMOLISHED":
        if not usable1:
            return out
        out["height_verdict"] = "height-removed"
        out["height_confidence"] = "medium" if q1 == "good" else "low"
        out["height_note"] = ("stood %.1f m, about %s, and is gone"
                              % (h1, _storeys(out["floors_t1_est"])))
        if usable2 and float(h2) >= float(h1) - bar:
            out["height_contradicts_footprint"] = True
            out["height_confidence"] = "low"
            out["height_note"] += ("; but something still measures %.1f m here "
                                   "on the later date, so check whether it was "
                                   "demolished at all" % h2)
        else:
            out["height_contradicts_footprint"] = False
        return out

    # PERSISTENT and EXPANDED: both dates exist, so the delta is the product.
    if not usable1 and empty1 and usable2 and float(h2) >= bar:
        # Named, not scored. The delta is recorded so it can be looked at, but
        # no verdict of growth is claimed from a surface that may simply have
        # failed here - see EMPTY_MIN_PIXELS.
        out["height_delta_raw_m"] = round(float(h2) - float(h1), 2)
        out["height_verdict"] = "earlier-surface-empty"
        out["height_confidence"] = "low"
        out["height_note"] = (
            "the earlier surface reads flat here across %d pixels and %.1f m "
            "stands here now. Either it was built in between, or the earlier "
            "surface did not resolve the roof - this run cannot tell which, so "
            "no growth is claimed." % (px1 or 0, h2))
        return out
    if not (usable1 and usable2):
        missing = "the earlier date" if not usable1 else "the later date"
        out["height_note"] = ("no usable roof measurement on %s (%s)"
                              % (missing, q1 if not usable1 else q2))
        return out

    raw = float(h2) - float(h1)
    out["height_delta_raw_m"] = round(raw, 2)
    corrected = raw - float(calib.get("offset_m") or 0.0)
    out["height_delta_m"] = round(corrected, 2)

    if abs(raw) > MAX_DELTA_M:
        out["height_verdict"] = "implausible"
        out["height_confidence"] = "low"
        out["height_note"] = ("the two dates differ by %+.1f m, past the %.0f m "
                              "beyond which this is a matching error rather "
                              "than a building" % (raw, MAX_DELTA_M))
        return out

    if abs(corrected) < bar:
        out["floor_delta_est"] = 0
        out["height_verdict"] = "height-consistent"
        out["height_confidence"] = "medium"
        out["height_note"] = ("%+.1f m between the two dates, inside this run's "
                              "%.1f m noise bar" % (corrected, bar))
        return out

    # Storeys from the DELTA, not from differencing the two class estimates.
    # The class cuts are 6.5/11.0/15.0 m, so a house that went from 6.8 m to
    # 10.2 m sits in class 2 on both dates and differencing them reports no
    # change at all - it loses exactly the growth that happens inside a class.
    # A difference is also the better-founded number: the parapet and water
    # tank that inflate an absolute height are on the roof on both dates, so
    # they cancel, which is why FLOOR_M can be applied to a delta and not to a
    # height. floors_t1_est / floors_t2_est stay as context, not as the sum.
    storeys = max(1, int(round(abs(corrected) / FLOOR_M)))
    out["floor_delta_est"] = storeys if corrected > 0 else -storeys
    # Confidence is about the measurement, not the size of the change. A clean
    # roof on both dates in a calibrated run is the only "high" there is.
    clean = q1 == "good" and q2 == "good"
    if calib.get("state") != "calibrated":
        out["height_confidence"] = "low"
    elif clean and abs(corrected) >= 2 * bar:
        out["height_confidence"] = "high"
    elif clean:
        out["height_confidence"] = "medium"
    else:
        out["height_confidence"] = "low"

    if corrected > 0:
        out["height_verdict"] = "vertical-growth"
        out["height_note"] = ("%.1f m taller than on the earlier date, about %s "
                              "added%s" % (corrected, _storeys(storeys),
                                           "" if ct != "EXPANDED" else
                                           ", on a footprint that also grew"))
    elif not REDUCTIONS_CONFIRMED:
        # A storey taken off a building whose walls are still standing is
        # rare; a satellite surface reading a tall roof short is not. Measured
        # on Ongole against the survey-grade 2022 drone heights, the 2026
        # surface reads 4+ storey buildings at about half their height (7.4 m
        # for 13.7 m) because it is blurred into the street around them - so
        # every one of those reads as floors lost. Reported, so it can be
        # looked at, but never counted as a loss.
        out["height_verdict"] = "reduction-unconfirmed"
        out["height_confidence"] = "low"
        out["height_note"] = ("%.1f m shorter than on the earlier date (about %s), "
                              "but the footprint is still standing; unconfirmed - "
                              "a surface that under-reads tall roofs gives the "
                              "same reading" % (abs(corrected), _storeys(storeys)))
    else:
        out["height_verdict"] = "vertical-reduction"
        out["height_note"] = ("%.1f m shorter than on the earlier date, about %s "
                              "removed" % (abs(corrected), _storeys(storeys)))
    return out


def _storeys(n):
    if not n:
        return "an unknown number of storeys"
    return "1 storey" if int(n) == 1 else "%d storeys" % int(n)


def summarise(rows, calib, epoch_t1=None, epoch_t2=None, quantised=None):
    """The block the report and the webapp panel read. `rows` are classify()s.

    The calibration travels with the counts on purpose. "41 buildings grew" is
    not a finding on its own - it is a finding alongside the spread of the
    pair that produced it, and separating the two is how a noisy run becomes a
    headline.
    """
    counts, conf = {}, {}
    for r in rows:
        v = r.get("height_verdict") or "unassessed"
        counts[v] = counts.get(v, 0) + 1
        if v in ("vertical-growth", "vertical-reduction"):
            c = r.get("height_confidence") or "low"
            conf[c] = conf.get(c, 0) + 1
    # A surface that only takes values one storey apart cannot report half a
    # storey of growth, and differencing it against a continuous one puts a
    # whole quantisation step into deltas that are really much smaller. That
    # is the single biggest limit on what these numbers mean when it applies,
    # so it goes in the caveat rather than in a footnote nobody reads.
    quant = {k: v for k, v in (quantised or {}).items() if v}
    grown = [r for r in rows if r.get("height_verdict") == "vertical-growth"]
    lost = [r for r in rows if r.get("height_verdict") == "vertical-reduction"]
    assessed = sum(counts.get(k, 0) for k in
                   ("vertical-growth", "vertical-reduction",
                    "reduction-unconfirmed", "height-consistent"))
    floors_added = sum(int(r["floor_delta_est"]) for r in grown
                       if r.get("floor_delta_est"))
    return {
        "epoch_t1": epoch_t1,
        "epoch_t2": epoch_t2,
        "n_rows": len(rows),
        "assessed": assessed,
        "verdicts": dict(sorted(counts.items())),
        "growth_confidence": conf,
        "growth_rate_pct": (round(100.0 * len(grown) / assessed, 1)
                            if assessed else None),
        "median_growth_m": (round(statistics.median(
            [r["height_delta_m"] for r in grown]), 2) if grown else None),
        "median_reduction_m": (round(statistics.median(
            [r["height_delta_m"] for r in lost]), 2) if lost else None),
        "floors_added_est": floors_added or None,
        "calibration": calib,
        "quantised_epochs": quant or None,
        "verdict_meanings": VERDICTS,
        "caveat": (
            ("".join(
                "The %s surface is quantised to %.2f m - it only ever takes "
                "values that far apart, because it was synthesised from a "
                "storey count rather than measured. Against it, the smallest "
                "change that can be seen at all is one step, and a delta of "
                "about %.2f m may be one quantisation step rather than any "
                "growth. Treat this comparison as floor counts differenced, "
                "not as heights. " % (k, v, v) for k, v in quant.items())
             if quant else "") +
            "Height change is measured between two elevation surfaces built by "
            "different instruments years apart, so a per-building delta carries "
            "both buildings' measurement error and whatever the two sensors "
            "disagree about. The offset between them is removed using the "
            "buildings this same run found unchanged, and the bar for calling a "
            "change is set from how much those unchanged buildings still "
            "scatter. Read the rate, and the calibration block beside it, "
            "before reading any single pin."),
    }
