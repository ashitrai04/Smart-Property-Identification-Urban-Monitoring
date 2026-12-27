"""Primary productivity and fish-yield potential.

This is the module the problem statement is really asking for, and it is the
one where it is easiest to produce a confident-looking number that means
nothing. So it is built around a single admission:

    SATELLITES DO NOT MEASURE PRIMARY PRODUCTIVITY. They measure reflectance.
    Chlorophyll-a is a standing stock - how much pigment is in the water now.
    Productivity is a rate - how much carbon is fixed per day. Going from the
    stock to the rate needs a physiological parameter (the assimilation
    number) and a light field, neither of which is in the imagery.

What this module therefore does is offer TWO INDEPENDENT ESTIMATORS of fish
yield potential and make them argue with each other:

    OPTICAL ROUTE     Sentinel-2 -> chl-a -> gross primary productivity
                      -> yield potential. Available everywhere, every pass,
                      but depends on an assumed assimilation number.

    EDAPHIC ROUTE     field conductivity + mean depth -> morpho-edaphic index
                      -> maximum sustainable yield, via the Indian reservoir
                      regression of Sugunan et al. (2002). Independent of the
                      imagery entirely, but needs two field numbers and is
                      therefore available only where someone has measured.

Where both exist, agreement is evidence and disagreement is a flag for field
survey. That cross-check IS the "scientifically defensible relationship
between remotely sensed observations and available field/reference
measurements" the problem statement asks us to establish - not a correlation
coefficient asserted in a slide, but a running comparison the platform
performs and reports on every water body it can.

The bridge that makes the edaphic route usable at all: CPCB's National Water
Quality Monitoring Programme measures ELECTRICAL CONDUCTIVITY at its lake and
pond stations, including stations in Gujarat such as Malav Talav. Conductivity
is exactly the edaphic term the Indian MEI needs. So the one field dataset
that does exist for Gujarat's inland waters happens to carry the one field
variable this model requires. Mean depth remains the gap - see DEPTH_NOTE.
"""
import math

CITATIONS = {
    "mei_yield": {
        "algorithm": "Morpho-edaphic index yield regression (India)",
        "source": "Sugunan, V.V., Mandal, S.K. & Rao, D.S.K. (2002). Fish "
                  "yield prediction through morpho-edaphic index and "
                  "estimation of stocking density for Indian reservoirs. "
                  "Indian Journal of Fisheries.",
        "equation": "MSY (kg/ha/yr) = 0.9897 * MEI^1.3888",
        "fit": "R^2 = 0.7366, from 17 Indian reservoirs",
        "mei_definition": "MEI = electrical conductivity (uS/cm) / mean depth (m). "
                          "Note the Indian convention uses conductivity; "
                          "Ryder's original MEI uses total dissolved solids.",
        "caveat": "Fitted on reservoirs, not on small urban tanks. Sugunan et "
                  "al. themselves report that the correlation between depth "
                  "and fish yield was non-significant across their 17 "
                  "reservoirs, so the depth term carries real uncertainty.",
    },
    "mei_yield_marshall": {
        "algorithm": "Morpho-edaphic index yield regression (African)",
        "source": "Marshall, B.E. (1984), as cited in CIFRI Bulletin 93.",
        "equation": "Y (kg/ha/yr) = 23.281 * MEI^0.447",
        "caveat": "Used in India before an Indian regression existed. Retained "
                  "as a second opinion because it has a far gentler exponent "
                  "than the Indian fit and the two diverge sharply at high "
                  "MEI - which is itself information about how uncertain this "
                  "class of model is.",
    },
    "gpp_from_chl": {
        "algorithm": "Chlorophyll-specific productivity",
        "source": "Standard phytoplankton physiology. The assimilation number "
                  "is an assumed parameter, not a retrieved one.",
        "equation": "GPP (mg C/m3/day) = chl_a * P_B_opt * photoperiod_h * f",
        "caveat": "P_B_opt is NOT measured by satellite. The default here is a "
                  "literature value for tropical eutrophic inland water; the "
                  "result scales linearly with it, so a factor-of-two error in "
                  "the assumption is a factor-of-two error in the output. "
                  "Always reported with its sensitivity range.",
    },
    "gujarat_gpp_reference": {
        "source": "CIFRI survey of Gujarat reservoirs, 1977-78 to 1982-83, as "
                  "reported in the FAO review of Indian reservoir fisheries.",
        "range_mg_c_m3_day": [70.92, 661.44],
        "mean": 218.42,
        "sd": 122.5,
        "use": "The only Gujarat-specific field measurement of primary "
               "productivity found. Used here as a plausibility envelope: an "
               "optical estimate far outside it is flagged, not corrected. It "
               "is forty years old and predates most of the nutrient loading "
               "these water bodies now carry, so an estimate ABOVE the range "
               "is not necessarily wrong.",
    },
    "gujarat_yield_precedent": {
        "source": "CIFRI, as reported in the FAO review of Indian reservoir "
                  "fisheries.",
        "finding": "Gujarat's reservoir landings of about 4000 t (1988-89) were "
                   "around half the 8000 t potential CIFRI estimated FROM "
                   "PRIMARY PRODUCTION RATES.",
        "use": "The precedent for this entire module. The productivity-to-"
               "yield chain is not a novelty invented for a hackathon; CIFRI "
               "ran it for Gujarat from field data. This platform's "
               "contribution is running the first link from orbit, at the "
               "scale of every tank rather than a survey sample.",
    },
}

DEPTH_NOTE = (
    "Mean depth is the one input here that neither satellite nor CPCB "
    "supplies. Optical remote sensing cannot measure depth in water this "
    "turbid - the signal is extinguished within centimetres. Options, in "
    "descending order of quality: an irrigation-department capacity curve "
    "for the tank; a bathymetric survey; a dead-storage-and-area estimate; "
    "or the class default below, which is a guess and is labelled as one "
    "everywhere it is used."
)

# Class defaults for mean depth, metres. Crude, and deliberately so: a
# platform that hides a guessed depth inside a confident yield number is
# worse than one that shows the guess. Every yield computed from these is
# tagged depth_source = "class default".
DEFAULT_MEAN_DEPTH_M = {
    "urban_lake": 2.5,       # Kankaria, Vastrapur - engineered, shallow
    "village_tank": 1.8,     # the commonest class in the inventory
    "wetland": 1.2,          # Thol, Nal Sarovar - very shallow, seasonal
    "reservoir": 6.0,        # Pariag and similar
}

# Chlorophyll-specific productivity. mg C per mg chl-a per hour.
# Tropical eutrophic inland water sits at the upper end of the usual range.
P_B_OPT_DEFAULT = 3.0
P_B_OPT_RANGE = (1.5, 5.0)      # the sensitivity envelope that gets reported

# Productive photoperiod. Ahmedabad is at 23.0 N, so daylength runs about
# 10.5-13.5 h; the productive fraction is shorter than the full day.
PHOTOPERIOD_H = 10.0

# Fraction of the optically-sensed surface concentration that represents the
# mixed productive layer. Satellites see roughly the first optical depth; in
# turbid inland water that is the top few tens of centimetres, which is also
# where most production happens. Set to 1.0 and documented rather than tuned,
# because tuning it without field data would be fitting to nothing.
MIXED_LAYER_FACTOR = 1.0


def gpp_from_chl(chl_mg_m3, p_b_opt=P_B_OPT_DEFAULT,
                 photoperiod_h=PHOTOPERIOD_H, f=MIXED_LAYER_FACTOR):
    """Gross primary productivity, mg C/m3/day, from chlorophyll-a.

    Linear in every assumed parameter, which is why the sensitivity range
    matters more than the central value.
    """
    return float(chl_mg_m3) * float(p_b_opt) * float(photoperiod_h) * float(f)


def gpp_with_sensitivity(chl_mg_m3, **kw):
    """GPP with the envelope implied by the assimilation number's range.

    Returns the central estimate plus the low and high ends, and says how it
    compares with CIFRI's measured Gujarat envelope. This is the honest form
    of the number and the only form the API serves.
    """
    lo_p, hi_p = P_B_OPT_RANGE
    central = gpp_from_chl(chl_mg_m3, **kw)
    lo = gpp_from_chl(chl_mg_m3, p_b_opt=lo_p,
                      photoperiod_h=kw.get("photoperiod_h", PHOTOPERIOD_H),
                      f=kw.get("f", MIXED_LAYER_FACTOR))
    hi = gpp_from_chl(chl_mg_m3, p_b_opt=hi_p,
                      photoperiod_h=kw.get("photoperiod_h", PHOTOPERIOD_H),
                      f=kw.get("f", MIXED_LAYER_FACTOR))
    ref = CITATIONS["gujarat_gpp_reference"]
    r_lo, r_hi = ref["range_mg_c_m3_day"]
    if central < r_lo:
        pos = "below"
    elif central > r_hi:
        pos = "above"
    else:
        pos = "within"
    return {
        "gpp_mg_c_m3_day": round(central, 1),
        "gpp_low": round(lo, 1),
        "gpp_high": round(hi, 1),
        "assumed_p_b_opt": P_B_OPT_DEFAULT,
        "p_b_opt_range": list(P_B_OPT_RANGE),
        "photoperiod_h": kw.get("photoperiod_h", PHOTOPERIOD_H),
        "vs_gujarat_field_range": pos,
        "gujarat_field_range": [r_lo, r_hi],
        "note": (
            "Scales linearly with the assumed assimilation number, which is "
            "not retrievable from imagery. The low-high span is that "
            "assumption's range, not a measurement error."
            + ("" if pos == "within" else
               "  This estimate falls %s CIFRI's 1977-83 Gujarat field range "
               "of %g-%g mg C/m3/day. Readings above that range are plausible "
               "- nutrient loading has risen substantially since - but should "
               "be treated as unverified." % (pos, r_lo, r_hi))),
    }


def mei(conductivity_us_cm, mean_depth_m):
    """Morpho-edaphic index, Indian convention: conductivity / mean depth."""
    d = float(mean_depth_m)
    if d <= 0:
        raise ValueError("mean depth must be positive")
    return float(conductivity_us_cm) / d


# The MEI range over which the Indian regression is credible. Sugunan et al.
# fitted 17 Indian reservoirs; published Indian reservoir MEI values sit
# broadly in the tens, not the hundreds, because reservoirs are deep.
#
# This bound is load-bearing. With conductivity 1200 uS/cm - ordinary for
# Gujarat, where inland water is often saline - and a 6 m depth, MEI is 200
# and the Indian regression returns 1553 kg/ha/yr. Indian reservoirs actually
# yield of the order of 50-150 kg/ha/yr. The exponent of 1.3888 is above one,
# so this model AMPLIFIES any error in MEI: it must not be run quietly
# outside the range it was fitted in.
MEI_CREDIBLE_RANGE = (1.0, 60.0)
# A sanity ceiling on reported yield. Above this the answer is "the inputs are
# wrong", not "this tank is extraordinarily productive".
YIELD_IMPLAUSIBLE_KG_HA_YR = 500.0


def yield_from_mei(conductivity_us_cm, mean_depth_m, depth_source="measured"):
    """Fish yield potential, kg/ha/yr, by two published MEI regressions.

    Both are reported. They diverge at high MEI because their exponents
    differ by a factor of three, and showing that divergence is more useful
    than picking a winner: it is a direct, visible measure of how much model
    choice alone contributes to the uncertainty. Where they diverge wildly,
    that is the finding.
    """
    m = mei(conductivity_us_cm, mean_depth_m)
    indian = 0.9897 * (m ** 1.3888)
    african = 23.281 * (m ** 0.447)
    spread = (max(indian, african) / min(indian, african)
              if min(indian, african) > 0 else float("inf"))

    lo, hi = MEI_CREDIBLE_RANGE
    warnings = []
    if m > hi:
        warnings.append(
            "MEI of %.0f is above the range (%g-%g) in which the Indian "
            "regression was fitted. Its exponent of 1.3888 amplifies input "
            "error, so the Indian figure below is almost certainly too high. "
            "The usual cause is a guessed mean depth that is too shallow, or "
            "a conductivity reading from saline water that the model treats "
            "as nutrient richness. Marshall's gentler exponent is the safer "
            "reading here." % (m, lo, hi))
    elif m < lo:
        warnings.append(
            "MEI of %.2f is below the fitted range (%g-%g); the yield figure "
            "is an extrapolation towards zero." % (m, lo, hi))
    if indian > YIELD_IMPLAUSIBLE_KG_HA_YR:
        warnings.append(
            "A yield of %.0f kg/ha/yr is implausible for an Indian inland "
            "water body - published figures are of the order of 50-150 "
            "kg/ha/yr. Treat this as a signal that the inputs are wrong, "
            "most likely the mean depth." % indian)
    if depth_source != "measured":
        warnings.append(
            "Mean depth here is a %s, not a measurement. Because MEI divides "
            "by depth, this is the dominant uncertainty in the figure."
            % depth_source)

    return {
        "credible": not warnings,
        "warnings": warnings,
        "mei_credible_range": list(MEI_CREDIBLE_RANGE),
        "mei": round(m, 3),
        "conductivity_us_cm": float(conductivity_us_cm),
        "mean_depth_m": float(mean_depth_m),
        "depth_source": depth_source,
        "yield_indian_kg_ha_yr": round(indian, 1),
        "yield_african_kg_ha_yr": round(african, 1),
        "model_spread_ratio": round(spread, 2),
        "preferred": "indian",
        "preferred_note": (
            "Sugunan et al. (2002), fitted on 17 Indian reservoirs, R^2 = "
            "0.7366. Preferred over Marshall (1984) for Indian waters."),
        "spread_note": (
            "The two published regressions differ by a factor of %.1f here. "
            "That is model uncertainty, on top of the uncertainty in the "
            "inputs." % spread),
        "depth_caveat": (DEPTH_NOTE if depth_source != "measured"
                         else "Mean depth supplied as a field measurement."),
    }


def cross_check(optical_gpp, mei_yield):
    """Do the optical and edaphic routes agree?

    They predict different quantities - carbon fixation against harvestable
    fish - so they cannot be compared directly. What CAN be compared is their
    ORDERING: both should rank a nutrient-rich tank above a nutrient-poor one.
    So the comparison here is of trophic band against yield band, which is a
    weaker claim than a correlation and an honest one.

    A platform that printed a single fused "productivity score" from these two
    would be hiding exactly the disagreement a fisheries officer needs to see.
    """
    if not optical_gpp or not mei_yield:
        return {
            "status": "single_route",
            "note": ("Only one route is available for this water body. The "
                     "optical route needs a cloud-free pass; the edaphic "
                     "route needs field conductivity and a mean depth. "
                     "Agreement cannot be assessed."),
        }

    # If the edaphic figure is outside the range its regression was fitted in,
    # comparing the two is worse than not comparing them: two estimates that
    # are both wrong-high will land in the same band and report "agree",
    # manufacturing confidence out of a shared error. Measured on Malav Talav,
    # where a guessed 6 m depth gave 1553 kg/ha/yr against an optical 1796 mg
    # C/m3/day - both in the top band, and the agreement was meaningless.
    if not mei_yield.get("credible", True):
        return {
            "status": "not_comparable",
            "note": ("The edaphic estimate falls outside the range its "
                     "regression was fitted in, so agreement with the optical "
                     "route would be coincidence rather than corroboration. "
                     "Fix the inputs - a measured mean depth above all - and "
                     "the cross-check becomes meaningful."),
            "edaphic_warnings": mei_yield.get("warnings") or [],
        }

    g = optical_gpp["gpp_mg_c_m3_day"]
    y = mei_yield["yield_indian_kg_ha_yr"]

    # Bands, chosen to be coarse enough that they are not over-claiming.
    def band(v, cuts):
        for i, c in enumerate(cuts):
            if v <= c:
                return i
        return len(cuts)

    g_band = band(g, [150, 400, 800])        # low / moderate / high / very high
    y_band = band(y, [50, 150, 300])
    names = ["low", "moderate", "high", "very high"]
    agree = abs(g_band - y_band) <= 1

    return {
        "status": "agree" if agree else "disagree",
        "optical_band": names[g_band],
        "edaphic_band": names[y_band],
        "note": (
            "Both routes place this water body in a comparable productivity "
            "band (%s optically, %s edaphically). That is corroboration from "
            "two independent data types - imagery and field chemistry - and "
            "is the strongest statement this platform can make about a water "
            "body." % (names[g_band], names[y_band])
            if agree else
            "The two routes disagree: optically %s, edaphically %s. This is a "
            "FIELD SURVEY FLAG, not an error to be averaged away. Common "
            "causes, in order of likelihood: the mean depth is a class "
            "default rather than a measurement; the conductivity reading is "
            "from a different season than the satellite pass; or the water "
            "body is sediment-dominated, which lifts the optical signal "
            "without lifting real productivity."
            % (names[g_band], names[y_band])),
    }


def stocking_density(yield_kg_ha_yr, survival=0.6, harvest_weight_kg=0.8):
    """Fingerlings per hectare implied by a yield potential.

    The number a fisheries department actually acts on. Stated with its two
    assumptions exposed, because both vary by species and by management.
    """
    if yield_kg_ha_yr <= 0:
        return None
    n = yield_kg_ha_yr / (float(harvest_weight_kg) * float(survival))
    return {
        "fingerlings_per_ha": int(round(n)),
        "assumed_survival": survival,
        "assumed_harvest_weight_kg": harvest_weight_kg,
        "note": ("Derived from the yield potential by assuming %.0f%% survival "
                 "to a %.1f kg harvest weight. Both are management "
                 "assumptions, not measurements; change them and this number "
                 "changes proportionally."
                 % (100 * survival, harvest_weight_kg)),
    }
