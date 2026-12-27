"""Aquaculture and fisheries suitability, per water body.

The problem statement's actual deliverable: "enable spatial comparison and
periodic monitoring of water bodies to support identification of locations
potentially suitable for fisheries and aquaculture interventions."

So this produces a ranking. Three rules govern how:

1. NO SINGLE FUSED SCORE WITHOUT ITS PARTS. A 0-100 number that blends
   trophic state, permanence and size tells a planner nothing about WHY a
   tank ranked where it did, and cannot be argued with. Every score here
   carries its component scores and the reason each was assigned.

2. MISSING DATA IS NOT A ZERO. A tank with no depth measurement is not
   unsuitable; it is unassessed on that criterion. Scoring it zero would rank
   well-surveyed tanks above unsurveyed ones, which measures survey effort
   rather than suitability. Components are averaged over what is KNOWN, and
   the count of known components is reported as the score's coverage.

3. SUITABILITY IS FOR AN INTERVENTION, NOT IN THE ABSTRACT. A hypereutrophic
   tank is poor for stocking and excellent for a remediation programme. The
   same water body therefore gets a different score per intervention, and the
   caller says which one they are planning.
"""

INTERVENTIONS = {
    "stocking": {
        "label": "Culture-based fisheries (stocking and harvest)",
        "description": "Stock fingerlings in a seasonal or perennial tank and "
                       "harvest a crop. The commonest inland fisheries "
                       "intervention in Gujarat and the one with the lowest "
                       "capital requirement.",
    },
    "cage_culture": {
        "label": "Cage or pen culture",
        "description": "Fixed cages in a larger, deeper, perennial water "
                       "body. Needs depth and year-round water; tolerates "
                       "lower natural productivity because feed is supplied.",
    },
    "remediation": {
        "label": "Remediation priority",
        "description": "Where the water body is degraded enough that "
                       "restoration should precede any fisheries use. Ranks "
                       "the WORST water highest - deliberately inverted.",
    },
}


def _score_trophic(trophic, intervention):
    """Trophic state against what the intervention needs.

    Mesotrophic-to-eutrophic is the productive sweet spot for capture
    fisheries: enough algal production to feed a stock, not so much that the
    tank crashes at night. Hypereutrophic is a liability for stocking and the
    whole point for remediation.
    """
    if not trophic:
        return None, "no trophic reading"
    table = {
        "stocking": {
            "oligotrophic": (25, "too little natural production to support a "
                                 "stock without fertilisation"),
            "mesotrophic": (90, "the productive band preferred for "
                                "sustainable capture fisheries"),
            "eutrophic": (80, "high natural production and high yield, with "
                              "a manageable oxygen risk"),
            "hypereutrophic": (20, "bloom conditions - oxygen crash and fish "
                                   "kill risk outweigh the high production"),
        },
        "cage_culture": {
            "oligotrophic": (70, "low natural production matters less when "
                                 "feed is supplied; clear water suits cages"),
            "mesotrophic": (85, "good water quality for caged stock"),
            "eutrophic": (55, "cages concentrate oxygen demand; eutrophic "
                              "water narrows the margin"),
            "hypereutrophic": (10, "unsuitable - caged fish cannot escape a "
                                   "nocturnal oxygen crash"),
        },
        "remediation": {
            "oligotrophic": (5, "healthy - no remediation needed"),
            "mesotrophic": (15, "healthy"),
            "eutrophic": (60, "enriched; worth watching and worth source "
                              "control"),
            "hypereutrophic": (95, "degraded - restoration should precede any "
                                   "fisheries use"),
        },
    }
    row = table.get(intervention, {}).get(trophic)
    return row if row else (None, "trophic class not scored for this "
                                  "intervention")


def _score_permanence(share_of_inventory, observations, dry_share):
    """Does the tank hold water, and for how much of the year?

    Water permanence is the hard constraint on stocking: a tank that dries
    cannot carry a stock to harvest. Measured as the share of observed dates
    on which water was actually found, which is a direct observation and one
    of the few things this platform measures rather than models.
    """
    if observations is None or observations < 2:
        return None, ("needs at least two dated observations to say anything "
                      "about permanence")
    if dry_share is None:
        return None, "no dry-fraction measurement"
    wet = 1.0 - dry_share
    if wet >= 0.95:
        return 95, "water present on every observed pass - perennial"
    if wet >= 0.75:
        return 80, "water present on most passes - near-perennial"
    if wet >= 0.5:
        return 55, ("water present on about half the passes - seasonal; "
                    "stocking must fit the wet window")
    if wet >= 0.25:
        return 25, "dry on most passes - only a short seasonal fishery"
    return 10, "dry on nearly every pass - not a viable fishery"


def _score_size(area_ha, intervention):
    """Area, against what the intervention needs to be worth doing."""
    if not area_ha:
        return None, "no area"
    if intervention == "cage_culture":
        if area_ha >= 100:
            return 95, "large enough for cage batteries with room to flush"
        if area_ha >= 20:
            return 70, "workable for a small cage installation"
        if area_ha >= 5:
            return 35, "tight for cages - limited water exchange around them"
        return 10, "too small for cage culture"
    # stocking and remediation
    if area_ha >= 50:
        return 90, "large enough for a commercially meaningful harvest"
    if area_ha >= 10:
        return 80, "a good size for culture-based fisheries"
    if area_ha >= 2:
        return 60, "small but viable for village-level stocking"
    if area_ha >= 0.5:
        return 35, "very small - subsistence scale at best"
    return 15, "below the size at which stocking repays the effort"


def _score_obstruction(floating_share):
    """Floating mats: a direct, physical obstruction to a fishery."""
    if floating_share is None:
        return None, "no floating-cover measurement"
    if floating_share < 0.02:
        return 95, "surface essentially clear"
    if floating_share < 0.10:
        return 70, "light floating cover"
    if floating_share < 0.30:
        return 35, ("substantial floating mat - obstructs netting and drives "
                    "night-time oxygen demand")
    return 10, ("surface largely covered by mat - clearance required before "
                "any fisheries use")


def _score_confidence(reportable, assessed_ha, area_ha):
    """How much of the water body we could actually read.

    Not a suitability criterion. It is carried alongside the score so that a
    confident-looking rank built on a tenth of a tank is visible as such.
    """
    if not reportable:
        return None, "not reportable at Sentinel-2 resolution"
    if not area_ha or not assessed_ha:
        return None, "no coverage measurement"
    cov = assessed_ha / area_ha
    if cov >= 0.8:
        return 95, "most of the water body was readable"
    if cov >= 0.5:
        return 70, "about half the water body was readable"
    if cov >= 0.25:
        return 45, "only a quarter of the water body was readable"
    return 20, "very little of the water body was readable"


WEIGHTS = {
    "stocking": {"trophic": 0.30, "permanence": 0.30, "size": 0.20,
                 "obstruction": 0.20},
    "cage_culture": {"trophic": 0.25, "permanence": 0.35, "size": 0.25,
                     "obstruction": 0.15},
    "remediation": {"trophic": 0.55, "permanence": 0.15, "size": 0.15,
                    "obstruction": 0.15},
}


def score(observation, *, intervention="stocking", observations=None,
          dry_share=None):
    """Suitability for one water body and one intervention.

    `observation` is the record from observe.observe(). `observations` and
    `dry_share` come from the time series - a single date cannot speak to
    permanence, and this says so rather than guessing.
    """
    if intervention not in INTERVENTIONS:
        raise KeyError("unknown intervention %r; have %s"
                       % (intervention, ", ".join(INTERVENTIONS)))

    wb = observation.get("water_body") or {}
    areas = observation.get("areas") or {}
    area_ha = wb.get("inventory_area_ha")
    floating_share = None
    if areas.get("water_ha"):
        floating_share = (areas.get("floating_ha") or 0.0) / areas["water_ha"]

    parts = {}
    s, why = _score_trophic(observation.get("dominant_trophic_class"),
                            intervention)
    parts["trophic"] = {"score": s, "reason": why,
                        "value": observation.get("dominant_trophic_class")}
    s, why = _score_permanence(areas.get("share_of_inventory"), observations,
                               dry_share)
    parts["permanence"] = {"score": s, "reason": why,
                           "value": (None if dry_share is None
                                     else round(1.0 - dry_share, 3))}
    s, why = _score_size(area_ha, intervention)
    parts["size"] = {"score": s, "reason": why, "value": area_ha}
    s, why = _score_obstruction(floating_share)
    parts["obstruction"] = {"score": s, "reason": why,
                            "value": (None if floating_share is None
                                      else round(floating_share, 4))}

    # Average over KNOWN components only, renormalising the weights. A missing
    # component must not drag a water body down - see the header.
    w = WEIGHTS[intervention]
    known = {k: v for k, v in parts.items() if v["score"] is not None}
    if not known:
        total = None
    else:
        wsum = sum(w[k] for k in known)
        total = sum(parts[k]["score"] * w[k] for k in known) / wsum

    cs, cwhy = _score_confidence(observation.get("reportable"),
                                 areas.get("assessed_ha"), area_ha)

    return {
        "water_body_id": wb.get("id"),
        "name": wb.get("name"),
        "intervention": intervention,
        "intervention_label": INTERVENTIONS[intervention]["label"],
        "score": None if total is None else round(total, 1),
        "components": parts,
        "weights": w,
        "coverage": {
            "components_known": len(known),
            "components_total": len(parts),
            "missing": sorted(k for k in parts if k not in known),
            "note": ("Scored on %d of %d criteria. Missing criteria are "
                     "excluded and the weights renormalised - a water body is "
                     "never penalised for not having been surveyed."
                     % (len(known), len(parts))),
        },
        "read_confidence": {"score": cs, "reason": cwhy},
        "band": _band(total),
    }


def _band(total):
    if total is None:
        return "unassessed"
    if total >= 75:
        return "high"
    if total >= 55:
        return "moderate"
    if total >= 35:
        return "low"
    return "poor"


def rank(scores):
    """Order water bodies, unassessed ones last rather than lowest."""
    assessed = [s for s in scores if s.get("score") is not None]
    rest = [s for s in scores if s.get("score") is None]
    assessed.sort(key=lambda s: -s["score"])
    for i, s in enumerate(assessed, 1):
        s["rank"] = i
    for s in rest:
        s["rank"] = None
    return assessed + rest
