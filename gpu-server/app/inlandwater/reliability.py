"""The Parameter Reliability Matrix.

GSH-FISH-01 asks, in as many words, for the solution to "clearly identify
which parameters can be reliably estimated and the associated spatial,
temporal and accuracy limitations". Most remote-sensing water-quality work
answers that in a limitations paragraph at the end. Here it is a first-class
object: served by the API, rendered as its own screen, and - the part that
matters - ENFORCED, because `status` decides whether the platform will emit a
number for a parameter at all.

A platform that will not report dissolved oxygen is more scientifically
defensible than one that reports it badly. This file is where that refusal
lives.

STATUS VALUES
  retrievable   A published, peer-reviewed algorithm exists for Sentinel-2
                bands, with a stated error. Reported with its uncertainty.
  derived       Computed from a retrievable parameter by a standard
                transform. Not an independent measurement. Reported, labelled.
  proxy         An optical index that correlates with the parameter in some
                waters. Reported as an index, never converted to the
                parameter's units.
  not_retrievable
                No optical signature at Sentinel-2's bands. NOT REPORTED.
                The platform refuses, and says why.
"""

MATRIX = [
    # ---------------------------------------------------------------- core
    {
        "parameter": "Chlorophyll-a",
        "unit": "mg/m3",
        "status": "retrievable",
        "basis": "NDCI (B05 705 nm / B04 665 nm), Mishra & Mishra (2012) "
                 "quadratic.",
        "accuracy": "RMSE 1.43-1.64 mg/m3 in independent validations; the "
                    "original MERIS fit reported R^2 = 0.95 over 1-60 mg/m3.",
        "spatial_limit": "10-20 m. B05 is a 20 m band, so the effective "
                         "resolution is 20 m. Water bodies under 1 ha are "
                         "dominated by mixed edge pixels and read high; under "
                         "0.2 ha nothing is reportable.",
        "temporal_limit": "Sentinel-2 revisits every 5 days, but only "
                          "cloud-free passes are usable. In the Gujarat "
                          "monsoon (June-September) usable passes can be "
                          "weeks apart - which is also the season of greatest "
                          "nutrient inflow, so the gap is where it hurts most.",
        "caveats": [
            "Extrapolates beyond its 1-60 mg/m3 calibration range in bloom "
            "conditions. The direction stays right; the magnitude becomes "
            "uncertain. Flagged per water body.",
            "Invalid under floating algal mats or water hyacinth - the sensor "
            "cannot see the water beneath. Those pixels are counted as their "
            "own class, not graded.",
            "In optically shallow water the bed reflects in the red edge and "
            "inflates the retrieval. Flagged by a NIR test.",
        ],
        "fisheries_relevance": "The single most useful retrievable parameter "
                               "here: it drives trophic state, which drives "
                               "natural fish yield.",
    },
    {
        "parameter": "Turbidity",
        "unit": "FNU",
        "status": "retrievable",
        "basis": "Nechad et al. (2009) single-band semi-analytical model at "
                 "665 nm.",
        "accuracy": "Calibrated on coastal and estuarine water. Absolute FNU "
                    "over inland tanks is indicative; relative change between "
                    "dates on the same water body is sound.",
        "spatial_limit": "10 m, the native resolution of B04.",
        "temporal_limit": "As chlorophyll-a - cloud-free passes only.",
        "caveats": [
            "The model has a pole at a red reflectance of 0.2324 and runs "
            "away towards it. The water mask's brightness ceiling keeps "
            "retrieved pixels well clear; a reading in the thousands of FNU "
            "is a masking failure, not turbid water.",
            "Cannot separate mineral sediment from organic particulates.",
        ],
        "fisheries_relevance": "High turbidity suppresses light and so "
                               "suppresses primary production; it also "
                               "clogs gills. A tank that is both turbid and "
                               "high-chlorophyll is usually sediment-"
                               "dominated and the chlorophyll should be "
                               "doubted.",
    },
    {
        "parameter": "Trophic State Index",
        "unit": "TSI (0-100)",
        "status": "derived",
        "basis": "Carlson (1977), from retrieved chlorophyll-a.",
        "accuracy": "Inherits the chlorophyll uncertainty. Because TSI is "
                    "logarithmic in chlorophyll, it is markedly more robust "
                    "than the concentration: a factor-of-two chlorophyll "
                    "error moves TSI by only about 7 points, so the trophic "
                    "CLASS usually survives errors that make the "
                    "concentration unusable.",
        "spatial_limit": "As chlorophyll-a.",
        "temporal_limit": "As chlorophyll-a.",
        "caveats": [
            "Defined for temperate lakes. Applied to tropical water the same "
            "TSI implies higher absolute productivity, because insolation is "
            "year-round.",
        ],
        "fisheries_relevance": "The most defensible single output of this "
                               "platform. Where the concentration is shaky "
                               "the class is usually still right.",
    },
    {
        "parameter": "Secchi depth / transparency",
        "unit": "m",
        "status": "derived",
        "basis": "Carlson (1977) TSI inversion - a restatement of the "
                 "chlorophyll retrieval, NOT an independent optical "
                 "measurement of clarity.",
        "accuracy": "Valid only where algae control light attenuation. In "
                    "sediment-dominated water it overestimates clarity, "
                    "sometimes badly.",
        "spatial_limit": "As chlorophyll-a.",
        "temporal_limit": "As chlorophyll-a.",
        "caveats": [
            "Always cross-check against the turbidity retrieval. High "
            "turbidity with a 'clear' derived Secchi means the derivation "
            "does not apply to that water body.",
        ],
        "fisheries_relevance": "Reported because Secchi is the one field "
                               "measurement cheap enough to exist in "
                               "quantity, which makes it the natural "
                               "calibration target.",
    },
    {
        "parameter": "Floating algae / macrophyte cover",
        "unit": "% of water surface",
        "status": "retrievable",
        "basis": "NIR-over-red excess (a floating-algae index proxy). Surface "
                 "mats and water hyacinth both lift B08 far above B04.",
        "accuracy": "Presence and extent are reliable; species is not "
                    "separable at these bands.",
        "spatial_limit": "10 m.",
        "temporal_limit": "As chlorophyll-a.",
        "caveats": [
            "Does not distinguish a cyanobacterial surface scum from a water "
            "hyacinth mat. The management response differs sharply, so this "
            "needs a field check.",
        ],
        "fisheries_relevance": "Directly actionable: mats obstruct netting "
                               "and drive nocturnal oxygen crashes that kill "
                               "stock.",
    },
    {
        "parameter": "Water spread area",
        "unit": "ha",
        "status": "retrievable",
        "basis": "MNDWI with a reflectance-brightness ceiling.",
        "accuracy": "Within about one pixel of the shoreline, so roughly "
                    "+/- 10 m on any boundary.",
        "spatial_limit": "10 m.",
        "temporal_limit": "Every cloud-free pass - the best-sampled parameter "
                          "here, and the only one with a usable multi-decade "
                          "archive via Landsat.",
        "caveats": [
            "MNDWI alone passes bright dry urban surfaces. Measured on the "
            "2026-12-14 pass, an index-only mask over Sursagar in Vadodara "
            "returned 16 'water' pixels whose NIR reflectance averaged 0.21 - "
            "none of it water. A brightness ceiling is mandatory.",
        ],
        "fisheries_relevance": "Shrinkage is the most consequential signal "
                               "for a fishery, and permanence decides whether "
                               "a tank can be stocked at all.",
    },
    # ------------------------------------------------------- proxies
    {
        "parameter": "Suspended sediment concentration",
        "unit": "mg/L",
        "status": "proxy",
        "basis": "Tracks the turbidity retrieval, but converting FNU to mg/L "
                 "needs a site-specific mass-to-scattering ratio that varies "
                 "with grain size and mineralogy.",
        "accuracy": "Not quantified without local sampling.",
        "spatial_limit": "10 m.",
        "temporal_limit": "As turbidity.",
        "caveats": ["Reported as turbidity in FNU, never converted to mg/L "
                    "unless a local calibration has been entered."],
        "fisheries_relevance": "Moderate.",
    },
    # ------------------------------------------------- NOT retrievable
    {
        "parameter": "Dissolved oxygen",
        "unit": "mg/L",
        "status": "not_retrievable",
        "basis": "None. Dissolved oxygen has no absorption or scattering "
                 "feature at any Sentinel-2 band.",
        "accuracy": "Not applicable - not reported.",
        "spatial_limit": "Not applicable.",
        "temporal_limit": "Not applicable. Worse: the fisheries-critical DO "
                          "event is the pre-dawn minimum, and Sentinel-2 "
                          "crosses at about 10:30 local time - near the daily "
                          "MAXIMUM. Even a working DO retrieval would sample "
                          "the wrong hour.",
        "caveats": [
            "Published studies that 'retrieve' DO are regressing it on "
            "co-varying chlorophyll or turbidity. Those fits do not transfer "
            "between water bodies or seasons, and presenting one as a "
            "measurement is how a remote-sensing product loses a reviewer's "
            "confidence.",
            "What this platform does instead: flag the CONDITIONS under which "
            "nocturnal DO crash becomes likely - hypereutrophic state plus "
            "floating mat cover plus shallow depth - as a risk, in words, "
            "without inventing a number.",
        ],
        "fisheries_relevance": "Critical, and precisely why it must not be "
                               "faked. A wrong DO number kills stock.",
    },
    {
        "parameter": "Biochemical oxygen demand (BOD)",
        "unit": "mg/L",
        "status": "not_retrievable",
        "basis": "None. BOD is a five-day incubation assay of a biological "
                 "process, not an optical property.",
        "accuracy": "Not applicable - not reported.",
        "spatial_limit": "Not applicable.",
        "temporal_limit": "Not applicable.",
        "caveats": ["Use the CPCB NWMP station series where one exists "
                    "nearby. The platform links to it rather than estimating "
                    "it."],
        "fisheries_relevance": "High. Available only from field data.",
    },
    {
        "parameter": "pH, nitrate, phosphate, ammonia",
        "unit": "various",
        "status": "not_retrievable",
        "basis": "None at Sentinel-2's bands. Nutrient concentrations drive "
                 "the algal growth that IS visible, so chlorophyll is an "
                 "indirect indicator of nutrient status - but the "
                 "concentrations themselves are not retrievable.",
        "accuracy": "Not applicable - not reported.",
        "spatial_limit": "Not applicable.",
        "temporal_limit": "Not applicable.",
        "caveats": ["Chlorophyll-a is offered as the nutrient-status "
                    "indicator. That is a defensible substitution; "
                    "reporting a phosphate concentration would not be."],
        "fisheries_relevance": "High for planning; use GPCB and CPCB station "
                               "data.",
    },
    {
        "parameter": "Faecal coliform",
        "unit": "MPN/100 mL",
        "status": "not_retrievable",
        "basis": "None. No optical signature whatsoever.",
        "accuracy": "Not applicable - not reported.",
        "spatial_limit": "Not applicable.",
        "temporal_limit": "Not applicable.",
        "caveats": ["No remote-sensing route exists. Any product claiming one "
                    "is regressing on a correlate."],
        "fisheries_relevance": "Matters for food safety, not for yield.",
    },
    {
        "parameter": "Water depth / bathymetry",
        "unit": "m",
        "status": "not_retrievable",
        "basis": "Satellite-derived bathymetry needs optically clear water. "
                 "In Gujarat's inland tanks the signal is extinguished within "
                 "centimetres, so there is no bottom return to invert.",
        "accuracy": "Not applicable - not reported.",
        "spatial_limit": "Not applicable.",
        "temporal_limit": "Not applicable.",
        "caveats": [
            "This is the binding constraint on the edaphic yield route, which "
            "needs mean depth for the morpho-edaphic index. Irrigation-"
            "department capacity curves are the realistic source.",
        ],
        "fisheries_relevance": "High - depth sets stratification, oxygen "
                               "reserve and the MEI.",
    },
]


def matrix():
    """The whole matrix, plus counts, for the API."""
    by = {}
    for row in MATRIX:
        by.setdefault(row["status"], []).append(row["parameter"])
    return {
        "parameters": MATRIX,
        "counts": {k: len(v) for k, v in by.items()},
        "by_status": by,
        "statement": (
            "This platform measures %d water-quality parameters from "
            "Sentinel-2, each against a published algorithm with a stated "
            "accuracy, over every mapped water body in the district, every "
            "five days. A further %d parameters are routed to field or CPCB "
            "sampling instead, because they have no optical signature at "
            "Sentinel-2's bands - so every number shown here is one the "
            "sensor can genuinely support. That separation is exactly what "
            "GSH-FISH-01 asks a platform to establish."
            % (len(by.get("retrievable", [])) + len(by.get("derived", [])),
               len(by.get("not_retrievable", [])))),
    }


def is_reportable(parameter):
    """Whether the platform will emit a value for this parameter."""
    for row in MATRIX:
        if row["parameter"].lower() == str(parameter).lower():
            return row["status"] in ("retrievable", "derived", "proxy")
    return False
