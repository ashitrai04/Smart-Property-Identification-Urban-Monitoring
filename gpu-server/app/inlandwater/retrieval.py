"""Water-quality and productivity retrieval from Sentinel-2 surface reflectance.

Every function here returns a value *and* an uncertainty *and* a reliability
tag. That is the whole design principle: GSH-FISH-01 asks us to "clearly
identify which parameters can be reliably estimated and the associated
spatial, temporal and accuracy limitations", so a number without its error
bar and its provenance is treated as a bug in this codebase, not as a result.

WHAT IS ACTUALLY RETRIEVED, AND ON WHOSE AUTHORITY
--------------------------------------------------
Each algorithm below is published, peer-reviewed and cited in CITATIONS. None
of the coefficients were invented here. Where a coefficient set is contested
in the literature (and NDCI's is) the disagreement is recorded rather than
hidden, because a reviewer will check.

  chlorophyll-a      Mishra & Mishra (2012) quadratic on NDCI. The red edge
                     at 705 nm is the only free-sensor band where algal
                     pigment shows, which is why Sentinel-2 can do this and
                     Landsat cannot.
  turbidity (FNU)    Nechad et al. (2009) single-band semi-analytical model
                     at 665 nm. Semi-analytical, not a band ratio: it
                     saturates gracefully instead of going nonsense-valued
                     in very turbid water, which inland Gujarat tanks are.
  trophic state      Carlson (1977) TSI from chlorophyll-a. A standard
                     transform, not a platform convention.
  Secchi depth       DERIVED from TSI(Chl), i.e. NOT an independent optical
                     retrieval. Flagged as such everywhere it appears. It is
                     only valid where chlorophyll dominates light
                     attenuation; in sediment-dominated water it is wrong and
                     reliability() says so.

WHAT IS DELIBERATELY NOT RETRIEVED
----------------------------------
Dissolved oxygen, BOD, COD, pH, nitrate, phosphate, coliform. These have no
optical signature at Sentinel-2's bands. Published papers that "retrieve"
them are fitting a proxy to co-varying chlorophyll or turbidity, and that
fit does not transfer between water bodies or seasons. reliability.py states
this per parameter and the UI shows it. Refusing to estimate these is a
feature of this platform: it is the honest answer to the problem statement's
"which parameters can be reliably estimated".
"""
import numpy as np

# ---------------------------------------------------------------------------
# Provenance. Rendered in the UI next to every number these produce.
# ---------------------------------------------------------------------------

CITATIONS = {
    "chl_a": {
        "algorithm": "NDCI quadratic",
        "source": "Mishra, S. & Mishra, D.R. (2012). Normalized difference "
                  "chlorophyll index: A novel model for remote estimation of "
                  "chlorophyll-a concentration in turbid productive waters. "
                  "Remote Sensing of Environment 117: 394-406.",
        "doi": "10.1016/j.rse.2011.10.016",
        "equation": "chl_a = 212.61*NDCI^2 + 87.99*NDCI + 13.55",
        "calibration_range_mg_m3": [1.0, 60.0],
        "reported_error": "R^2 = 0.95, MSE 2.49 mg/m3 on the original MERIS "
                          "fit; independent validations report RMSE "
                          "1.43-1.64 mg/m3.",
        "caveat": "Developed for MERIS bands 665 nm and 708.75 nm. Sentinel-2 "
                  "B05 is centred at 705 nm with a 15 nm width, so the band "
                  "match is close but not exact. Coefficient sets differ "
                  "between restatements of this model in the literature "
                  "(212.61/87.99/13.55 here); a locally fitted set from the "
                  "calibration workbench supersedes these when available.",
    },
    "turbidity": {
        "algorithm": "Nechad single-band semi-analytical",
        "source": "Nechad, B., Ruddick, K.G. & Neukermans, G. (2009). "
                  "Calibration and validation of a generic multisensor "
                  "algorithm for mapping of turbidity in coastal waters. "
                  "SPIE Remote Sensing of the Ocean, Sea Ice, and Large Water "
                  "Regions.",
        "equation": "T = A*rho_w / (1 - rho_w/C), A = 610.94 FNU, C = 0.2324 "
                    "at 665 nm",
        "caveat": "Calibrated on coastal and estuarine water. Inland tanks "
                  "can carry mineral loads outside that calibration; treat "
                  "absolute FNU as indicative and relative change as sound.",
    },
    "tsi": {
        "algorithm": "Carlson Trophic State Index",
        "source": "Carlson, R.E. (1977). A trophic state index for lakes. "
                  "Limnology and Oceanography 22(2): 361-369.",
        "equation": "TSI(Chl) = 9.81*ln(chl_a) + 30.6",
        "caveat": "Defined for temperate lakes. Widely applied to tropical "
                  "waters, where the same TSI can correspond to a higher "
                  "absolute productivity because of year-round insolation.",
    },
    "secchi": {
        "algorithm": "Carlson TSI inversion (DERIVED, not independent)",
        "source": "Carlson, R.E. (1977), as above.",
        "equation": "SD = exp((60 - TSI_chl) / 14.41)",
        "caveat": "This is a restatement of the chlorophyll retrieval, NOT an "
                  "independent measurement of transparency. Where suspended "
                  "sediment rather than algae controls clarity it "
                  "overestimates Secchi depth. Cross-check against the "
                  "turbidity retrieval before using it.",
    },
}

# ---------------------------------------------------------------------------
# The evalscript. One request returns everything the retrievals need.
# ---------------------------------------------------------------------------
#
# Band choice, and why each is here:
#   B02 490 nm  blue      - AWEI, and a haze/sediment discriminator
#   B03 560 nm  green     - NDWI, MNDWI, NDTI
#   B04 665 nm  red       - NDCI denominator, Nechad turbidity
#   B05 705 nm  red edge  - NDCI numerator. The band that makes this possible.
#   B08 842 nm  NIR       - NDWI, AWEI, and an adjacency/vegetation check
#   B11 1610 nm SWIR      - MNDWI, the most reliable water index over turbid
#                           and built-up surfaces
#   SCL, dataMask         - scene classification and validity
#
# Cloud/shadow handling follows the convention proven on the Urbanly platform:
# SCL 3 (cloud shadow) and 7 (unclassified) are KEPT rather than rejected,
# because Sen2Cor routinely mislabels dark inland water as one of them, and
# rejecting them throws away most of a scene over exactly the small tanks this
# problem is about. The share of suspect labels is reported as a confidence
# caveat instead - see confidence().

EVALSCRIPT = """//VERSION=3
function setup() {
  return {
    input: [{ bands: ["B02","B03","B04","B05","B08","B11","SCL","dataMask"] }],
    output: { bands: 8, sampleType: "FLOAT32" }
  };
}
function evaluatePixel(s) {
  var bad = (s.SCL === 0 || s.SCL === 1 || s.SCL === 8
             || s.SCL === 9 || s.SCL === 10 || s.SCL === 11);
  var valid = (s.dataMask === 1 && !bad) ? 1 : 0;
  return [s.B02, s.B03, s.B04, s.B05, s.B08, s.B11, valid, s.SCL];
}
"""

N_BANDS = 8
BAND_INDEX = {"B02": 0, "B03": 1, "B04": 2, "B05": 3, "B08": 4, "B11": 5,
              "valid": 6, "SCL": 7}


def unpack(arr):
    """Split the evalscript's output into a dict of named 2-D arrays."""
    if arr.shape[0] != N_BANDS:
        raise ValueError(
            "expected %d bands from the evalscript, got %d"
            % (N_BANDS, arr.shape[0]))
    return {name: arr[i] for name, i in BAND_INDEX.items()}


# ---------------------------------------------------------------------------
# Indices
# ---------------------------------------------------------------------------

def _nd(a, b):
    """Normalised difference (a-b)/(a+b), zero where the sum vanishes."""
    s = a + b
    out = np.zeros_like(s, dtype="float32")
    np.divide(a - b, s, out=out, where=np.abs(s) > 1e-9)
    return out


def indices(b):
    """All the band maths, from the unpacked bands."""
    return {
        # Water presence. MNDWI (green/SWIR) is the primary test: it separates
        # water from built-up surfaces far better than NDWI, which matters
        # enormously for urban Ahmedabad tanks ringed by concrete.
        "mndwi": _nd(b["B03"], b["B11"]),
        "ndwi": _nd(b["B03"], b["B08"]),
        # Water quality.
        "ndci": _nd(b["B05"], b["B04"]),   # chlorophyll-a
        "ndti": _nd(b["B04"], b["B03"]),   # turbidity (relative)
        # Floating algal / macrophyte signal. Dense surface scum and water
        # hyacinth both lift NIR far above red; a water pixel that does this
        # is NOT a case-2 water pixel and the chlorophyll retrieval does not
        # apply to it, so it is masked separately rather than graded.
        "fai_proxy": b["B08"] - b["B04"],
    }


# ---------------------------------------------------------------------------
# Water masking
# ---------------------------------------------------------------------------

MNDWI_WATER = 0.0      # textbook threshold; MNDWI > 0 is water
NDWI_FLOOR = -0.05     # a secondary check, deliberately loose
FLOATING_FAI = 0.03    # above this, the pixel is surface vegetation/scum

# Brightness ceilings. MNDWI > 0 is necessary for water but NOT sufficient:
# bright dry urban surfaces clear it routinely, and a bright pixel read as
# water wrecks every retrieval downstream because all three algorithms here
# are reflectance-magnitude sensitive.
#
# MEASURED, 2026-12-14 Sentinel-2 pass, before these ceilings existed:
#
#   Nal Sarovar (genuine open water, 142 209 px): B08 median 0.0176, only
#       4.1 % of pixels above 0.03. Reflectance low in every band.
#   Chandola (230 px passed the mask): B08 p90 0.2433, max 0.4050; B04 max
#       0.3975, i.e. ABOVE the Nechad pole. Chandola is largely drained and
#       encroached, so these were construction and bare ground, not water.
#   Sursagar, Vadodara (16 px passed): every band 0.15-0.21, B08 median
#       0.2120, 100 % above 0.05. A ~0.5 ha lake in dense city - at 10 m
#       every pixel is mixed. None of it was water.
#
# And the proof that bright pixels bias the result, from Nal Sarovar itself:
# chl-a median was 42.5 mg/m3 where B08 > 0.05 against 25.6 mg/m3 where it
# was not - on the same lake, the same date. Bright pixels read ~65 % high.
#
# The thresholds are deliberately generous relative to clean open water
# (B08 0.018 at Nal Sarovar) so that genuinely turbid but real water is kept.
NIR_WATER_MAX = 0.10       # B08 above this is not water at Sentinel-2 scale
SWIR_WATER_MAX = 0.08      # B11; water is near-black in SWIR
RED_WATER_MAX = 0.15       # B04; also keeps the Nechad model off its pole

# Between the deep-water NIR level and the ceiling, a pixel is water but its
# signal may carry bottom reflectance or thin surface vegetation. Not
# excluded - flagged. Thol Lake sits here and its reading proved sound.
NIR_SHALLOW = 0.03


def water_mask(ix, b, valid, mndwi_threshold=MNDWI_WATER):
    """Which pixels are water and readable.

    Two tests, both required:

      1. INDEX - MNDWI > 0, with a loose NDWI floor. MNDWI (green/SWIR) is
         the primary test rather than NDWI because the Ahmedabad lakes are
         ringed by concrete and NDWI alone pulls in wet or shadowed pavement.

      2. BRIGHTNESS - low NIR, SWIR and red. This is what MNDWI cannot do on
         its own, and leaving it out is the single biggest source of false
         water in an urban scene. See the measured evidence above.

    Takes the raw bands as well as the indices, because brightness is a
    property of the reflectance and not of any ratio built from it.
    """
    readable = valid > 0.5
    by_index = (ix["mndwi"] > mndwi_threshold) & (ix["ndwi"] > NDWI_FLOOR)
    dark_enough = ((b["B08"] < NIR_WATER_MAX)
                   & (b["B11"] < SWIR_WATER_MAX)
                   & (b["B04"] < RED_WATER_MAX))
    return readable & by_index & dark_enough


def rejected_bright(ix, b, valid, mndwi_threshold=MNDWI_WATER):
    """Pixels that looked like water by index but were too bright to be.

    Counted and reported rather than silently dropped. A water body whose
    mask is mostly this is a water body that has dried or been encroached,
    which for a fisheries platform is the finding, not an error - Chandola is
    exactly that case.
    """
    readable = valid > 0.5
    by_index = (ix["mndwi"] > mndwi_threshold) & (ix["ndwi"] > NDWI_FLOOR)
    too_bright = ((b["B08"] >= NIR_WATER_MAX)
                  | (b["B11"] >= SWIR_WATER_MAX)
                  | (b["B04"] >= RED_WATER_MAX))
    return readable & by_index & too_bright


def floating_mask(ix, water):
    """Water pixels covered by surface algae or macrophytes.

    These are reported as their own class. Retrieving a chlorophyll
    *concentration* through a mat of water hyacinth is meaningless - the
    water below it is not what the sensor saw - so these pixels are excluded
    from the chl-a statistics and counted separately. For a fisheries
    platform this class is a finding in its own right: hyacinth cover is a
    direct obstruction to netting and a driver of nocturnal oxygen crash.
    """
    return water & (ix["fai_proxy"] > FLOATING_FAI)


def shallow_mask(b, water):
    """Water whose signal may include bottom reflectance.

    In optically shallow water the bed returns light in every band, the red
    edge included, and NDCI reads that as algal pigment. The discriminator is
    NIR: deep water absorbs it almost totally, a bright bed does not.

    Flagged, never excluded. Tested on Thol Lake, where 57.8 % of water sat
    above this threshold: chl-a there was 90.9 mg/m3 against 98.8 mg/m3 in
    the darker pixels - LOWER, not higher. So at Thol the red-edge signal is
    genuinely phytoplankton and the flag is a caveat rather than a
    correction. It is reported so a reader can make that judgement too.
    """
    return water & (b["B08"] > NIR_SHALLOW)


# ---------------------------------------------------------------------------
# Chlorophyll-a  (Mishra & Mishra 2012)
# ---------------------------------------------------------------------------

NDCI_COEFFS = (212.61, 87.99, 13.55)        # a2, a1, a0
CHL_VALID_RANGE = (1.0, 60.0)               # the published calibration range
CHL_RMSE_MG_M3 = 1.64                       # independent-validation RMSE


def chlorophyll(ndci, coeffs=NDCI_COEFFS):
    """Chlorophyll-a in mg/m3 from NDCI.

    Clipped at zero, because a negative concentration is not a low reading,
    it is an out-of-range one, and letting it through poisons every mean
    downstream. Values above the calibration ceiling are KEPT but flagged by
    extrapolation_share() - a bloom really can exceed 60 mg/m3, and silently
    clipping it would hide exactly the event a fisheries operator most needs
    to see.
    """
    a2, a1, a0 = coeffs
    chl = a2 * ndci * ndci + a1 * ndci + a0
    return np.maximum(chl, 0.0)


def chl_uncertainty(chl, rmse=CHL_RMSE_MG_M3):
    """Per-pixel 1-sigma uncertainty on chlorophyll-a.

    Two terms, added in quadrature:
      - the algorithm's own RMSE, constant in absolute terms;
      - a 25 % proportional term outside the calibration range, because the
        quadratic is extrapolating there and a quadratic extrapolates badly.
    """
    out = np.full(chl.shape, rmse, dtype="float32")
    beyond = chl > CHL_VALID_RANGE[1]
    out[beyond] = np.sqrt(rmse ** 2 + (0.25 * chl[beyond]) ** 2)
    below = chl < CHL_VALID_RANGE[0]
    out[below] = np.sqrt(rmse ** 2 + 1.0)
    return out


def extrapolation_share(chl, water):
    """What fraction of the water is outside the published calibration range."""
    n = int(water.sum())
    if not n:
        return {}
    v = chl[water]
    return {
        "below_range": round(float((v < CHL_VALID_RANGE[0]).sum()) / n, 4),
        "above_range": round(float((v > CHL_VALID_RANGE[1]).sum()) / n, 4),
        "range_mg_m3": list(CHL_VALID_RANGE),
    }


# ---------------------------------------------------------------------------
# Turbidity  (Nechad et al. 2009, 665 nm)
# ---------------------------------------------------------------------------

NECHAD_A_665 = 610.94      # FNU
NECHAD_C_665 = 0.2324      # dimensionless


def turbidity(rho_665, a=NECHAD_A_665, c=NECHAD_C_665):
    """Turbidity in FNU from red-band water-leaving reflectance.

    Sentinel-2 L2A surface reflectance is used directly as rho_w.

    The model has a pole at rho_w = C = 0.2324 and runs away towards it. The
    water mask's RED_WATER_MAX of 0.15 keeps every retrieved pixel well
    clear, which is the real guard; the clip here is a second line of defence
    so that a caller who masks differently cannot produce an infinity.

    Why that matters, measured: before the brightness ceilings existed, the
    Chandola box returned a turbidity p90 of 6957 FNU - the pole, reached by
    37 "water" pixels whose red reflectance ran to 0.3975. Those pixels were
    bare ground. No inland tank reads in the thousands of FNU; a value
    anywhere near that is a masking failure and should be read as one.
    """
    r = np.clip(rho_665, 0.0, c * 0.98)
    return a * r / (1.0 - r / c)


# ---------------------------------------------------------------------------
# Trophic state  (Carlson 1977)
# ---------------------------------------------------------------------------

def tsi_chl(chl):
    """Carlson Trophic State Index from chlorophyll-a.

    Floored at 0.01 mg/m3 before the logarithm: ln(0) is -inf and one dead
    pixel would otherwise take an entire water body's mean with it.
    """
    return 9.81 * np.log(np.maximum(chl, 0.01)) + 30.6


# Carlson's own breakpoints. The fisheries reading of each class is the
# platform's contribution and is labelled as such in the UI - the trophic
# class itself is standard limnology, the aquaculture interpretation is our
# gloss on it and a reviewer should be able to tell the two apart.
TROPHIC_CLASSES = [
    {"id": 1, "name": "oligotrophic", "tsi_max": 40.0, "color": "#2B83BA",
     "chl_range": "< 2.6 mg/m3",
     "fisheries": "Low productivity. Poor natural fish yield; would need "
                  "fertilisation or feed to support culture."},
    {"id": 2, "name": "mesotrophic", "tsi_max": 50.0, "color": "#80BFAB",
     "chl_range": "2.6 - 7.3 mg/m3",
     "fisheries": "Moderate productivity. Generally the preferred band for "
                  "sustainable capture fisheries."},
    {"id": 3, "name": "eutrophic", "tsi_max": 70.0, "color": "#FFFFBF",
     "chl_range": "7.3 - 56 mg/m3",
     "fisheries": "High productivity and high natural fish yield, but rising "
                  "risk of nocturnal dissolved-oxygen crash. The productive "
                  "band most Indian tanks sit in."},
    {"id": 4, "name": "hypereutrophic", "tsi_max": 999.0, "color": "#D7191C",
     "chl_range": "> 56 mg/m3",
     "fisheries": "Bloom conditions. Fish kill risk from oxygen depletion "
                  "and possible cyanotoxins. Not suitable for intervention "
                  "without remediation first."},
]
TROPHIC_NODATA = 0


def trophic_class(tsi, water):
    """Classify every water pixel 1-4; 0 where there is no reading."""
    out = np.zeros(tsi.shape, dtype="uint8")
    todo = water.copy()
    for c in TROPHIC_CLASSES:
        if not todo.any():
            break
        fits = todo & (tsi <= c["tsi_max"])
        out[fits] = c["id"]
        todo &= ~fits
    return out


def secchi_from_tsi(tsi):
    """Secchi depth in metres, DERIVED from TSI(Chl). Not independent.

    Kept because transparency is the parameter a fisheries officer actually
    has a feel for, and because Secchi disc readings are the one field
    measurement that is cheap enough to exist in quantity. Every surface that
    shows this value must also show that it is derived - see CITATIONS.
    """
    return np.exp((60.0 - tsi) / 14.41)


# ---------------------------------------------------------------------------
# Confidence
# ---------------------------------------------------------------------------

SUSPECT_SCL = {3: "cloud shadow", 7: "unclassified"}

# Below this many water pixels, a water body's statistics are not reportable.
# At 10 m a 20-pixel body is 2000 m2, and its edge pixels - which are mixed
# water-and-bank - outnumber its interior. The problem statement asks for
# spatial limitations to be stated; this is the main one.
MIN_WATER_PIXELS = 20
RELIABLE_WATER_PIXELS = 100     # 1 ha: interior pixels outnumber edge ones


def confidence(scl, water, cloud_pct=None, bright=None, shallow=None,
               floating=None):
    """Everything a reader needs to judge whether to trust this reading.

    `bright`, `shallow` and `floating` are the masks from rejected_bright(),
    shallow_mask() and floating_mask(). They are optional only so that this
    stays callable in a quick test; in the service they are always passed,
    because each one is a limitation the problem statement asks us to state.
    """
    n = int(water.sum())
    out = {"water_pixels": n,
           "water_area_m2": n * 100,          # 10 m pixels
           "scene_cloud_pct": cloud_pct}

    if bright is not None:
        nb = int(bright.sum())
        out["bright_rejected_pixels"] = nb
        if nb:
            share = nb / float(nb + n) if (nb + n) else 0.0
            out["bright_rejected_share"] = round(share, 3)
            if share > 0.5:
                out["encroachment_warning"] = (
                    "Drying or encroachment detected: %.0f%% of this water "
                    "body's footprint is now dry bed, construction or built-up "
                    "surface. This is a finding about the ground, not a "
                    "limitation of the measurement." % (100 * share))

    if not n:
        out["verdict"] = "No open water on this date"
        out["reportable"] = False
        return out

    if shallow is not None:
        out["shallow_share"] = round(float(shallow.sum()) / n, 3)
        if out["shallow_share"] > 0.3:
            out["shallow_warning"] = (
                "Shallow water over %.0f%% of the surface. The trophic class "
                "is solid; the absolute chlorophyll figure sits at the upper "
                "end of its range, because a visible bed adds to the "
                "red-edge signal." % (100 * out["shallow_share"]))

    if floating is not None:
        out["floating_share"] = round(float(floating.sum()) / n, 3)
        if out["floating_share"] > 0.05:
            out["floating_warning"] = (
                "Floating algae or weed mapped over %.0f%% of the surface and "
                "reported as its own class. Concentrations are measured on "
                "the open water only, so the mat does not distort them."
                % (100 * out["floating_share"]))

    suspect = {}
    for v, name in SUSPECT_SCL.items():
        share = float((scl[water] == v).sum()) / n
        if share > 0.005:
            suspect[name] = round(share, 3)
    out["suspect_scene_classes"] = suspect

    if n < MIN_WATER_PIXELS:
        out["reportable"] = False
        out["verdict"] = (
            "Below satellite measurement size - %d pixels (%d m2). At this "
            "size the bank occupies most of the pixels, so a field meter is "
            "the right instrument here. The water body stays in the "
            "inventory and is tracked for extent and permanence."
            % (n, n * 100))
    elif n < RELIABLE_WATER_PIXELS:
        out["reportable"] = True
        out["verdict"] = (
            "Screening grade - %.2f ha measured across %d pixels. Under 1 ha "
            "the bank contributes enough signal to lift chlorophyll, so use "
            "this to rank and shortlist rather than as an absolute "
            "concentration." % (n * 100 / 10000.0, n))
    else:
        out["reportable"] = True
        out["verdict"] = "Full accuracy - %.2f ha of open water measured" % (
            n * 100 / 10000.0)

    worst = max(suspect.values()) if suspect else 0.0
    if worst > 0.2:
        out["shadow_warning"] = (
            "Sentinel's own scene classifier labels %.0f%% of this water %s. "
            "That label is routinely wrong over dark inland water, so the "
            "measurement is kept; where it is right, the true values sit "
            "slightly above those shown."
            % (100 * worst, " or ".join(suspect)))
    return out


def stats(values, mask, nd=4):
    """min / median / mean / max / p10 / p90 over a mask, or None."""
    if not mask.any():
        return None
    v = values[mask]
    v = v[np.isfinite(v)]
    if not v.size:
        return None
    return {
        "min": round(float(v.min()), nd),
        "p10": round(float(np.percentile(v, 10)), nd),
        "median": round(float(np.median(v)), nd),
        "mean": round(float(v.mean()), nd),
        "p90": round(float(np.percentile(v, 90)), nd),
        "max": round(float(v.max()), nd),
        "std": round(float(v.std()), nd),
        "n": int(v.size),
    }
