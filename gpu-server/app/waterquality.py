"""Water quality over detected water, from Sentinel-2.

What this is, stated plainly because the name invites more than it delivers:
these are **optical indicators**, not a laboratory water quality index. They
are computed from surface reflectance and they track how turbid and how
green the water looks. They do not measure dissolved oxygen, coliform,
pH or heavy metals, and nothing here should be reported as if they did.

Three indices, each standard and each with a published basis:

  NDTI  (B04 - B03) / (B04 + B03)   turbidity. Suspended sediment reddens
                                    water; clear water stays green-dominant.
  NDCI  (B05 - B04) / (B05 + B04)   chlorophyll-a. The red edge at 705 nm is
                                    where algal pigment shows, which is why
                                    this needs Sentinel-2 rather than a
                                    sensor without that band.
  NDWI  (B03 - B08) / (B03 + B08)   water presence, used here only to reject
                                    pixels that are not water.

The reported grade combines turbidity and chlorophyll into five bands. That
combination is a convention of this platform, not a standard - it is
documented in GRADES below so a reader can see exactly what produced a
colour, and it is deliberately coarse, because the underlying indices do not
support finer discrimination from 10 m optical data.

Resolution: B03, B04 and B08 are 10 m; B05 is 20 m and is resampled by the
service. Scenes are Level-2A surface reflectance, so the indices are
comparable between dates - which is the whole point of offering a date
picker rather than one fixed scene.
"""
import numpy as np

# The evalscript. Emits five float32 bands: the three indices, a validity
# flag, and the scene classification value kept for diagnosis.
#
# Cloud, shadow, snow and saturated pixels are marked invalid here rather
# than filtered later, because the caller cannot tell a genuinely dark,
# turbid pond from a cloud shadow once the bands are gone.
EVALSCRIPT = """//VERSION=3
function setup() {
  return {
    input: [{ bands: ["B03", "B04", "B05", "B08", "SCL", "dataMask"] }],
    output: { bands: 5, sampleType: "FLOAT32" }
  };
}
function nd(a, b) {
  var s = a + b;
  return s === 0 ? 0 : (a - b) / s;
}
function evaluatePixel(s) {
  var ndti = nd(s.B04, s.B03);
  var ndci = nd(s.B05, s.B04);
  var ndwi = nd(s.B03, s.B08);
  // SCL rejection, and what is deliberately NOT rejected.
  //
  // Out: 0 nodata, 1 saturated, 8/9 cloud, 10 cirrus, 11 snow. A reading
  // through cloud is not a reading of the water.
  //
  // KEPT: 3 (cloud shadow) and 7 (unclassified), because Sen2Cor routinely
  // labels dark inland water as one of them. Measured over one Ongole tank
  // on three dates, with NDWI steady at 0.42-0.63 throughout - unmistakably
  // water every time - the same pixels came back 6 (water), then 7, then 3.
  // Rejecting 3 threw away 96 % of that scene and graded nothing at all,
  // which is how this was found. Shadow is reported as a confidence caveat
  // instead, because it does bias the indices low and a silent false
  // "clear" is the worst outcome here.
  var bad = (s.SCL === 0 || s.SCL === 1 || s.SCL === 8
             || s.SCL === 9 || s.SCL === 10 || s.SCL === 11);
  var valid = (s.dataMask === 1 && !bad) ? 1 : 0;
  return [ndti, ndci, ndwi, valid, s.SCL];
}
"""

N_BANDS = 5

# NDWI above this is treated as water when no detected-water mask is given.
# 0.0 is the textbook line; 0.05 is used here because at 10 m a shoreline
# pixel is part land and sits just above zero, and a fringe of half-land
# pixels is what makes an index map look noisy at the edges.
NDWI_WATER = 0.05

# The five grades, in order. `ndti_max` is the upper turbidity bound for the
# grade and `ndci_max` the upper chlorophyll bound; a pixel takes the first
# grade whose BOTH bounds it satisfies, so the worse of the two indicators
# decides - which is the conservative reading and the right one for a
# screening tool.
#
# The thresholds are the commonly used breakpoints for these two indices on
# inland water. They are not calibrated against samples from these tanks;
# calibrating them would need field measurements on a date with an overpass,
# which is the obvious next step and is not something imagery can supply.
GRADES = [
    {"id": 1, "name": "clear",     "ndti_max": -0.10, "ndci_max": -0.05,
     "color": "#2B83BA",
     "note": "low turbidity, little algal signal"},
    {"id": 2, "name": "slight",    "ndti_max": 0.00,  "ndci_max": 0.00,
     "color": "#80BFAB",
     "note": "some suspended matter or early algal growth"},
    {"id": 3, "name": "moderate",  "ndti_max": 0.10,  "ndci_max": 0.05,
     "color": "#FFFFBF",
     "note": "visibly turbid or greening"},
    {"id": 4, "name": "poor",      "ndti_max": 0.20,  "ndci_max": 0.12,
     "color": "#FDAE61",
     "note": "heavy sediment or a strong algal signal"},
    {"id": 5, "name": "very poor", "ndti_max": 9.99,  "ndci_max": 9.99,
     "color": "#D7191C",
     "note": "very high turbidity or a bloom-level chlorophyll signal"},
]
NODATA = 0          # not water, or no usable reading

# Water the land-cover model found on the imagery that Sentinel-2 cannot read:
# a pond smaller than a 10 m pixel (100 m2) is mostly roof and road in that
# pixel, so it fails the water check and gets no grade. Drawn grey rather than
# left blank, so the map shows where the water is and the key says why it has
# no grade. Never counted as a grade.
UNGRADED = {"id": 6, "name": "not graded", "color": "#9CA3AF",
            "note": "water found on the imagery, but too small or obscured for "
                    "Sentinel-2's 10 m pixels to grade"}
NODATA_COLOR = "#00000000"


def grade(ndti, ndci, water):
    """Grade every water pixel 1-5; 0 where there is no reading.

    Vectorised and written worst-grade-last so a pixel ends on the first
    grade that accepts it, matching the documented rule above.
    """
    out = np.zeros(ndti.shape, dtype=np.uint8)
    todo = water.copy()
    for g in GRADES:
        if not todo.any():
            break
        fits = todo & (ndti <= g["ndti_max"]) & (ndci <= g["ndci_max"])
        out[fits] = g["id"]
        todo &= ~fits
    # Anything still unassigned exceeded every bound, which only the last
    # grade's 9.99 could fail - a NaN. Treat it as no reading, not as bad
    # water: a NaN is an absence of evidence.
    return out


def water_mask(ndwi, valid, detected=None):
    """Which pixels are water AND readable.

    `detected` is the platform's own water layer rasterised onto this grid,
    when the caller has run detection first. Where it is given it is the
    authority on WHERE the water is - it comes from the land-cover model at
    the imagery's own resolution, which is far finer than 10 m - and NDWI is
    used only to drop pixels inside it that are plainly not water on this
    date, such as a tank that has since dried.
    """
    readable = valid > 0.5
    if detected is None:
        return readable & (ndwi > NDWI_WATER)
    return readable & detected & (ndwi > NDWI_WATER - 0.10)


def summarise(graded, px_area_m2):
    """Area by grade, for the panel and the legend."""
    out = []
    total = float((graded > 0).sum()) * px_area_m2
    for g in GRADES:
        n = int((graded == g["id"]).sum())
        if not n:
            continue
        a = n * px_area_m2
        out.append({"id": g["id"], "name": g["name"], "color": g["color"],
                    "note": g["note"], "pixels": n,
                    "area_m2": round(a, 1),
                    "share": round(a / total, 4) if total else 0.0})
    return {"classes": out, "water_area_m2": round(total, 1)}


def legend(stats=None):
    """The key, in the raster's own colours.

    Every grade is listed whether or not it occurs, so the scale reads as a
    scale; the share is filled in where this run saw it.
    """
    seen = {}
    for c in ((stats or {}).get("quality") or {}).get("classes") or []:
        seen[c["id"]] = c
    rows = []
    for g in GRADES:
        s = seen.get(g["id"])
        rows.append({
            "id": g["id"], "name": g["name"], "color": g["color"],
            "note": g["note"],
            "area_m2": (s or {}).get("area_m2", 0.0),
            "share": (s or {}).get("share", 0.0),
        })
    un = float((stats or {}).get("unreadable_water_m2") or 0.0)
    if un > 0:
        rows.append({"id": UNGRADED["id"], "name": UNGRADED["name"],
                     "color": UNGRADED["color"], "note": UNGRADED["note"],
                     "area_m2": round(un, 1), "share": 0.0})
    return rows


def colormap():
    """id -> RGBA, for writing the class raster's colour table."""
    cm = {NODATA: (0, 0, 0, 0)}
    for g in GRADES + [UNGRADED]:
        h = g["color"].lstrip("#")
        cm[g["id"]] = (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), 255)
    return cm


# SCL values that mean the reading is usable but less trustworthy. Shadow
# darkens water, which pushes both indices down and reads as cleaner water
# than there is - the one direction of error worth announcing.
SUSPECT_SCL = {3: "cloud shadow", 7: "unclassified"}


def confidence(scl, water):
    """How much of the graded water carried a doubtful scene class."""
    import numpy as np
    n = int(water.sum())
    if not n:
        return {}
    out = {}
    for v, name in SUSPECT_SCL.items():
        share = float((scl[water] == v).sum()) / n
        if share > 0.005:
            out[name] = round(share, 3)
    if out:
        worst = max(out.values())
        out["note"] = (
            "Sentinel's own scene classification calls %s of the graded water "
            "%s. Over dark inland water that label is often wrong - the same "
            "tank can come back water, unclassified and cloud shadow on three "
            "dates - so the reading is kept. Where it IS shadow the indices "
            "run low, which reads as cleaner water than there is."
            % ("%.0f%%" % (100 * worst),
               " or ".join(k for k in out if k != "note")))
    return out


def indices_summary(ndti, ndci, water):
    """The raw index values behind the grades, so a reader can check them."""
    if not water.any():
        return {}
    def st(a):
        v = a[water]
        v = v[np.isfinite(v)]
        if not v.size:
            return None
        return {"min": round(float(v.min()), 4),
                "median": round(float(np.median(v)), 4),
                "mean": round(float(v.mean()), 4),
                "max": round(float(v.max()), 4)}
    return {"ndti": st(ndti), "ndci": st(ndci)}
