"""One observation of one water body on one date.

Ties the pieces together: take a water-body polygon, fetch the Sentinel-2
pass, mask to water INSIDE the polygon, run every retrieval, and return a
single record carrying the values, their uncertainties, the confidence
ledger, and a colour overlay for the map.

Why the polygon matters rather than just a bounding box: a box around a tank
in Ahmedabad contains the tank, its banks, a road and usually part of a
neighbouring tank. Masking to the polygon means a reported number belongs to
the water body it is attributed to, which is the difference between a map and
a measurement.
"""
import base64
import io
import json
import math
import time

import numpy as np

from . import retrieval as R
from . import productivity as P
import sentinel

# Sentinel Hub caps a single Process request; stay well inside it. A 2500 px
# side at 10 m is 25 km, larger than any single water body in the inventory.
MAX_SIDE = 2500
# Pad the polygon's own box so the shoreline is inside the raster rather than
# on its edge; the mask then has somewhere to put the boundary.
PAD_M = 60.0


def _grid(bbox, gsd=10.0):
    """Pixel dimensions for a bbox at a given ground sample distance."""
    lat0 = (bbox[1] + bbox[3]) / 2.0
    lon_m = 111320.0 * math.cos(math.radians(lat0))
    w = int(round((bbox[2] - bbox[0]) * lon_m / gsd))
    h = int(round((bbox[3] - bbox[1]) * 110540.0 / gsd))
    return max(16, w), max(16, h)


def _pad_bbox(bbox, pad_m=PAD_M):
    lat0 = (bbox[1] + bbox[3]) / 2.0
    dlon = pad_m / (111320.0 * math.cos(math.radians(lat0)))
    dlat = pad_m / 110540.0
    return [bbox[0] - dlon, bbox[1] - dlat, bbox[2] + dlon, bbox[3] + dlat]


def _rasterise(geometry, bbox, width, height):
    """The polygon, burned onto the raster grid as a boolean mask."""
    from rasterio.features import rasterize
    from rasterio.transform import from_bounds
    tr = from_bounds(bbox[0], bbox[1], bbox[2], bbox[3], width, height)
    arr = rasterize([(geometry, 1)], out_shape=(height, width), transform=tr,
                    fill=0, dtype="uint8", all_touched=False)
    return arr.astype(bool)


def _overlay_png(classes, colours):
    """The trophic-class raster as a transparent PNG, for a Mapbox image layer.

    A PNG rather than vector polygons: at 10 m a 400 ha wetland is 40 000
    pixels and polygonising it produces a GeoJSON the browser cannot draw
    smoothly. An image layer draws instantly and keeps the pixel grid
    visible, which is honest - it shows the reader the real resolution of the
    measurement instead of implying smooth boundaries.
    """
    from PIL import Image
    h, w = classes.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    for cid, (r, g, b, a) in colours.items():
        if cid == 0:
            continue
        m = classes == cid
        if m.any():
            rgba[m] = (r, g, b, a)
    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _colours():
    """class id -> RGBA, from the trophic class table."""
    cm = {0: (0, 0, 0, 0)}
    for c in R.TROPHIC_CLASSES:
        hx = c["color"].lstrip("#")
        cm[c["id"]] = (int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16),
                       200)
    # Floating mats and bright/dry pixels get their own colours so the map
    # distinguishes "productive water" from "not water any more".
    cm[90] = (34, 139, 34, 220)     # floating algae / macrophyte
    cm[91] = (120, 90, 60, 160)     # looked like water, too bright to be
    return cm


OVERLAY_LEGEND = (
    [{"id": c["id"], "name": c["name"], "color": c["color"],
      "chl_range": c["chl_range"], "fisheries": c["fisheries"]}
     for c in R.TROPHIC_CLASSES]
    + [{"id": 90, "name": "floating algae / macrophyte", "color": "#228B22",
        "chl_range": "not applicable",
        "fisheries": "Obstructs netting; drives nocturnal oxygen crash. The "
                     "water beneath cannot be assessed optically."},
       {"id": 91, "name": "dry or encroached", "color": "#785A3C",
        "chl_range": "not applicable",
        "fisheries": "Passed the water index but too bright to be water - "
                     "dry bed, construction or built-up surface."}]
)


def available_dates(bbox, start, end, maxcc=40):
    """Sentinel-2 passes over this water body, newest first."""
    return sentinel.search_dates(_pad_bbox(bbox), start=start, end=end,
                                 maxcc=maxcc)


def observe(feature, date, *, conductivity_us_cm=None, mean_depth_m=None,
            depth_source=None, coeffs=None, want_overlay=True):
    """Everything this platform can say about one water body on one date.

    `feature` is a GeoJSON Feature from the inventory. `coeffs` overrides the
    NDCI chlorophyll coefficients, which is how a local calibration from the
    workbench takes effect - pass the fitted triple and every number below is
    computed with it instead of the published one.
    """
    props = feature.get("properties") or {}
    geom = feature.get("geometry")
    bbox = _pad_bbox(props.get("bbox") or _bbox_of_geom(geom))

    w, h = _grid(bbox)
    if w > MAX_SIDE or h > MAX_SIDE:
        # Coarsen rather than refuse. A 2000 ha wetland at 20 m is still a
        # far better measurement than no measurement, and the reduction is
        # reported so nobody reads it as 10 m.
        gsd = 10.0 * max(w, h) / MAX_SIDE
        w, h = _grid(bbox, gsd)
    else:
        gsd = 10.0

    t0 = time.time()
    arr, _meta = sentinel.process(R.EVALSCRIPT, bbox, start=date, end=date,
                                 width=w, height=h, n_bands=R.N_BANDS,
                                 maxcc=80)
    fetch_s = time.time() - t0

    b = R.unpack(arr)
    ix = R.indices(b)
    inside = _rasterise(geom, bbox, w, h) if geom else np.ones((h, w), bool)

    water = R.water_mask(ix, b, b["valid"]) & inside
    bright = R.rejected_bright(ix, b, b["valid"]) & inside
    floating = R.floating_mask(ix, water)
    shallow = R.shallow_mask(b, water)
    clean = water & ~floating          # concentrations use clean water only

    conf = R.confidence(b["SCL"], water, bright=bright, shallow=shallow,
                        floating=floating)
    conf["pixel_size_m"] = round(gsd, 1)
    if gsd > 10.0:
        conf["resolution_note"] = (
            "This water body is large enough that it was rendered at %.0f m "
            "rather than 10 m to fit a single request. Statistics are "
            "unaffected in kind; small inlets are smoothed."
            % gsd)

    out = {
        "water_body": {
            "id": props.get("id"), "name": props.get("name"),
            "district": props.get("district"),
            "inventory_area_ha": props.get("area_ha"),
            "category": props.get("category"),
        },
        "date": date,
        "confidence": conf,
        "citations": {"retrieval": R.CITATIONS,
                      "productivity": P.CITATIONS},
        "timing": {"sentinel_fetch_s": round(fetch_s, 2)},
    }

    if not conf.get("reportable") or not clean.any():
        out["reportable"] = False
        out["reason"] = conf.get("verdict")
        return out
    out["reportable"] = True

    px_area = gsd * gsd
    chl = R.chlorophyll(ix["ndci"], coeffs or R.NDCI_COEFFS)
    turb = R.turbidity(b["B04"])
    tsi = R.tsi_chl(chl)
    secchi = R.secchi_from_tsi(tsi)
    classes = R.trophic_class(tsi, clean)
    classes[floating] = 90
    classes[bright & ~water] = 91
    unc = R.chl_uncertainty(chl)

    s_chl = R.stats(chl, clean, 2)
    out["measurements"] = {
        "chlorophyll_a_mg_m3": dict(
            s_chl, uncertainty_1sigma=round(float(np.median(unc[clean])), 2),
            status="retrievable",
            extrapolation=R.extrapolation_share(chl, clean)),
        "turbidity_fnu": dict(R.stats(turb, clean, 1), status="retrievable"),
        "trophic_state_index": dict(R.stats(tsi, clean, 1), status="derived"),
        "secchi_depth_m": dict(
            R.stats(secchi, clean, 2), status="derived",
            warning="DERIVED from the chlorophyll retrieval via Carlson "
                    "(1977). Not an independent measurement of transparency. "
                    "Invalid where sediment rather than algae controls "
                    "clarity - cross-check the turbidity above."),
        "ndci": R.stats(ix["ndci"], clean, 3),
        "mndwi": R.stats(ix["mndwi"], clean, 3),
    }

    # Areas, which is what a planner acts on.
    out["areas"] = {
        "water_ha": round(float(water.sum()) * px_area / 1e4, 3),
        "assessed_ha": round(float(clean.sum()) * px_area / 1e4, 3),
        "floating_ha": round(float(floating.sum()) * px_area / 1e4, 3),
        "dry_or_encroached_ha": round(float((bright & ~water).sum())
                                      * px_area / 1e4, 3),
        "inventory_ha": props.get("area_ha"),
    }
    inv = props.get("area_ha") or 0
    if inv > 0:
        out["areas"]["share_of_inventory"] = round(
            out["areas"]["water_ha"] / inv, 3)

    # Trophic mix.
    mix = []
    tot = int(clean.sum())
    for c in R.TROPHIC_CLASSES:
        n = int((classes == c["id"]).sum())
        if not n:
            continue
        mix.append({"id": c["id"], "name": c["name"], "color": c["color"],
                    "area_ha": round(n * px_area / 1e4, 3),
                    "share": round(n / tot, 4) if tot else 0.0,
                    "fisheries": c["fisheries"]})
    out["trophic_mix"] = mix
    dom = max(mix, key=lambda m: m["share"]) if mix else None
    out["dominant_trophic_class"] = dom["name"] if dom else None

    # ---- productivity, both routes -------------------------------------
    median_chl = s_chl["median"]
    optical = P.gpp_with_sensitivity(median_chl)
    out["productivity"] = {"optical": optical}

    if conductivity_us_cm:
        depth = mean_depth_m or P.DEFAULT_MEAN_DEPTH_M.get(
            _depth_class(props), 2.0)
        src = depth_source or ("measured" if mean_depth_m else "class default")
        edaphic = P.yield_from_mei(conductivity_us_cm, depth, depth_source=src)
        out["productivity"]["edaphic"] = edaphic
        out["productivity"]["stocking"] = P.stocking_density(
            edaphic["yield_indian_kg_ha_yr"])
        out["productivity"]["cross_check"] = P.cross_check(optical, edaphic)
    else:
        out["productivity"]["cross_check"] = P.cross_check(optical, None)
        out["productivity"]["edaphic_missing"] = (
            "No field conductivity on record for this water body. Enter one "
            "from a CPCB NWMP or GPCB station, or from a field meter, and the "
            "independent edaphic yield estimate becomes available and is "
            "cross-checked against the optical route.")

    # ---- oxygen-crash risk, stated in words, never as a number ---------
    out["risk"] = _oxygen_risk(out, props)

    if want_overlay:
        out["overlay"] = {
            "png_base64": _overlay_png(classes, _colours()),
            "bounds": bbox,
            "width": w, "height": h,
            "legend": OVERLAY_LEGEND,
        }
    return out


def _depth_class(props):
    """Guess a depth class from the inventory tags. Crude and labelled.

    AREA IS TESTED BEFORE TAG, deliberately. OSM tags a great many small
    Gujarat talavs as `landuse=reservoir`, and an earlier version of this
    function trusted that tag first - which handed Malav Talav, 9.7 ha, the
    6 m reservoir default. Through the MEI (conductivity / depth) that fed a
    yield of 1553 kg/ha/yr, roughly ten times what an Indian tank of that
    size returns. A 10 ha water body is a tank whatever OSM calls it.
    """
    kind = str(props.get("kind") or "").lower()
    area = props.get("area_ha") or 0
    if area < 20:
        return "urban_lake"          # 2.5 m
    if area > 200:
        return "wetland"             # 1.2 m
    if "reservoir" in kind:
        return "reservoir"           # 6.0 m
    return "village_tank"            # 1.8 m


def _oxygen_risk(obs, props):
    """Nocturnal dissolved-oxygen crash risk, as a flagged condition.

    Deliberately qualitative. DO is not retrievable (see reliability.py) and
    Sentinel-2's 10:30 overpass is near the DAILY MAXIMUM anyway, so any
    number here would be doubly wrong. What CAN be stated is whether the
    conditions that precede a crash are present, which is actionable without
    being fabricated.
    """
    factors = []
    dom = obs.get("dominant_trophic_class")
    if dom == "hypereutrophic":
        factors.append("hypereutrophic - bloom-level algal biomass, whose "
                       "night-time respiration is what consumes the oxygen")
    elif dom == "eutrophic":
        factors.append("eutrophic - high algal biomass")
    floating_ha = (obs.get("areas") or {}).get("floating_ha") or 0
    water_ha = (obs.get("areas") or {}).get("water_ha") or 1
    if floating_ha / max(water_ha, 1e-6) > 0.1:
        factors.append("floating mat over %.0f%% of the surface, which blocks "
                       "re-aeration and shades the water below"
                       % (100 * floating_ha / water_ha))
    if (props.get("area_ha") or 0) < 5:
        factors.append("small water body - little thermal and oxygen reserve")

    level = "low"
    if len(factors) >= 3 or dom == "hypereutrophic":
        level = "high"
    elif factors:
        level = "moderate"

    return {
        "oxygen_crash_risk": level,
        "factors": factors,
        "statement": (
            "Dissolved oxygen is NOT retrievable from Sentinel-2 and is not "
            "estimated here. This is a risk flag built from conditions that "
            "ARE observable. Sentinel-2 crosses at about 10:30 local time, "
            "near the daily oxygen maximum, so even a working DO retrieval "
            "would miss the pre-dawn minimum that kills fish. Confirm with a "
            "pre-dawn field meter."),
    }


def _bbox_of_geom(geom):
    xs, ys = [], []

    def walk(c):
        if not c:
            return
        if isinstance(c[0], (int, float)):
            xs.append(c[0])
            ys.append(c[1])
        else:
            for p in c:
                walk(p)
    walk((geom or {}).get("coordinates"))
    if not xs:
        raise ValueError("geometry has no coordinates")
    return [min(xs), min(ys), max(xs), max(ys)]
