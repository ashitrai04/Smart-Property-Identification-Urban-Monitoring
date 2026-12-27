"""Inland water: primary productivity and water quality, from Sentinel-2.

Mounted on the GPU server under /inland-water, though nothing here touches a
GPU. It lives on this server because this is where sentinel.py and the
Copernicus credentials already are - every other Sentinel-2 feature of the
platform (waterquality, waterchange) is served from here, and splitting the
credentials across two hosts to save a few milliseconds of CPU would be a
poor trade.

The whole surface, in the order a client uses it:

  GET  /inland-water/health              is this node able to retrieve?
  GET  /inland-water/reliability         what we will and will not report
  GET  /inland-water/citations           every algorithm and its source
  GET  /inland-water/districts           districts shipped with the server
  GET  /inland-water/inventory/{d}       water-body polygons as GeoJSON
  GET  /inland-water/inventory/{d}/summary
  GET  /inland-water/dates/{d}/{id}      Sentinel-2 passes over one body
  POST /inland-water/observe             the full assessment, one body, one date
  GET  /inland-water/series/{id}         stored history + measured permanence
  GET  /inland-water/suitability/{d}     rank observed bodies for one use
  POST /inland-water/field               record a field measurement
  GET  /inland-water/field/{id}
  GET  /inland-water/calibrate           fit local coefficients, without adopting
  POST /inland-water/calibrate/adopt     adopt the fit, if it earns it
  GET  /inland-water/floaters            planned floater deployment
  GET  /inland-water/floaters/site/{id}  floaters in one water body
  GET  /inland-water/floaters/series/{f} 15-minute telemetry (simulated)
  GET  /inland-water/floaters/validation/{id}  satellite vs floater

Credentials are read at call time by sentinel.py, never at import, so a node
without them still serves the inventory, the reliability matrix and the
stored history - and says plainly that it cannot retrieve.
"""
import json

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

import sentinel

from . import calibration
from . import floaters as FLOAT
from . import observe as OBS
from . import paths
from . import productivity as P
from . import reliability
from . import retrieval as R
from . import store
from . import suitability as SUIT
from . import waterbodies as WB

router = APIRouter(prefix="/inland-water", tags=["inland-water"])

store.init()


# --------------------------------------------------------------- meta

@router.get("/health")
def health():
    return {
        "ok": True,
        "sentinel_configured": sentinel.configured(),
        "districts": sorted(WB.DISTRICTS),
        "note": ("sentinel_configured false means SH_CLIENT_ID / "
                 "SH_CLIENT_SECRET are not set on this node; the inventory, "
                 "the reliability matrix and the stored history still work, "
                 "no new retrieval does."),
    }


@router.get("/reliability")
def reliability_matrix():
    """Which parameters this platform will and will not report, and why."""
    return reliability.matrix()


@router.get("/citations")
def citations():
    """Every algorithm, its source, its equation and its caveats."""
    return {"retrieval": R.CITATIONS, "productivity": P.CITATIONS,
            "depth_note": P.DEPTH_NOTE,
            "interventions": SUIT.INTERVENTIONS}


@router.get("/districts")
def districts():
    """The districts this node can serve, and whether each is already cached.

    `cached` matters to the caller, not just to us. A district with no cached
    inventory is fetched from Overpass on first use, which takes minutes and
    can be rate-limited - so the client can say that is what is happening
    rather than showing an unexplained spinner for a quarter of an hour.
    """
    return {"districts": [
        {"key": k, **v,
         "cached": (paths.DATA / ("%s_waterbodies.geojson" % k)).exists()
                   or (paths.SEED / ("%s_waterbodies.geojson" % k)).exists()}
        for k, v in WB.DISTRICTS.items()]}


# ---------------------------------------------------------- inventory

@router.get("/inventory/{district}")
def inventory(district: str,
              category: str = Query("standing",
                                    pattern="^(standing|flowing|all)$"),
              min_area_ha: float = 0.0,
              named_only: bool = False,
              limit: int = 5000):
    """The water-body inventory as GeoJSON."""
    try:
        fc = WB.load(district)
    except KeyError as e:
        raise HTTPException(404, str(e))
    feats = fc["features"]
    if category != "all":
        feats = [f for f in feats
                 if f["properties"].get("category") == category]
    if min_area_ha > 0:
        feats = [f for f in feats
                 if (f["properties"].get("area_ha") or 0) >= min_area_ha]
    if named_only:
        feats = [f for f in feats if f["properties"].get("named")]
    return {"type": "FeatureCollection",
            "metadata": {**fc["metadata"], "returned": len(feats[:limit]),
                         "filtered_from": len(fc["features"])},
            "features": feats[:limit]}


@router.get("/inventory/{district}/summary")
def inventory_summary(district: str):
    try:
        fc = WB.load(district)
    except KeyError as e:
        raise HTTPException(404, str(e))
    return {**WB.summary(fc), "metadata": fc["metadata"]}


def _feature(district, water_body_id):
    fc = WB.load(district)
    for f in fc["features"]:
        if f["properties"]["id"] == water_body_id:
            return f
    raise HTTPException(404, "no water body %r in %s"
                        % (water_body_id, district))


# --------------------------------------------------------- observation

@router.get("/dates/{district}/{water_body_id}")
def dates(district: str, water_body_id: str, start: str, end: str,
          maxcc: float = 40):
    """Sentinel-2 passes over this water body, newest first."""
    f = _feature(district, water_body_id)
    try:
        rows = OBS.available_dates(f["properties"]["bbox"], start, end, maxcc)
    except sentinel.SentinelUnavailable as e:
        raise HTTPException(503, str(e))
    return {"water_body": f["properties"]["name"], "count": len(rows),
            "dates": rows,
            "note": ("Only passes under %g%% scene cloud are listed. The "
                     "monsoon months routinely have none." % maxcc)}


class ObserveIn(BaseModel):
    district: str
    water_body_id: str
    date: str
    overlay: bool = True
    refresh: bool = False
    mean_depth_m: float | None = Field(
        None, description="Measured mean depth. Supplying one turns the "
                          "edaphic yield estimate from a guess into a "
                          "measurement.")
    conductivity_us_cm: float | None = Field(
        None, description="Field electrical conductivity, e.g. from a CPCB "
                          "NWMP station. Enables the independent edaphic "
                          "yield route.")


@router.post("/observe")
def do_observe(body: ObserveIn):
    """Everything this platform can say about one water body on one date."""
    if not sentinel.configured():
        raise HTTPException(503, "Copernicus credentials are not set on this "
                                 "node (SH_CLIENT_ID / SH_CLIENT_SECRET).")
    f = _feature(body.district, body.water_body_id)

    if not body.refresh:
        cached = store.get_observation(body.water_body_id, body.date)
        if cached and not body.overlay:
            return {**cached, "cached": True}

    # Field chemistry on record takes precedence over anything passed in.
    cond, depth, depth_src = body.conductivity_us_cm, body.mean_depth_m, None
    rec = store.latest_conductivity(body.water_body_id)
    if rec and cond is None:
        cond = rec.get("conductivity_us_cm")
        if depth is None and rec.get("mean_depth_m"):
            depth = rec["mean_depth_m"]
            depth_src = "measured"
    if depth is not None and depth_src is None:
        depth_src = "measured"

    # A local calibration, if one has been adopted.
    cal = store.active_calibration("global", "chl_a")
    coeffs = tuple(cal["coeffs"]) if cal else None

    try:
        obs = OBS.observe(f, body.date, conductivity_us_cm=cond,
                          mean_depth_m=depth, depth_source=depth_src,
                          coeffs=coeffs, want_overlay=body.overlay)
    except sentinel.SentinelUnavailable as e:
        raise HTTPException(503, str(e))
    except Exception as e:
        raise HTTPException(500, "retrieval failed: %s" % e)

    obs["calibration"] = (
        {"active": True, "coeffs": cal["coeffs"], "n_points": cal["n_points"],
         "r2": cal["r2"], "rmse": cal["rmse"],
         "note": "Chlorophyll was computed with locally fitted coefficients, "
                 "not the published ones."}
        if cal else
        {"active": False, "coeffs": list(R.NDCI_COEFFS),
         "note": "Chlorophyll was computed with the published Mishra & Mishra "
                 "(2012) coefficients. No local calibration has been "
                 "adopted."})

    store.save_observation(obs)
    return obs


@router.get("/observed/{district}")
def observed(district: str):
    """The latest stored reading for every water body already surveyed.

    Deliberately compact: the map needs to colour 1,678 polygons by trophic
    class and to show, in grey, the ones nobody has looked at yet. Sending
    the full observation payload for each would be megabytes for information
    the map cannot use, and an unsurveyed tank must read as unsurveyed rather
    than as healthy.
    """
    rows = store.latest_per_body(district)
    out = {}
    for r in rows:
        out[r["water_body_id"]] = {
            "date": r["date"],
            "reportable": bool(r["reportable"]),
            "water_ha": r["water_ha"],
            "chl_median": r["chl_median"],
            "tsi_median": r["tsi_median"],
            "trophic_class": r["trophic_class"],
        }
    return {"district": district, "count": len(out), "observed": out}


@router.get("/series/{water_body_id}")
def series(water_body_id: str):
    """Stored observations for one water body, plus measured permanence."""
    return {"water_body_id": water_body_id,
            "series": store.series(water_body_id),
            "permanence": store.permanence(water_body_id)}


# -------------------------------------------------------- suitability

@router.get("/suitability/{district}")
def suitability_ranking(district: str,
                        intervention: str = "stocking",
                        limit: int = 200):
    """Rank the water bodies that have been observed, for one intervention.

    Ranks only what has been observed. A tank with no observation is absent
    rather than last, because ranking an unobserved tank would be ranking our
    own survey coverage.
    """
    if intervention not in SUIT.INTERVENTIONS:
        raise HTTPException(400, "unknown intervention %r; have %s"
                            % (intervention, ", ".join(SUIT.INTERVENTIONS)))
    rows = store.latest_per_body(district)
    scores = []
    for r in rows:
        payload = json.loads(r["payload"])
        perm = store.permanence(r["water_body_id"])
        scores.append(SUIT.score(payload, intervention=intervention,
                                 observations=perm["observations"],
                                 dry_share=perm["dry_share"]))
    ranked = SUIT.rank(scores)[:limit]
    return {
        "district": district,
        "intervention": intervention,
        "intervention_label": SUIT.INTERVENTIONS[intervention]["label"],
        "description": SUIT.INTERVENTIONS[intervention]["description"],
        "observed_water_bodies": len(rows),
        "ranked": ranked,
        "note": ("Only water bodies with at least one stored observation are "
                 "ranked. Permanence needs several dates spread over a year; "
                 "until then that component is excluded and the remaining "
                 "weights are renormalised."),
    }


# ------------------------------------------------- field + calibration

class FieldIn(BaseModel):
    water_body_id: str
    date: str
    source: str | None = None
    chl_a_mg_m3: float | None = None
    secchi_m: float | None = None
    turbidity_fnu: float | None = None
    conductivity_us_cm: float | None = None
    mean_depth_m: float | None = None
    notes: str | None = None


@router.post("/field")
def add_field(body: FieldIn):
    """Record a field or reference measurement."""
    rid = store.add_field(body.model_dump())
    return {"id": rid, "stored": True,
            "note": ("Field chlorophyll feeds the calibration workbench; "
                     "field conductivity and depth enable the independent "
                     "edaphic yield route for this water body.")}


@router.get("/field/{water_body_id}")
def get_field(water_body_id: str):
    return {"water_body_id": water_body_id,
            "measurements": store.field_for(water_body_id)}


def _obs_rows_with_ndci():
    """Stored observations, carrying the NDCI median the fit needs."""
    rows = []
    with store._LOCK, store._conn() as c:  # noqa: SLF001 - same package
        for r in c.execute("SELECT water_body_id, date, payload FROM "
                           "observations WHERE reportable=1"):
            try:
                p = json.loads(r["payload"])
                nd = ((p.get("measurements") or {}).get("ndci") or {}).get(
                    "median")
            except Exception:
                nd = None
            rows.append({"water_body_id": r["water_body_id"],
                         "date": r["date"], "ndci": nd})
    return rows


@router.get("/calibrate")
def calibrate_preview(max_days: int = calibration.MAX_DAYS_APART):
    """Match field chlorophyll to satellite observations and fit, without
    adopting anything. The fit is only adopted on an explicit POST."""
    pairs = calibration.match_pairs(store.all_field(), _obs_rows_with_ndci(),
                                    max_days=max_days)
    return {"pairs": pairs, "fit": calibration.fit(pairs),
            "active": store.active_calibration("global", "chl_a"),
            "all_calibrations": store.list_calibrations()}


class AdoptIn(BaseModel):
    confirm: bool = False


@router.post("/calibrate/adopt")
def calibrate_adopt(body: AdoptIn):
    """Adopt the current local fit as the active chlorophyll calibration.

    Refuses unless the fit actually beats the published coefficients on
    held-out points. Overriding that is possible but must be explicit.
    """
    pairs = calibration.match_pairs(store.all_field(), _obs_rows_with_ndci())
    fit = calibration.fit(pairs)
    if fit["status"] != "fitted":
        raise HTTPException(400, fit.get("note") or "no fit available")
    if not fit["beats_published"] and not body.confirm:
        raise HTTPException(
            400, "This fit does not beat the published coefficients on "
                 "held-out points, so adopting it would most likely make the "
                 "platform less accurate. Re-send with confirm=true to adopt "
                 "it anyway. " + fit["recommendation"])
    rid = store.save_calibration(
        "global", "chl_a", fit["coeffs"], fit["n_points"],
        (fit["in_sample"] or {}).get("r2"), fit["leave_one_out_rmse"],
        activate=True)
    return {"adopted": True, "id": rid, "fit": fit}


# ------------------------------------------------------------ floaters
#
# The in-water half of the measurement. Everything under this prefix is
# SIMULATED and says so in its own payload - see floaters.py for why that
# simulation is anchored to the real satellite observation rather than
# invented, and for the hardware it describes.

@router.get("/floaters")
def floater_fleet(district: str = None):
    """The planned floater deployment, as GeoJSON points."""
    return FLOAT.fleet(district)


@router.get("/floaters/site/{water_body_id}")
def floater_site(water_body_id: str):
    """Floaters moored in one water body, with their latest frame."""
    out = FLOAT.for_body(water_body_id)
    if out is None:
        return {"water_body_id": water_body_id, "count": 0, "floaters": []}
    return out


@router.get("/floaters/series/{floater_id}")
def floater_series(floater_id: str,
                   hours: int = Query(48, ge=6, le=168)):
    """Telemetry at the buoy's real 15-minute uplink cadence."""
    try:
        return FLOAT.series(floater_id, hours=hours)
    except KeyError:
        raise HTTPException(404, "no floater %r; have %s"
                            % (floater_id, ", ".join(sorted(FLOAT.BY_ID))))


@router.get("/floaters/validation/{water_body_id}")
def floater_validation(water_body_id: str):
    """Satellite against floater on the parameters both can measure."""
    out = FLOAT.validation(water_body_id)
    if out is None:
        return {"water_body_id": water_body_id, "available": False,
                "reason": "No floater is planned for this water body."}
    return out
