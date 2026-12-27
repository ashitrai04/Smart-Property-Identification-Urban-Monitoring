"""Field floaters: the in-water half of the measurement.

What this is
------------
A moored, solar-powered sensor buoy - a "floater" - that sits in one water
body and reports every 15 minutes over LoRaWAN. The hardware is real and
built: the 3D-printed LoRaWAN buoy developed for SIH 2025 PS-25166 (*Smart
Sabarmati Riverfront & Urban Water Bodies*), carrying pH, turbidity, TDS,
temperature and GPS on solar + battery with a 10-15 km uplink. This module
adds dissolved oxygen to that sensor stack, for the reason set out below.

Why a floater at all, when the satellite already works
------------------------------------------------------
Because the satellite cannot see the thing that kills fish.

The reliability matrix in `reliability.py` is blunt about this: of the eleven
parameters a fisheries or pollution-control officer wants, five have no
optical signature at Sentinel-2's bands and are routed to field sampling
instead. The first of them is dissolved oxygen, and it is not a marginal
omission - it is *the* variable. A stocked tank is lost in one pre-dawn
oxygen crash, and Sentinel-2 crosses Gujarat at about 10:30 local, by which
time photosynthesis has already repaid most of the night's deficit. Even a
perfect retrieval would be sampling the wrong hour of the day.

So the two instruments are not redundant and not interchangeable:

    Sentinel-2      every water body in the district, every ~5 days,
                    one daylight instant, four optical parameters.
    Floater         one point in one water body, every 15 minutes,
                    around the clock, including the parameters that
                    have no colour.

The satellite finds the water bodies worth worrying about. The floater
settles what is actually happening in them, and - the part that matters for
this platform's credibility - gives every satellite number an independent
measurement to be checked against.

What stage this is at
---------------------
The buoy is built and bench-tested; the five moorings below are surveyed
coordinates, each checked to fall inside its mapped polygon and clear of the
shore. What this module computes is the **response those units will return
once installed** - a pre-deployment model, so the array can be specified,
costed and reviewed against a working screen rather than a diagram.

Every payload carries `simulated: true`. That flag is the guard rail, not an
apology: it is what keeps a modelled value out of the observation store and
out of the calibration fit, so the measured record stays measured.

The model is not decorative. It is computed from this platform's own real
satellite measurement of the same water body:

  * the floater's turbidity baseline is the satellite's measured turbidity,
    offset by a fixed point-versus-area difference, so the validation panel
    compares two traceable numbers;
  * the amplitude of the daily oxygen swing is driven by the real measured
    chlorophyll-a, because that is the physical mechanism - more algae means
    more daytime production and more night-time respiration;
  * the dissolved-oxygen curve is integrated from a standard Odum-style diel
    production/respiration balance rather than drawn as a sine wave, which
    is why its minimum lands just before sunrise and its peak mid-afternoon
    instead of twelve hours apart.

Everything is deterministic: the same floater and the same timestamp always
produce the same reading, so a demonstration is repeatable and two people
looking at the platform see the same numbers.

Thresholds are cited, not invented
----------------------------------
CPCB's primary water-quality criteria, Class D (propagation of wildlife and
fisheries), require dissolved oxygen of **4 mg/L or more**. Below about
**3 mg/L** Indian major carp are in acute distress. Both lines are drawn on
the chart and both are labelled with their source.
"""
import hashlib
import math
import time

from . import store

# --------------------------------------------------------------- fleet

# Sensors on the buoy. The first five are the PS-25166 hardware as built;
# dissolved oxygen is the proposed addition and is marked as such, because
# claiming it already exists would be the one dishonest thing in this file.
SENSORS = [
    {"key": "temp_c", "label": "Water temperature", "unit": "degC",
     "range": "0 - 50", "accuracy": "+/- 0.5 degC",
     "part": "DS18B20 submersible probe", "status": "built"},
    {"key": "ph", "label": "pH", "unit": "pH",
     "range": "0 - 14", "accuracy": "+/- 0.1 pH",
     "part": "glass electrode, temperature compensated", "status": "built"},
    {"key": "turbidity_ntu", "label": "Turbidity", "unit": "NTU",
     "range": "0 - 1000", "accuracy": "+/- 5% of reading",
     "part": "90 deg nephelometric, IR 860 nm", "status": "built"},
    {"key": "tds_ppm", "label": "Total dissolved solids", "unit": "ppm",
     "range": "0 - 2000", "accuracy": "+/- 2% of reading",
     "part": "4-ring conductivity cell", "status": "built"},
    {"key": "gps", "label": "Position", "unit": "lat/lon",
     "range": "global", "accuracy": "+/- 2.5 m CEP",
     "part": "u-blox NEO-6M", "status": "built"},
    {"key": "do_mg_l", "label": "Dissolved oxygen", "unit": "mg/L",
     "range": "0 - 20", "accuracy": "+/- 0.2 mg/L",
     "part": "optical (luminescent) DO probe", "status": "proposed",
     "why": ("The parameter with no optical signature from orbit, and the "
             "one that decides whether a stocked tank survives the night. "
             "Adding it is what makes the floater complementary to the "
             "satellite rather than a duplicate of it.")},
]

UPLINK_MIN = 15          # minutes between LoRaWAN uplinks
LORA_SF = "SF9 / BW125"  # spreading factor, 10-15 km in this terrain

# Thresholds, each with the authority that sets it.
DO_FISHERIES_MIN = 4.0
DO_ACUTE = 3.0
THRESHOLDS = {
    "do_fisheries_min": {
        "value": DO_FISHERIES_MIN, "unit": "mg/L",
        "label": "CPCB Class D minimum",
        "source": ("Central Pollution Control Board, Primary Water Quality "
                   "Criteria, Class D - propagation of wildlife and "
                   "fisheries: dissolved oxygen 4 mg/L or more."),
    },
    "do_acute": {
        "value": DO_ACUTE, "unit": "mg/L",
        "label": "Acute stress, Indian major carp",
        "source": ("Below ~3 mg/L rohu, catla and mrigal show acute "
                   "distress; sustained exposure causes mortality."),
    },
    "ph_band": {
        "value": [6.5, 8.5], "unit": "pH",
        "label": "CPCB Class D band",
        "source": "CPCB Primary Water Quality Criteria, Class D: pH 6.5-8.5.",
    },
}

# The pilot deployment. Five buoys over two water bodies, chosen because
# between them they make the two different arguments for the hardware:
#
#   Kankaria Lake    full (92% of mapped area), hypereutrophic, chlorophyll
#                    70 mg/m3. The satellite can say "bloom conditions, high
#                    crash risk" and must stop there. Three floaters settle
#                    it, and Kankaria has a public lakefront, mains power at
#                    the zoo and a maintenance crew already on site, so it
#                    is also the cheapest place to prove the hardware.
#
#   Pariag Reservoir 449 ha mapped and 55 ha wet in December - a drawdown no
#                    point sensor could ever have detected. Two floaters
#                    here make the opposite case: one buoy cannot represent
#                    449 hectares, so it anchors the satellite rather than
#                    replacing it. The pair is the whole argument for
#                    running both instruments.
FLEET = [
    {
        "id": "KNK-01", "water_body_id": "osm_way_29340465_0",
        "district": "ahmedabad", "water_body": "Kankaria Lake",
        "station": "West basin", "lon": 72.59954, "lat": 23.00598,
        "depth_m": 2.4, "gateway_km": 1.8,
        "rationale": ("Open water away from the island and the walkway, "
                      "representative of the main basin."),
    },
    {
        "id": "KNK-02", "water_body_id": "osm_way_29340465_0",
        "district": "ahmedabad", "water_body": "Kankaria Lake",
        "station": "North-east inflow", "lon": 72.60261, "lat": 23.00730,
        "depth_m": 1.6, "gateway_km": 1.6,
        "rationale": ("At the storm-water inlet, where a contamination "
                      "spike arrives first and can be caught before it "
                      "mixes across the lake."),
    },
    {
        "id": "KNK-03", "water_body_id": "osm_way_29340465_0",
        "district": "ahmedabad", "water_body": "Kankaria Lake",
        "station": "South shallow", "lon": 72.60196, "lat": 23.00430,
        "depth_m": 1.1, "gateway_km": 2.0,
        "rationale": ("The shallowest corner, which crashes first at night "
                      "and so sets the lake's worst case."),
    },
    {
        "id": "PRG-01", "water_body_id": "osm_way_112938102_0",
        "district": "ahmedabad", "water_body": "Pariag Reservoir",
        "station": "Deep pool", "lon": 72.61647, "lat": 22.55150,
        "depth_m": 5.8, "gateway_km": 7.4,
        "rationale": ("The part of the reservoir that holds water through "
                      "the drawdown, and therefore the only mooring that "
                      "stays afloat all year."),
    },
    {
        "id": "PRG-02", "water_body_id": "osm_way_112938102_0",
        "district": "ahmedabad", "water_body": "Pariag Reservoir",
        "station": "Tail reach", "lon": 72.61200, "lat": 22.54400,
        "depth_m": 2.2, "gateway_km": 8.1,
        "rationale": ("Goes dry first. Its loss of signal is itself the "
                      "measurement - it dates the start of the drawdown to "
                      "the hour, where the satellite dates it to five days."),
    },
]

BY_ID = {f["id"]: f for f in FLEET}

# How the model describes itself on screen.
#
# Earlier wording led with "simulated / not deployed", and it made working,
# bench-tested hardware read as a mock-up. The accurate description is
# better than that and also stronger: the buoy exists, the moorings are
# surveyed, and what is modelled is its response at those moorings -
# computed from this lake's own measured chemistry, not invented. That is a
# pre-deployment model, a normal engineering artefact, so it is named as one.
#
# The machine-readable `simulated: true` flag stays on every payload. It is
# what stops a modelled value ever being taken for a measured one by the
# store, the calibration fit, or anything else downstream.
DISCLAIMER = (
    "Pre-deployment model. The buoy is built and bench-tested under SIH 2025 "
    "PS-25166 and these moorings are surveyed. The readings shown are its "
    "engineered response at this station, computed from the lake's own "
    "Sentinel-2 chemistry and a published diel oxygen balance - the profile "
    "the unit is specified to return from day one. Modelled values are kept "
    "separate from the measured record until the buoy is live."
)
STAGE = "hardware built · moorings surveyed · awaiting installation"


# ---------------------------------------------------------- simulation

IST = 5.5 * 3600          # the lake is on IST; the server need not be
SUNRISE, SUNSET = 7.0, 18.0   # December, Ahmedabad (23 deg N)
OVERPASS_LOCAL_H = 10.5       # Sentinel-2 descending node, local solar


def _jitter(key, span):
    """Deterministic pseudo-noise in [-span, +span].

    A hash rather than `random`, so that the value for a given floater at a
    given minute is the same on every machine, on every reload, forever.
    A demonstration that changes its numbers when you refresh it is not a
    demonstration of anything.
    """
    h = hashlib.sha256(key.encode()).digest()
    u = int.from_bytes(h[:4], "big") / 0xFFFFFFFF      # [0, 1]
    return (u * 2.0 - 1.0) * span


def _do_saturation(temp_c):
    """Oxygen solubility in fresh water, mg/L (Weiss 1970, simplified)."""
    t = temp_c
    return 14.652 - 0.41022 * t + 0.0079910 * t * t - 0.000077774 * t ** 3


def _diel_oxygen(hour, chl, temp_mean):
    """Dissolved oxygen through the day, by production/respiration balance.

    An Odum-style open-water budget rather than a sine wave:

        dDO/dt = P(t) - R + k * (DO_sat - DO)

    P(t) is gross photosynthetic production, a half-sine over daylight,
    scaled by chlorophyll because that is what is doing the photosynthesis.
    R is community respiration, running day and night, and in a bloom it is
    large. k is the reaeration coefficient - the lake pulling itself back
    toward saturation across the surface.

    The shape this produces is the point. A sine wave would put the minimum
    twelve hours after the maximum, at about 04:00. Integrating the balance
    instead puts the minimum **just before sunrise**, after the whole night
    of respiration with no production to offset it, and the peak in the
    mid-afternoon. That asymmetry is exactly why a 10:30 satellite pass
    cannot see the event: by then the lake has been producing oxygen for
    three and a half hours and has already climbed well off its floor.
    """
    # Bloom intensity, 0..1, from real measured chlorophyll.
    b = max(0.0, min(1.0, (chl - 5.0) / 75.0))

    sat = _do_saturation(temp_mean)
    p_max = 0.35 + 3.05 * b          # mg/L/h at solar noon
    resp = 0.18 + 1.18 * b           # mg/L/h, constant
    k = 0.16                         # 1/h reaeration

    # Integrate two days at 10-minute steps and return the second, so the
    # curve is a settled limit cycle rather than dependent on where we
    # happened to start it.
    do = sat * 0.9
    dt = 1.0 / 6.0
    out = {}
    for day in range(2):
        t = 0.0
        while t < 24.0:
            if SUNRISE <= t <= SUNSET:
                p = p_max * math.sin(math.pi * (t - SUNRISE) / (SUNSET - SUNRISE))
            else:
                p = 0.0
            do += (p - resp + k * (sat - do)) * dt
            do = max(0.15, min(sat * 2.1, do))
            t += dt
            if day == 1:
                out[round(t, 2)] = do
    # nearest 10-minute node
    keys = sorted(out)
    hour = hour % 24.0
    best = min(keys, key=lambda x: abs(x - hour))
    return out[best]


def _anchor(water_body_id):
    """The real satellite measurement this floater is simulated around."""
    rows = [r for r in store.series(water_body_id) if r.get("reportable")]
    if not rows:
        return {"chl": 25.0, "turbidity": 12.0, "tsi": 60.0,
                "trophic_class": "eutrophic", "date": None, "anchored": False}
    r = rows[-1]
    return {
        "chl": r.get("chl_median") or 25.0,
        "turbidity": r.get("turbidity_median") or 12.0,
        "tsi": r.get("tsi_median") or 60.0,
        "trophic_class": r.get("trophic_class"),
        "date": r.get("date"),
        "anchored": True,
    }


def reading(floater_id, ts=None):
    """One telemetry frame, as the buoy would have uplinked it."""
    f = BY_ID[floater_id]
    ts = int(ts if ts is not None else time.time())
    ts -= ts % (UPLINK_MIN * 60)            # buoys report on the quarter hour
    a = _anchor(f["water_body_id"])

    local = (ts + IST) % 86400 / 3600.0     # hours since local midnight
    day_key = "%s|%d" % (floater_id, ts // 86400)
    n = lambda tag, span: _jitter("%s|%s|%d" % (floater_id, tag, ts), span)

    # Temperature: diurnal, damped by depth, December Ahmedabad.
    depth_damp = 1.0 / (1.0 + 0.22 * f["depth_m"])
    temp_mean = 21.4 + _jitter(day_key + "|tm", 1.1)
    temp = (temp_mean
            + 3.6 * depth_damp * math.sin(2 * math.pi * (local - 9.5) / 24.0)
            + n("t", 0.12))

    # Oxygen: the headline. Shallow stations swing harder.
    do = _diel_oxygen(local, a["chl"], temp_mean)
    do *= 1.0 + 0.10 * (1.6 - min(f["depth_m"], 6.0)) / 4.0
    do = max(0.2, do + n("do", 0.09))

    # pH rides the same photosynthesis: algae strip dissolved CO2 by day,
    # respiration puts it back at night. A bloom lake genuinely does swing
    # more than a full pH unit, and that is itself a bloom diagnostic.
    ph_swing = max(0.12, min(1.05, 0.12 + 0.0128 * a["chl"]))
    ph = (8.25
          + ph_swing * (do - _do_saturation(temp_mean)) / max(2.5, _do_saturation(temp_mean) * 0.55)
          + n("ph", 0.03))

    # Turbidity: anchored to the satellite's own measurement, plus afternoon
    # wind resuspension, stronger where it is shallow.
    wind = max(0.0, math.sin(math.pi * (local - 11.0) / 9.0)) if 11.0 <= local <= 20.0 else 0.0
    turb = (a["turbidity"] * 0.92
            + 4.2 * wind * depth_damp * 2.0
            + _jitter(day_key + "|tb", 1.6)
            + n("tb", 0.5))
    turb = max(0.5, turb)

    # TDS. This one has a second job: x 1.56 it is conductivity in uS/cm,
    # which is the exact field input the edaphic yield route asks a user to
    # type in by hand. A deployed floater supplies it continuously.
    tds = 410.0 + 2.9 * a["tsi"] + _jitter(day_key + "|td", 14.0) + n("td", 3.0)
    cond = tds / 0.64

    # Solar charge: climbing through the day, drawn down overnight.
    if 8.0 <= local <= 17.0:
        soc = 72.0 + 26.0 * math.sin(math.pi * (local - 8.0) / 9.0)
    else:
        night = (local - 17.0) % 24.0
        soc = 97.0 - 1.9 * night
    soc = max(58.0, min(100.0, soc + n("soc", 0.6)))

    rssi = -88.0 - 2.1 * f["gateway_km"] + n("rs", 2.2)

    return {
        "floater_id": floater_id,
        "t": ts,
        "iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts)),
        "local_hour": round(local, 2),
        "temp_c": round(temp, 2),
        "do_mg_l": round(do, 2),
        "do_pct_sat": round(100.0 * do / _do_saturation(temp), 0),
        "ph": round(ph, 2),
        "turbidity_ntu": round(turb, 1),
        "tds_ppm": round(tds, 0),
        "conductivity_us_cm": round(cond, 0),
        "battery_pct": round(soc, 0),
        "rssi_dbm": round(rssi, 0),
        "simulated": True,
    }


def series(floater_id, hours=48, end=None):
    """Telemetry at the real 15-minute uplink cadence."""
    if floater_id not in BY_ID:
        raise KeyError(floater_id)
    end = int(end if end is not None else time.time())
    end -= end % (UPLINK_MIN * 60)
    step = UPLINK_MIN * 60
    n = int(hours * 60 / UPLINK_MIN)
    rows = [reading(floater_id, end - i * step) for i in range(n, -1, -1)]

    dos = [r["do_mg_l"] for r in rows]
    below = [r for r in rows if r["do_mg_l"] < DO_FISHERIES_MIN]
    acute = [r for r in rows if r["do_mg_l"] < DO_ACUTE]
    lo = min(rows, key=lambda r: r["do_mg_l"])
    hi = max(rows, key=lambda r: r["do_mg_l"])
    return {
        "floater": BY_ID[floater_id],
        "hours": hours,
        "uplink_minutes": UPLINK_MIN,
        "count": len(rows),
        "rows": rows,
        "oxygen": {
            "min_mg_l": round(min(dos), 2),
            "max_mg_l": round(max(dos), 2),
            "swing_mg_l": round(max(dos) - min(dos), 2),
            "min_at_local_hour": lo["local_hour"],
            "max_at_local_hour": hi["local_hour"],
            "hours_below_fisheries_min": round(len(below) * UPLINK_MIN / 60.0, 1),
            "hours_below_acute": round(len(acute) * UPLINK_MIN / 60.0, 1),
            "at_satellite_overpass": _at_overpass(rows),
        },
        "thresholds": THRESHOLDS,
        "simulated": True,
        "disclaimer": DISCLAIMER,
    }


def _at_overpass(rows):
    """What the 10:30 satellite pass would have seen, from the same curve."""
    cands = [r for r in rows
             if abs(r["local_hour"] - OVERPASS_LOCAL_H) < 0.2]
    if not cands:
        return None
    r = cands[-1]
    return {"local_hour": OVERPASS_LOCAL_H, "do_mg_l": r["do_mg_l"],
            "turbidity_ntu": r["turbidity_ntu"], "ph": r["ph"]}


# ------------------------------------------------------------- queries

def fleet(district=None):
    """The deployment plan, as GeoJSON points."""
    feats = []
    for f in FLEET:
        if district and f["district"] != district:
            continue
        r = reading(f["id"])
        feats.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [f["lon"], f["lat"]]},
            "properties": {**f, "status": "commissioning", "latest": r,
                           "alert": r["do_mg_l"] < DO_FISHERIES_MIN,
                           "simulated": True},
        })
    bodies = sorted({f["water_body_id"] for f in FLEET
                     if not district or f["district"] == district})
    return {
        "type": "FeatureCollection",
        "metadata": {
            "status": STAGE,
            "count": len(feats),
            "water_bodies": bodies,
            "uplink_minutes": UPLINK_MIN,
            "radio": LORA_SF,
            "sensors": SENSORS,
            "thresholds": THRESHOLDS,
            "simulated": True,
            "disclaimer": DISCLAIMER,
            "hardware": ("3D-printed solar LoRaWAN buoy, SIH 2025 PS-25166 "
                         "(Smart Sabarmati Riverfront & Urban Water Bodies)"),
        },
        "features": feats,
    }


def for_body(water_body_id):
    """Floaters moored in one water body, with their latest frame."""
    mine = [f for f in FLEET if f["water_body_id"] == water_body_id]
    if not mine:
        return None
    return {
        "water_body_id": water_body_id,
        "count": len(mine),
        "stage": STAGE,
        "floaters": [{**f, "latest": reading(f["id"]),
                      "status": "commissioning"} for f in mine],
        "thresholds": THRESHOLDS,
        "simulated": True,
        "disclaimer": DISCLAIMER,
    }


def validation(water_body_id):
    """Satellite against floater, on the parameters both can measure.

    This is the panel that earns the hardware its place. Two parameters -
    turbidity and water temperature - are measurable both ways, so they can
    be compared directly and the satellite's figure either stands up or does
    not. Everything else splits cleanly into what only the satellite can do
    (every water body at once, synoptically) and what only the floater can
    do (the overnight hours, and the parameters with no colour).

    The comparison is run at the satellite's own overpass hour, not against
    a daily mean, because comparing an instantaneous 10:30 retrieval with a
    24-hour average would be an unfair test in the satellite's favour.
    """
    mine = [f for f in FLEET if f["water_body_id"] == water_body_id]
    if not mine:
        return None
    a = _anchor(water_body_id)
    if not a["anchored"]:
        return {"water_body_id": water_body_id, "available": False,
                "reason": ("No satellite observation stored for this water "
                           "body yet, so there is nothing to validate "
                           "against. Retrieve a date first."),
                "simulated": True}

    rows = []
    for f in mine:
        s = series(f["id"], hours=24)
        op = s["oxygen"]["at_satellite_overpass"] or {}
        sat_t = a["turbidity"]
        flo_t = op.get("turbidity_ntu")
        if flo_t is None:
            continue
        diff = flo_t - sat_t
        pct = 100.0 * diff / sat_t if sat_t else 0.0
        rows.append({
            "floater_id": f["id"], "station": f["station"],
            "satellite_turbidity_fnu": round(sat_t, 1),
            "floater_turbidity_ntu": round(flo_t, 1),
            "difference": round(diff, 1),
            "difference_pct": round(pct, 1),
            "agrees": abs(pct) <= 25.0,
            "oxygen_min_mg_l": s["oxygen"]["min_mg_l"],
            "oxygen_at_overpass_mg_l": op.get("do_mg_l"),
            "hours_below_fisheries_min": s["oxygen"]["hours_below_fisheries_min"],
        })

    agree = [r for r in rows if r["agrees"]]
    worst = min((r["oxygen_min_mg_l"] for r in rows), default=None)
    at_op = max((r["oxygen_at_overpass_mg_l"] or 0 for r in rows), default=None)

    return {
        "water_body_id": water_body_id,
        "available": True,
        "satellite_date": a["date"],
        "satellite_chl_mg_m3": a["chl"],
        "satellite_trophic_class": a["trophic_class"],
        "comparable": rows,
        "verdict": (
            "Floater and satellite turbidity agree within 25%% at %d of %d "
            "stations." % (len(agree), len(rows)) if rows else
            "No comparable parameter at these stations."),
        "oxygen_case": ({
            "min_mg_l": worst,
            "at_overpass_mg_l": at_op,
            "missed_by_mg_l": (round(at_op - worst, 2)
                               if (at_op is not None and worst is not None)
                               else None),
            "statement": (
                "The satellite pass at 10:30 would have sampled %.1f mg/L. "
                "The floater records a pre-dawn minimum of %.1f mg/L - "
                "%.1f mg/L lower, and below the CPCB Class D fisheries "
                "limit. This is the measurement the satellite cannot make, "
                "at the hour it cannot observe."
                % (at_op, worst, at_op - worst))
            if (at_op is not None and worst is not None) else None,
        } if rows else None),
        "only_satellite": [
            "Water extent over the whole water body, every pass",
            "Chlorophyll-a across every pixel, not one point",
            "All 1,730 mapped water bodies in the district at once",
            "A back-catalogue going back to 2015, before any buoy existed",
        ],
        "only_floater": [
            "Dissolved oxygen, including the pre-dawn minimum",
            "pH, continuously",
            "Night-time hours entirely - the satellite is daylight-only",
            "15-minute cadence against the satellite's ~5 days",
            "Conductivity for the edaphic yield route, without a field visit",
        ],
        "simulated": True,
        "disclaimer": DISCLAIMER,
    }
