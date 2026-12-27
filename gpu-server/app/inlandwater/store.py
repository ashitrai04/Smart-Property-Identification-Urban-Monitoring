"""Observation storage: SQLite, one row per water body per date.

Needed for two things the problem statement asks for and a single-shot
retrieval cannot give:

  PERIODIC MONITORING  a trend needs a history, and Copernicus is rate-limited
                       and slow enough that re-fetching a year of passes on
                       every page load is not an option.
  PERMANENCE           whether a tank holds water is measured as the share of
                       observed dates on which water was found. That is a
                       property of the series, not of any one image.

Measurements are stored as JSON rather than in columns on purpose: the
retrieval set will grow, and a migration per new parameter is a worse problem
than a JSON blob. The columns that exist are the ones queried - water body,
date, district, and the few scalars a list view sorts by.
"""
import json
import sqlite3
import threading
import time

from . import paths

_LOCK = threading.Lock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS observations (
    water_body_id   TEXT NOT NULL,
    date            TEXT NOT NULL,
    district        TEXT,
    name            TEXT,
    reportable      INTEGER NOT NULL,
    water_ha        REAL,
    chl_median      REAL,
    tsi_median      REAL,
    turbidity_median REAL,
    trophic_class   TEXT,
    floating_ha     REAL,
    dry_ha          REAL,
    payload         TEXT NOT NULL,
    created         REAL NOT NULL,
    PRIMARY KEY (water_body_id, date)
);
CREATE INDEX IF NOT EXISTS obs_district ON observations(district, date);
CREATE INDEX IF NOT EXISTS obs_body ON observations(water_body_id, date);

CREATE TABLE IF NOT EXISTS field_measurements (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    water_body_id   TEXT,
    date            TEXT NOT NULL,
    source          TEXT,
    chl_a_mg_m3     REAL,
    secchi_m        REAL,
    turbidity_fnu   REAL,
    conductivity_us_cm REAL,
    mean_depth_m    REAL,
    notes           TEXT,
    created         REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS field_body ON field_measurements(water_body_id, date);

CREATE TABLE IF NOT EXISTS calibrations (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    scope           TEXT NOT NULL,
    parameter       TEXT NOT NULL,
    coeffs          TEXT NOT NULL,
    n_points        INTEGER NOT NULL,
    r2              REAL,
    rmse            REAL,
    active          INTEGER NOT NULL DEFAULT 0,
    created         REAL NOT NULL
);
"""


def _conn():
    # Resolved per call rather than at import: paths.ensure() seeds the
    # shipped observation history into the server's data root the first time
    # anything asks for it, and at import time that root may not exist yet.
    c = sqlite3.connect(paths.ensure("observations.sqlite"), timeout=30)
    c.row_factory = sqlite3.Row
    return c


def init():
    with _LOCK, _conn() as c:
        c.executescript(SCHEMA)


def save_observation(obs):
    """Store one observation. The overlay PNG is stripped - it is large and
    regenerating it is cheaper than carrying it in every row."""
    wb = obs.get("water_body") or {}
    m = obs.get("measurements") or {}
    a = obs.get("areas") or {}
    slim = {k: v for k, v in obs.items() if k != "overlay"}

    def med(key):
        return (m.get(key) or {}).get("median")

    with _LOCK, _conn() as c:
        c.execute(
            "INSERT OR REPLACE INTO observations (water_body_id, date, "
            "district, name, reportable, water_ha, chl_median, tsi_median, "
            "turbidity_median, trophic_class, floating_ha, dry_ha, payload, "
            "created) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (wb.get("id"), obs.get("date"), wb.get("district"), wb.get("name"),
             1 if obs.get("reportable") else 0, a.get("water_ha"),
             med("chlorophyll_a_mg_m3"), med("trophic_state_index"),
             med("turbidity_fnu"), obs.get("dominant_trophic_class"),
             a.get("floating_ha"), a.get("dry_or_encroached_ha"),
             json.dumps(slim), time.time()))


def get_observation(water_body_id, date):
    with _LOCK, _conn() as c:
        r = c.execute("SELECT payload FROM observations WHERE water_body_id=? "
                      "AND date=?", (water_body_id, date)).fetchone()
    return json.loads(r["payload"]) if r else None


def series(water_body_id):
    """Every stored observation for one water body, oldest first."""
    with _LOCK, _conn() as c:
        rows = c.execute(
            "SELECT date, reportable, water_ha, chl_median, tsi_median, "
            "turbidity_median, trophic_class, floating_ha, dry_ha "
            "FROM observations WHERE water_body_id=? ORDER BY date",
            (water_body_id,)).fetchall()
    return [dict(r) for r in rows]


def permanence(water_body_id):
    """Share of observed dates on which no water was found.

    This is the permanence measurement the suitability score needs. It is a
    direct observation, which is why it is one of the few numbers in this
    platform with no model behind it at all.
    """
    rows = series(water_body_id)
    if not rows:
        return {"observations": 0, "dry_share": None}
    dry = sum(1 for r in rows if not r["reportable"] or not (r["water_ha"] or 0))
    return {
        "observations": len(rows),
        "dry_dates": dry,
        "dry_share": round(dry / len(rows), 3),
        "first": rows[0]["date"],
        "last": rows[-1]["date"],
        "note": ("Measured, not modelled: the share of observed Sentinel-2 "
                 "passes on which this water body held no readable water. "
                 "Needs several dates spread across a year to mean anything - "
                 "%d on record." % len(rows)),
    }


def latest_per_body(district, limit=2000):
    """The most recent stored observation for each water body in a district."""
    with _LOCK, _conn() as c:
        rows = c.execute(
            "SELECT o.* FROM observations o JOIN (SELECT water_body_id, "
            "MAX(date) AS d FROM observations WHERE district=? GROUP BY "
            "water_body_id) m ON o.water_body_id=m.water_body_id AND "
            "o.date=m.d ORDER BY o.water_ha DESC LIMIT ?",
            (district, limit)).fetchall()
    return [dict(r) for r in rows]


# ---- field measurements --------------------------------------------------

def add_field(rec):
    with _LOCK, _conn() as c:
        cur = c.execute(
            "INSERT INTO field_measurements (water_body_id, date, source, "
            "chl_a_mg_m3, secchi_m, turbidity_fnu, conductivity_us_cm, "
            "mean_depth_m, notes, created) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (rec.get("water_body_id"), rec.get("date"), rec.get("source"),
             rec.get("chl_a_mg_m3"), rec.get("secchi_m"),
             rec.get("turbidity_fnu"), rec.get("conductivity_us_cm"),
             rec.get("mean_depth_m"), rec.get("notes"), time.time()))
        return cur.lastrowid


def field_for(water_body_id):
    with _LOCK, _conn() as c:
        rows = c.execute("SELECT * FROM field_measurements WHERE "
                         "water_body_id=? ORDER BY date",
                         (water_body_id,)).fetchall()
    return [dict(r) for r in rows]


def all_field():
    with _LOCK, _conn() as c:
        rows = c.execute("SELECT * FROM field_measurements ORDER BY date"
                         ).fetchall()
    return [dict(r) for r in rows]


def latest_conductivity(water_body_id):
    """Most recent field conductivity and depth, for the edaphic yield route."""
    with _LOCK, _conn() as c:
        r = c.execute(
            "SELECT conductivity_us_cm, mean_depth_m, date, source FROM "
            "field_measurements WHERE water_body_id=? AND "
            "conductivity_us_cm IS NOT NULL ORDER BY date DESC LIMIT 1",
            (water_body_id,)).fetchone()
    return dict(r) if r else None


# ---- calibrations --------------------------------------------------------

def save_calibration(scope, parameter, coeffs, n_points, r2, rmse,
                     activate=False):
    with _LOCK, _conn() as c:
        if activate:
            c.execute("UPDATE calibrations SET active=0 WHERE scope=? AND "
                      "parameter=?", (scope, parameter))
        cur = c.execute(
            "INSERT INTO calibrations (scope, parameter, coeffs, n_points, "
            "r2, rmse, active, created) VALUES (?,?,?,?,?,?,?,?)",
            (scope, parameter, json.dumps(list(coeffs)), n_points, r2, rmse,
             1 if activate else 0, time.time()))
        return cur.lastrowid


def active_calibration(scope, parameter):
    with _LOCK, _conn() as c:
        r = c.execute("SELECT * FROM calibrations WHERE scope=? AND "
                      "parameter=? AND active=1 ORDER BY created DESC LIMIT 1",
                      (scope, parameter)).fetchone()
    if not r:
        return None
    d = dict(r)
    d["coeffs"] = json.loads(d["coeffs"])
    return d


def list_calibrations():
    with _LOCK, _conn() as c:
        rows = c.execute("SELECT * FROM calibrations ORDER BY created DESC"
                         ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["coeffs"] = json.loads(d["coeffs"])
        out.append(d)
    return out
