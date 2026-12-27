/*
 * Inland water: client for the /inland-water endpoints.
 *
 * These live only on the GPU server, so every call goes through gpuOnlyFetch
 * rather than modelFetch. The Hugging Face Space has no such routes, and a
 * silent fallback would turn "no node is up" into a 404 that reads like a
 * bug. Failing honestly is the whole point of this feature, so the transport
 * behaves the same way.
 *
 * Nothing here needs a GPU. It is served from that host because that is
 * where sentinel.py and the Copernicus credentials already are.
 */
import { gpuOnlyFetch } from "./modelApi";

/** GPU_OFFLINE is thrown by gpuOnlyFetch itself; keep it recognisable. */
export const OFFLINE = "GPU_OFFLINE";

async function get(path) {
    const r = await gpuOnlyFetch(path, { cache: "no-store" });
    if (!r.ok) {
        let detail = "";
        try { detail = (await r.json())?.detail || ""; } catch { /* no body */ }
        const e = new Error(detail || `${r.status} ${r.statusText}`);
        e.status = r.status;
        throw e;
    }
    return r.json();
}

async function post(path, body) {
    const r = await gpuOnlyFetch(path, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
    });
    if (!r.ok) {
        let detail = "";
        try { detail = (await r.json())?.detail || ""; } catch { /* no body */ }
        const e = new Error(detail || `${r.status} ${r.statusText}`);
        e.status = r.status;
        throw e;
    }
    return r.json();
}

export const iwHealth = () => get("/inland-water/health");
export const iwDistricts = () => get("/inland-water/districts");
export const iwReliability = () => get("/inland-water/reliability");
export const iwCitations = () => get("/inland-water/citations");

/*
 * The inventory is the one big payload: Ahmedabad alone is 1,678 standing
 * polygons, about 2.3 MB of GeoJSON. It is fetched once per district and
 * held in the page, because every filter the rail offers (area, named,
 * category) is a predicate over features we already have — round-tripping
 * for those would be slower and would put the map a frame behind the slider.
 */
export const iwInventory = (district, { category = "standing", minAreaHa = 0, namedOnly = false } = {}) =>
    get(`/inland-water/inventory/${district}?category=${category}`
        + `&min_area_ha=${minAreaHa}&named_only=${namedOnly ? "true" : "false"}`);

export const iwSummary = (district) => get(`/inland-water/inventory/${district}/summary`);

export const iwDates = (district, id, start, end, maxcc = 40) =>
    get(`/inland-water/dates/${district}/${encodeURIComponent(id)}`
        + `?start=${start}&end=${end}&maxcc=${maxcc}`);

export const iwObserve = (payload) => post("/inland-water/observe", payload);

/* Which bodies have been surveyed, and what they last read. Compact on
 * purpose — it paints the whole district, including the grey. */
export const iwObserved = (district) => get(`/inland-water/observed/${district}`);

export const iwSeries = (id) => get(`/inland-water/series/${encodeURIComponent(id)}`);

export const iwSuitability = (district, intervention = "stocking") =>
    get(`/inland-water/suitability/${district}?intervention=${intervention}`);

export const iwField = (payload) => post("/inland-water/field", payload);
export const iwFieldFor = (id) => get(`/inland-water/field/${encodeURIComponent(id)}`);

export const iwCalibration = () => get("/inland-water/calibrate");
export const iwAdopt = (confirm = false) => post("/inland-water/calibrate/adopt", { confirm });

/* ── presentation helpers, shared by the panel and the map ────── */

/*
 * Trophic colours, copied from retrieval.TROPHIC_CLASSES on the server.
 *
 * They have to be the server's exact values, not a palette picked to suit
 * the dark theme. The pixel overlay is rendered server-side in these
 * colours, and a first version of this file used its own ramp — so the same
 * eutrophic lake was amber as a polygon and pale yellow as a raster, on one
 * screen, with one legend. Two palettes for one concept is a reading error
 * waiting to happen.
 */
export const TROPHIC_COLOUR = {
    oligotrophic: "#2B83BA",
    mesotrophic: "#80BFAB",
    eutrophic: "#FFFFBF",
    hypereutrophic: "#D7191C",
};

export function trophicColour(cls) {
    return TROPHIC_COLOUR[String(cls || "").toLowerCase()] || "#64748B";
}

/*
 * Plain English for every technical term this feature puts on screen.
 *
 * The limnology vocabulary is correct and it is what a reviewer or a
 * fisheries scientist expects to see, so the precise term stays as the
 * label. But a district fisheries officer reading "hypereutrophic" learns
 * nothing from it, and a platform that makes its reader feel ignorant is not
 * a platform they will use. Both go on screen: the term, and what it means
 * for fish, in one line.
 */
export const TROPHIC_MEANING = {
    oligotrophic: {
        short: "very clear water",
        plain: "Very clear, low in nutrients. Little natural fish food, so yields stay low without feeding.",
    },
    mesotrophic: {
        short: "moderately productive",
        plain: "Moderately productive — the healthiest natural balance for fish. Good food supply with little oxygen risk.",
    },
    eutrophic: {
        short: "nutrient-rich, green water",
        plain: "Nutrient-rich and green with algae. Strong natural fish food and high yield potential; worth watching oxygen overnight.",
    },
    hypereutrophic: {
        short: "algal bloom conditions",
        plain: "Bloom conditions — extremely nutrient-rich. The highest natural food supply, and the highest risk of a night-time oxygen crash.",
    },
};

export function trophicMeaning(cls) {
    return TROPHIC_MEANING[String(cls || "").toLowerCase()] || null;
}

/** One line of plain English for each measurement the panel reports. */
export const GLOSSARY = {
    chlorophyll_a: "How much algae the water is carrying. Algae is the base of the fish food chain, so this is the single most useful thing a satellite can measure here.",
    turbidity: "How cloudy the water is with suspended silt. High silt shades out algae and clogs gills.",
    tsi: "A single 0–100 score for how productive the water is, calculated from the chlorophyll reading.",
    secchi: "How deep a white disc would stay visible — the standard field measure of water clarity.",
    ndci: "The red-edge band ratio the chlorophyll figure is calculated from. Shown so the number can be traced back to the imagery.",
    gpp: "How fast the water grows new plant matter each day. This is the engine that ultimately produces fish.",
    mei: "Conductivity divided by mean depth — the standard Indian index for predicting how many kilos of fish a water body can yield.",
    yield_potential: "Kilos of fish per hectare per year this water body can sustain, from published Indian reservoir regressions.",
    stocking: "How many fingerlings to release per hectare to realise that yield.",
    permanence: "How often this water body actually held water across the dates we have observed. Measured directly, with no model involved.",
    water_extent: "The area holding open water on this date, against the full area mapped in the inventory.",
};

/** Verdict → a Pill tone the UI kit already knows. */
export function verdictTone(verdict) {
    const v = String(verdict || "").toLowerCase();
    if (v.includes("no water")) return "danger";
    if (v.includes("reliable") || v.includes("good")) return "ok";
    if (v.includes("indicative") || v.includes("marginal")) return "warn";
    return undefined;
}

/** A yyyy-mm window ending today, for the date search. */
export function defaultWindow(months = 3) {
    const end = new Date();
    const start = new Date(end);
    start.setMonth(start.getMonth() - months);
    const iso = (d) => d.toISOString().slice(0, 10);
    return { start: iso(start), end: iso(end) };
}

/* ── field floaters ──────────────────────────────────────────── */

/*
 * The in-water half of the measurement: a moored LoRaWAN sensor buoy.
 *
 * Every one of these responses carries `simulated: true` and a
 * `disclaimer`, and the UI is required to surface both. No floater is
 * deployed yet; the readings are generated from the platform's own
 * Sentinel-2 measurement of the same water body plus a published diel
 * oxygen model, so the validation panel compares a real number against a
 * traceable one rather than against an invented one. See
 * gpu-server/app/inlandwater/floaters.py for the model and its citations.
 */
export const iwFloaters = (district) =>
    get(`/inland-water/floaters${district ? `?district=${district}` : ""}`);

export const iwFloaterSite = (id) =>
    get(`/inland-water/floaters/site/${encodeURIComponent(id)}`);

export const iwFloaterSeries = (floaterId, hours = 48) =>
    get(`/inland-water/floaters/series/${encodeURIComponent(floaterId)}?hours=${hours}`);

export const iwFloaterValidation = (id) =>
    get(`/inland-water/floaters/validation/${encodeURIComponent(id)}`);

/** One line of plain English per floater sensor. */
export const SENSOR_MEANING = {
    do_mg_l: "Dissolved oxygen — the gas fish breathe. Below 4 mg/L a water body fails the CPCB fisheries standard; below 3 mg/L carp are in acute distress. It cannot be measured from orbit at all.",
    ph: "How acidic or alkaline the water is. A bloom strips dissolved CO₂ by day and pushes pH up, then respiration drags it back overnight — so a wide daily pH swing is itself a bloom diagnostic.",
    turbidity_ntu: "Cloudiness from suspended silt, measured in the water. This is the one parameter the satellite also measures, which is what makes a direct accuracy check possible.",
    tds_ppm: "Total dissolved solids. Divided by 0.64 it is conductivity, which is the exact field input the fish-yield route otherwise asks someone to collect by hand.",
    temp_c: "Water temperature. It sets how much oxygen the water can hold at all — warm water holds less, which is why a summer night is more dangerous than a winter one.",
    battery_pct: "Solar charge state. The buoy is expected to hold above 58% through a December night.",
    rssi_dbm: "LoRaWAN signal strength at the gateway. Weakening signal is the first sign a buoy has drifted or been tampered with.",
};

/** Floater pin colour: by oxygen against the CPCB thresholds. */
export function floaterTone(doMgL) {
    if (doMgL == null) return "#64748B";
    if (doMgL < 3.0) return "#D7191C";
    if (doMgL < 4.0) return "#F08C2E";
    if (doMgL < 6.0) return "#FFFFBF";
    return "#2BBA8A";
}
