import { callTour, sleep } from "./tourBus";

/*
 * The platform walkthrough.
 *
 * It runs on Ongole, because Ongole is the city we actually surveyed: 24
 * drone blocks at 3 cm, two satellite dates, elevation data, and every model
 * on the Mapping page trained or validated against it.
 *
 * On the Mapping page the tour shows the data rather than the controls: the
 * three images one after another, then the finished model runs one at a time
 * over their own image, each faded in while the map pulls back and closes in.
 * Everything drawn is a real finished run from the Model runs list.
 */

// Filled from the saved index when the tour starts, so a step states the
// number the model actually produced rather than one typed in months ago.
let BAKED = { runs: {} };

export async function loadBaked() {
    try {
        BAKED = await (await fetch("/tour/platform/index.json")).json();
    } catch { /* the steps fall back to "—" rather than to a made-up figure */ }
    return BAKED;
}



/** Pull the legends in too — the class shares are the interesting numbers. */
export async function loadLegends() {
    const ids = Object.keys(BAKED.runs || {});
    await Promise.all(ids.map(async (id) => {
        if (!BAKED.runs[id].legend) return;
        try {
            const d = await (await fetch(`/tour/platform/${id}.legend.json`)).json();
            BAKED.runs[id].legendRows = d.classes || [];
        } catch { /* a missing key costs chips, not the step */ }
    }));
    return BAKED;
}


const ONGOLE_DRONE = "layers:ongole:drone";

const ONGOLE_SAT = "layers:ongole:satellite";

/*
 * The Mapping part of the walkthrough shows the data, not the controls.
 *
 * No model is run and no panel is opened: the map is cleared of its cards,
 * and each image and then each result is brought in one at a time - faded up
 * from nearly transparent while the map pulls back over the whole 5 km area
 * and closes in again - so the viewer sees the ground first and then what was
 * found on it. Every result is a finished run from the Model runs list, drawn
 * through the same replay as a click in the rail.
 */
const CITY = [80.0359, 15.5027];          // the 5 km area every run covers
const CLOSE = [80.0372, 15.5034];         // a dense block inside it
// Closest the tour goes: zoom 19, where the scale bar reads about 20-30 m -
// close enough to check an outline against the roof under it.
const MAX_Z = 19;
// Where each result is worth looking at, from the densest part of the run
// itself - at 20-30 m across, a spot picked blind usually shows nothing.
const AT = {
    buildings: [80.02672, 15.50550],      // 58 buildings within 60 m
    roads: [80.05315, 15.52429],          // the densest junction
    water: [80.03313, 15.48440],          // the 35 ha tank
    bldchange: [80.02514, 15.48263],      // a cluster of new buildings
    green: [80.05553, 15.48409],          // green built over
};

const overlay = (v) => callTour("areaModel", "setOpacity", v);
// The layer's resting opacity - the panel's own default.
const SHOWN = 0.55;

/** Pull back over the whole area, pause, then close in on `close`. */
async function zoomOutIn(close = CLOSE, z = 16.6) {
    await callTour("mapping", "flyTo", CITY, 13.3);
    await sleep(3200);
    await callTour("mapping", "flyTo", close, Math.min(z, MAX_Z));
    await sleep(3000);
}

/*
 * Check the result against the ground: pan slowly round the block, then fade
 * the layer almost away so the buildings, roads or water under it show, hold
 * there, and bring it back.
 */
async function inspect(at, z) {
    const d = 0.00025;                    // about 27 m
    z = Math.min(z, MAX_Z);
    for (const [dx, dy] of [[d, 0], [d, d], [0, d], [0, 0]]) {
        await callTour("mapping", "flyTo", [at[0] + dx, at[1] + dy], z);
        await sleep(2600);
    }
    await ease(overlay, SHOWN, 0.06, 1800);
    await sleep(2600);
    await ease(overlay, 0.06, SHOWN, 1800);
    await sleep(1400);
}

/** Ease a value from `a` to `b`, calling `set(v)` along the way. */
async function ease(set, a, b, ms = 1400, steps = 14) {
    for (let i = 0; i <= steps; i++) {
        await set(a + (b - a) * (i / steps));
        await sleep(ms / steps);
    }
}

// Which image layer each date is, and the words its rail entry carries.
const DATES = {
    "2017": [ONGOLE_SAT, "2017"],
    "2022": [ONGOLE_DRONE, ""],          // the drone list's first image: the full mosaic
    "2026": [ONGOLE_SAT, "2026"],
};

/** Only this date's image on the map, faded in over whatever was there. */
async function showDate(date, ms = 1400) {
    const [scope, match] = DATES[date];
    await callTour(scope, "showEpoch", match, 0);
    await ease((v) => callTour(scope, "epochOpacity", match, v), 0, 1, ms);
    for (const [d, [sc, m]] of Object.entries(DATES)) {
        if (d !== date) await callTour(sc, "epochOpacity", m, 0);
    }
}

/** Draw a finished run and wait until it is on the map. */
async function showRun(task, match, category) {
    await callTour("areaModel", "setOpacity", 0.12);
    await callTour("runsRail", "open", category);
    await callTour("runsRail", "show", task, match);
    for (let i = 0; i < 120; i++) {
        const r = await callTour("areaModel", "result");
        if (r && r.task === task && (r.count > 0 || (r.legend || []).length)) return true;
        await sleep(1000);
    }
    return false;
}

/** One result: its image, the run drawn faint, the zoom, the fade up, then a
    slow look round with the layer faded away and back. */
const dataStep = ({ task, match, category, date, at = CLOSE, z = 18 }) => ([
    { run: async () => { await showDate(date, 1400); await sleep(900); await showRun(task, match, category); }, wait: 900 },
    { run: async () => { await zoomOutIn(at, z); }, wait: 600 },
    { run: async () => { await ease(overlay, 0.12, SHOWN, 2400); await sleep(2000); }, wait: 300 },
    { run: async () => { await inspect(at, z); }, wait: 300 },
]);

export const PLATFORM_STEPS = [
    // ── HOME ─────────────────────────────────────────────────────
    { id: "welcome", route: "/", target: '[data-tour="brand"]', title: "Welcome to Urbanly",
      desc: "This platform keeps an <strong>AI-maintained map of urban Andhra Pradesh</strong> — every building, road, water body and open plot, kept current from satellite and drone imagery. The tour will now operate the platform for you, exactly the way you would.",
      hold: 2600 },

    { id: "home-district", route: "/", target: '[data-tour="home-district"]', title: "Start on the Dashboard",
      desc: "The Home page opens on <strong>Ongole</strong>, with figures measured by the models themselves over 25 km² of the city — buildings, roads, open plots, water, and what changed between 2017 and 2026. The <strong>District dropdown</strong> focuses anywhere else; the mini-map flies there and every figure updates.",
      script: [{ sel: '[data-tour="home-district"]', select: "Guntur", wait: 2400 }], hold: 4000 },

    { id: "home-summary", route: "/", target: '[data-tour="home-summary"]', title: "Compare Districts at a Glance",
      desc: "The <strong>district-wise summary</strong> lines up properties, open plots, water bodies and detected changes side by side — which is how you spot where growth is fastest before deciding where to look.",
      script: [{ sel: '[data-tour="home-summary"]', silent: true, wait: 900 }], hold: 5200 },

    // ── MAPPING: getting to the ground ───────────────────────────
    { id: "map-intro", route: "/mapping", keepClear: '[data-tour="map-canvas"]', target: '[data-tour="map-canvas"]', title: "The Mapping Workspace",
      desc: "This is where everything the platform knows sits on one map. The <strong>layers rail</strong> on the left lists each image and every finished model run; for this part of the tour the map is shown on its own.",
      script: [{ run: async () => { await callTour("mapping", "bare", true); }, wait: 300 }],
      hold: 4200 },

    { id: "ongole-select", route: "/mapping", keepClear: '[data-tour="map-canvas"]', target: '[data-tour="map-district"]', title: "Ongole — the surveyed city",
      desc: "Ongole is where this platform was built and proven: <strong>24 drone blocks at 3 cm</strong>, two satellite dates, and elevation data over the same ground. The map is cleared of its panels for this part — only the imagery, and what the models found on it.",
      script: [{ run: async () => { await callTour("mapping", "bare", true); await callTour("areaModel", "clear"); }, wait: 300 },
               { sel: '[data-tour="map-district"] select', select: "Ongole",
                 run: async () => { await callTour("mapping", "waitIdle"); }, wait: 1400 }],
      hold: 3400 },

    // ── MAPPING: the three images ───────────────────────────────
    { id: "img-2017", route: "/mapping", keepClear: '[data-tour="map-canvas"]', target: '[data-tour="map-canvas"]', title: "2017 — satellite, 30 cm",
      desc: "The earliest picture: a <strong>2017 satellite image</strong> of the same ground, at 30 cm. Everything the platform says changed is measured from here.",
      script: [
          { run: async () => { await showDate("2017"); }, wait: 300 },
          { run: async () => { await zoomOutIn(); }, wait: 300 },
      ], hold: 3600 },

    { id: "img-2022", route: "/mapping", keepClear: '[data-tour="map-canvas"]', target: '[data-tour="map-canvas"]', title: "2022 — drone survey, 3 cm",
      desc: "The <strong>drone survey</strong>: 3 cm, ten times sharper — every roof, wall and parked car. A 42.7 GB mosaic, streamed as map tiles rather than downloaded.",
      script: [
          { run: async () => { await showDate("2022", 1800); }, wait: 300 },
          { run: async () => { await zoomOutIn(AT.buildings, MAX_Z); await sleep(1500); }, wait: 300 },
      ], hold: 3600 },

    { id: "img-2026", route: "/mapping", keepClear: '[data-tour="map-canvas"]', target: '[data-tour="map-canvas"]', title: "2026 — satellite, 30 cm",
      desc: "The latest picture, <strong>2026 satellite</strong>. Watch the same block fill in: what was open ground in 2017 is built on now.",
      script: [
          { run: async () => { await showDate("2017", 600); await sleep(800); await showDate("2026", 2200); }, wait: 300 },
          { run: async () => { await zoomOutIn(); }, wait: 300 },
      ], hold: 3600 },

    // ── MAPPING: what the models found, one at a time ───────────
    { id: "d-buildings", route: "/mapping", keepClear: '[data-tour="map-canvas"]', target: '[data-tour="map-canvas"]', title: "Buildings — 2022 drone",
      desc: "Every building as its <strong>own outline</strong>, each in its own colour, so houses sharing a wall stay separate. Each outline was checked against the drone image and straightened to its roof.",
      script: dataStep({ task: "hisup", match: "drone", category: "Buildings", date: "2022", at: AT.buildings, z: MAX_Z }), hold: 5200 },

    { id: "d-roads", route: "/mapping", keepClear: '[data-tour="map-canvas"]', target: '[data-tour="map-canvas"]', title: "Roads — 2022 drone",
      desc: "The <strong>road network</strong> as carriageway and centreline, with a measured width on every segment.",
      script: dataStep({ task: "roadnet", match: "drone", category: "Roads", date: "2022", at: AT.roads, z: 18.4 }), hold: 5200 },

    { id: "d-landuse", route: "/mapping", keepClear: '[data-tour="map-canvas"]', target: '[data-tour="map-canvas"]', title: "Land use — 2026 satellite",
      desc: "Every pixel <strong>classified</strong> — buildings, roads, trees, crops, scrub, bare ground and water.",
      script: dataStep({ task: "landcover", match: "2026", category: "Land use", date: "2026", at: AT.buildings, z: 17.6 }), hold: 5200 },

    { id: "d-water", route: "/mapping", keepClear: '[data-tour="map-canvas"]', target: '[data-tour="map-canvas"]', title: "Water bodies — 2026 satellite",
      desc: "<strong>Open water</strong> — tanks, ponds and channels — one outline per water body.",
      script: dataStep({ task: "water", match: "2026", category: "Water bodies", date: "2026", at: AT.water, z: 16.8 }), hold: 5200 },

    { id: "d-waterquality", route: "/mapping", keepClear: '[data-tour="map-canvas"]', target: '[data-tour="map-canvas"]', title: "Water quality — Sentinel-2",
      desc: "The same water <strong>graded</strong> from clear to very poor, from how turbid and how green it reads in Sentinel-2 at 10 m.",
      script: dataStep({ task: "waterquality", match: "", category: "Water quality", date: "2026", at: AT.water, z: 16.8 }), hold: 5200 },

    { id: "d-bldchange", route: "/mapping", keepClear: '[data-tour="map-canvas"]', target: '[data-tour="map-canvas"]', title: "Building change — 2017 → 2026",
      desc: "Buildings matched one by one across the two dates: <strong>new</strong>, <strong>demolished</strong>, grown, shrunk, rebuilt, or standing unchanged.",
      script: dataStep({ task: "buildingchange", match: "2017", category: "Building change", date: "2026", at: AT.bldchange, z: 18.6 }), hold: 5200 },

    { id: "d-green", route: "/mapping", keepClear: '[data-tour="map-canvas"]', target: '[data-tour="map-canvas"]', title: "Green cover change — 2017 → 2026",
      desc: "Green <strong>built over</strong> kept apart from green that only went bare — the first is permanent, the second a season.",
      script: [...dataStep({ task: "vegchange", match: "2017", category: "Green cover change", date: "2026", at: AT.green, z: 17.8 }),
               { run: async () => { await zoomOutIn(CLOSE, 13.6); }, wait: 300 }],
      hold: 5200 },

    // ── ANALYSIS ─────────────────────────────────────────────────
    { id: "upload-intro", route: "/upload", target: '[data-tour="atype-buildings"]', title: "Analysis — bring your own imagery",
      desc: "Everything so far was our survey. This page runs the same models on <strong>whatever you upload</strong> — satellite or drone, up to 500 MB: building footprints, land use, road damage, and the two-date comparisons.",
      script: [
          { sel: '[data-tour="atype-buildings"]', click: true, wait: 900 },
      ], hold: 5200 },

    { id: "export", route: "/upload", target: '[data-tour="export-row"]', title: "Export in any GIS format",
      desc: "A result is not locked to a picture. <strong>GeoJSON</strong>, <strong>Shapefile</strong>, <strong>GeoPackage</strong>, <strong>CSV</strong> with real m², and <strong>GeoTIFF</strong> with its own colour table — all of it opens directly in QGIS or ArcGIS.",
      hold: 6000 },

    // ── DATA LOGS ────────────────────────────────────────────────
    { id: "datalogs", route: "/datalogs", target: '[data-tour="datalogs"]', title: "Data Logs — the audit trail",
      desc: "Every job is recorded: which model, which imagery, which area, when, and what it returned. <strong>Model runs</strong> here can be searched and filtered by model, image and date, exported, and opened back on the map in one click. A change layer nobody can trace is a change layer nobody will sign off, so <strong>provenance travels with the result</strong>.",
      hold: 6000 },

    // ── REPORTS ──────────────────────────────────────────────────
    { id: "dss-config", route: "/dss", target: '[data-tour="dss-form"]', title: "Reports — from analysis to a document",
      desc: "Pick the <strong>district</strong>, set the <strong>reporting period</strong>, tick the <strong>data types</strong>. Watch each field fill.",
      script: [
          { sel: '[data-tour="dss-district"] select', select: "Guntur", wait: 1200 },
          { sel: '[data-tour="dss-dates"] > div:nth-child(1) input', input: new Date(Date.now() - 90 * 86400000).toISOString().slice(0, 10), wait: 900 },
          { sel: '[data-tour="dss-dates"] > div:nth-child(2) input', input: new Date().toISOString().slice(0, 10), wait: 900 },
          { sel: '[data-tour="dss-datatypes"] label', click: true, wait: 1000 },
      ], hold: 4000 },

    { id: "dss-generate", route: "/dss", target: '[data-tour="dss-generate"]', title: "Generate the report",
      desc: "<strong>Generate Report</strong> compiles the live statistics into a summary — counts, detected change and governance notes — ready to export as a print-ready PDF for ULB officials.",
      script: [{ sel: '[data-tour="dss-generate"]', click: true, wait: 1400 }],
      waitFor: { check: () => /Report Summary/i.test(document.body.textContent), timeout: 30000 },
      hold: 5000 },

    { id: "done", route: "/dss", target: '[data-tour="brand"]', title: "That is the whole workflow",
      desc: "Dashboard → the surveyed city → three images of it → what the models found, one layer at a time → your own imagery → the audit trail → a signed report. <strong>Now it is yours to explore.</strong> Replay this any time from <strong>Guide</strong> in the top bar.",
      hold: 6500 },
];
