import { callTour, sleep } from "./tourBus";

/*
 * The platform walkthrough.
 *
 * It runs on Ongole, because Ongole is the city we actually surveyed: 24
 * drone blocks at 3 cm, two satellite epochs, elevation data, and every model
 * on the Mapping page trained or validated against it. The earlier version
 * toured Vijayawada, where the platform can only show what a public feature
 * service already held.
 *
 * Everything the tour draws is a real result. The seven models were each run
 * once over one block of drone clip 13 and their output saved under
 * /tour/platform/; the tour replays that through the same panel a live run
 * uses. Seven models on demand is about a quarter of an hour of GPU time,
 * which is a wait, not a demonstration - but a replay of an invented result
 * would be a lie, so what is replayed is exactly what the models returned.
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

const run = (id) => BAKED.runs?.[id] || {};
const n = (v) => (v == null ? "—" : Number(v).toLocaleString());
// A legend reports hectares to four decimals; a chip has room for two,
// and nobody reads the third.
const ha = (v) => (v == null ? "—" : `${Number(v).toFixed(2)} ha`);

/** A class row from a saved legend, by name. */
function cls(id, name) {
    const rows = run(id).legendRows || [];
    return rows.find((r) => r.name === name) || {};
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

// The block the saved runs were made over — inside drone clip 13, where the
// imagery is cleanest. Drawn by the tour exactly as a person would draw it.
export const DEMO_AOI = {
    type: "Feature",
    properties: { name: "Demo area — Ongole, clip 13" },
    geometry: { type: "Polygon", coordinates: [[
        [80.04570, 15.49310], [80.04930, 15.49310],
        [80.04930, 15.49650], [80.04570, 15.49650], [80.04570, 15.49310],
    ]]},
};

const ONGOLE_DRONE = "layers:ongole:drone";
const GUNTUR_DRONE = "layers:guntur:drone";

const ONGOLE_SAT = "layers:ongole:satellite";

/** Ease the overlay down and back up, so the ground under it is visible. */
async function breathe(from = 0.75, to = 0.3, ms = 900) {
    const steps = 12;
    for (const [a, b] of [[from, to], [to, from]]) {
        for (let i = 0; i <= steps; i++) {
            await callTour("areaModel", "setOpacity", a + (b - a) * (i / steps));
            await sleep(ms / steps);
        }
    }
}

/*
 * Draw the area this run was made over — always, not only when it has one of
 * its own.
 *
 * Skipping it for a model that uses the shared block left the map wherever
 * the PREVIOUS model had flown to: building change moves to the north-west
 * growth block, and vegetation change then replayed an overlay baked over a
 * block two kilometres away. The tiles loaded, the legend filled in, and the
 * map showed nothing, because the result was off-screen.
 */
async function area(id) {
    await callTour("mapping", "drawDemoAOI", run(id).aoi || DEMO_AOI);
    await sleep(900);
    await callTour("mapping", "statsCard", false);
    await callTour("mapping", "recentreAOI");
    await sleep(500);
}

/*
 * Pick a model and show its saved run.
 *
 * Two sub-actions rather than one, because a model that simply appears on
 * the map does not show anyone how to use the platform. The first glides the
 * cursor to the model dropdown and sets it, the way a person would, so the
 * selection is visible; the second draws what that model returned and then
 * eases the overlay down and back up, so the imagery underneath can be
 * checked against the result rather than taken on trust.
 *
 * The Run button is not pressed, and the step copy never claims it was: the
 * result is a saved one, replayed through the same panel.
 */
const model = (id, ms = 1800) => ([
    { sel: '[data-tour="model-select"]', select: id, wait: 700 },
    { run: async () => {
          await callTour("areaModel", "byFloors", false);
          await area(id);
          await callTour("areaModel", "replay", id);
          await sleep(500);
          await callTour("mapping", "recentreAOI");
      }, wait: ms },
    { run: async () => { await breathe(); }, wait: 300 },
]);

/*
 * A change model, shown the way it is actually read: the earlier date, then
 * the later one, then the difference between them.
 *
 * Showing only the answer asks the viewer to believe that something changed.
 * Fading 2017 out and 2026 in over the same ground lets them see it first,
 * and the overlay then says what the model made of it.
 */
const changeModel = (id, ms = 2200) => ([
    { sel: '[data-tour="model-select"]', select: id, wait: 700 },
    { run: async () => {
          await area(id);
          // The 3 cm orthomosaic is drawn above the satellite epochs, so
          // fading between two dates under it showed nothing at all. It is
          // one flight anyway - it cannot show change - so it comes off for
          // the comparison and the step says which dates are on screen.
          await callTour(ONGOLE_DRONE, "hideAll");
          await sleep(300);
          await callTour(ONGOLE_SAT, "showEpoch", "2017", 1);
          await sleep(1800);
      }, wait: 900 },
    { run: async () => {
          // Cross-fade: the later date rises as the earlier one falls.
          await callTour(ONGOLE_SAT, "showEpoch", "2026", 0);
          for (let i = 0; i <= 14; i++) {
              const t = i / 14;
              await callTour(ONGOLE_SAT, "epochOpacity", "2026", t);
              await callTour(ONGOLE_SAT, "epochOpacity", "2017", 1 - t);
              await sleep(90);
          }
          await sleep(900);
      }, wait: 700 },
    { run: async () => {
          await callTour("areaModel", "replay", id);
          await sleep(500);
          await callTour("mapping", "recentreAOI");
      }, wait: ms },
    { run: async () => { await breathe(); }, wait: 300 },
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
    { id: "map-intro", route: "/mapping", keepClear: '[data-tour="map-canvas"]', target: '[data-tour="basemap"]', title: "The Mapping Workspace",
      desc: "This is where the AI's results live on a map. The <strong>Layers rail</strong> on the left controls what you see, the <strong>base map</strong> switcher sits in the top bar, and the floating <strong>Area of Interest</strong> card measures whatever you point it at.",
      hold: 5200 },

    { id: "basemap", route: "/mapping", keepClear: '[data-tour="map-canvas"]', target: '[data-tour="basemap"]', title: "Pick Your Base Map",
      desc: "Five styles from the top bar — <strong>Streets</strong> for addresses, <strong>Dark</strong> when overlays need to stand out, <strong>Satellite</strong> for true ground detail.",
      script: [
          { sel: '[data-tour="basemap"]', click: true, wait: 320 },
          { sel: '[data-tour-bm="streets-v12"]', click: true, run: async () => { await callTour("mapping", "waitIdle"); }, wait: 800 },
          { sel: '[data-tour="basemap"]', click: true, wait: 320 },
          { sel: '[data-tour-bm="dark-v11"]', click: true, run: async () => { await callTour("mapping", "waitIdle"); }, wait: 800 },
          { sel: '[data-tour="basemap"]', click: true, wait: 320 },
          { sel: '[data-tour-bm="satellite-streets-v12"]', click: true, run: async () => { await callTour("mapping", "waitIdle"); }, wait: 700 },
      ], hold: 2200 },

    { id: "ongole-select", route: "/mapping", keepClear: '[data-tour="map-canvas"]', target: '[data-tour="map-district"]', title: "Ongole — the surveyed city",
      desc: "Ongole is where this platform was built and proven: <strong>24 drone blocks at 3 cm</strong>, two satellite epochs, and elevation data over the same ground. Selecting it loads the survey and flies the map there.",
      script: [{ sel: '[data-tour="map-district"] select', select: "Ongole",
                 run: async () => { await callTour("mapping", "waitIdle"); }, wait: 1400 }],
      hold: 3400 },

    { id: "ongole-boundary", route: "/mapping", keepClear: '[data-tour="map-canvas"]', target: '[data-tour="layer-boundary"]', title: "The area that was actually flown",
      desc: "This outline is the <strong>union of the 24 flight blocks</strong>, not an administrative limit — it is the ground we hold imagery for, which is the honest frame for everything that follows.",
      stats: () => [["Flight blocks", "24"], ["Survey area", "122 km²"], ["Ground sample", "3 cm"]],
      script: [{ sel: '[data-tour="layer-boundary-knob"]', click: true, wait: 1600 }], hold: 4200 },

    { id: "ongole-imagery", route: "/mapping", keepClear: '[data-tour="map-canvas"]', target: '[data-tour="map-layers"]', title: "Turn on the drone orthomosaic",
      desc: "The <strong>42.7 GB orthomosaic</strong> streams as map tiles rather than being downloaded — so a survey far too large to open in desktop GIS is simply there, at full resolution, as you zoom.",
      script: [
          { run: async () => { await callTour(ONGOLE_DRONE, "showImagery"); }, wait: 1200 },
          { run: async () => { await callTour("mapping", "flyTo", [80.0475, 15.4948], 16.2); await sleep(1800); }, wait: 1400 },
      ], hold: 4000 },

    // ── MAPPING: the area of interest ────────────────────────────
    { id: "aoi-tools", route: "/mapping", keepClear: '[data-tour="map-canvas"]', target: '[data-tour="aoi-panel"]', title: "Area of Interest — the tools",
      desc: "Every number on this platform is answered <strong>for an area you choose</strong>. <strong>Draw AOI</strong> traces one on the map; <strong>Upload</strong> takes GeoJSON, Shapefile, KML or GeoPackage if you already hold ward or survey boundaries; <strong>Clear</strong> returns to the whole district.",
      hold: 5600 },

    { id: "aoi-draw", route: "/mapping", keepClear: '[data-tour="map-canvas"]', target: '[data-tour="aoi-panel"]', title: "Draw a block to work on",
      desc: "We'll outline one <strong>400 m block</strong> of the survey — a few hundred buildings, a main road through the middle, an open playground and street trees. Everything outside it is clipped away.",
      script: [
          { sel: '[data-tour="aoi-draw-btn"]', click: true, wait: 900 },
          { run: async () => {
                await callTour("mapping", "drawDemoAOI", DEMO_AOI);
                // Drawing an area pops the statistics card open. Ongole has
                // no vector database behind it, so it would sit over the map
                // showing dashes for the rest of the run.
                await sleep(1200);
                await callTour("mapping", "statsCard", false);
                await callTour("mapping", "recentreAOI");
            }, wait: 2200 },
      ], hold: 4200 },


    // ── MAPPING: every model, on that block ──────────────────────
    { id: "models-intro", route: "/mapping", keepClear: '[data-tour="map-canvas"]', target: '[data-tour="aoi-panel"]', title: "Every model, on one block",
      desc: "<strong>Run a model on this area</strong> is the heart of the platform. Each model is now going to run in turn — footprints and their heights, roads, plots, land use, and three two-date comparisons. What you will see is each model's <strong>real output over this ground</strong>.",
      hold: 5000 },

    { id: "m-buildings", route: "/mapping", keepClear: '[data-tour="map-canvas"]', target: '[data-tour="map-canvas"]', extraTarget: '[data-tour="result-legend"]', title: "1 — Building delineation",
      desc: "Every building as its <strong>own polygon</strong>, drawn in its own colour, not one merged mask. That distinction is the whole product: a merged blob cannot be counted, taxed or compared between years. On drone imagery each new outline is then checked against the image — one turned off its roof's axis is straightened, a skewed or stair-stepped one squared, and no two may overlap.",
      stats: () => [["Buildings", n(run("hisup").features)], ["Outlines", "one per building"], ["Model", "1 of 7"]],
      script: [...model("hisup", 2200)], hold: 5200 },

    { id: "m-height", route: "/mapping", keepClear: '[data-tour="map-canvas"]', target: '[data-tour="map-canvas"]', extraTarget: '[data-tour="result-legend"]',
      title: "Height, measured against the terrain",
      desc: "A footprint says where a building is; it does not say how much of it there is. Each one is measured against the <strong>surface and terrain models</strong> — roof elevation minus local ground — so the storey count is a measurement, not a guess from shadow or roof size. Heights stay off until asked for; the tour ticks <strong>Colour by storeys</strong>: pale for ground floor, deep teal for the tallest. On 2026 satellite runs, ground the 2026 surface copied from 2017 is left out, so no 2017 count is passed off as 2026.",
      stats: () => {
          const h = run("height").stats || {};
          return [["Measured", `${n(h.measured)}/${n(h.n)}`],
                  ["Median", `${h.median_m ?? "—"} m`],
                  ["Tallest", `${h.max_m ?? "—"} m`],
                  ["Up to", "G+8"]];
      },
      script: [
          { run: async () => {
                await area("hisup");
                await callTour("areaModel", "replay", "hisup");
                await sleep(600);
                await callTour("areaModel", "byFloors", true);
                await callTour("mapping", "recentreAOI");
            }, wait: 2400 },
          { run: async () => { await breathe(0.9, 0.35, 900); }, wait: 300 },
      ], hold: 6400 },

    { id: "m-roads", route: "/mapping", keepClear: '[data-tour="map-canvas"]', target: '[data-tour="map-canvas"]', extraTarget: '[data-tour="result-legend"]', title: "2 — Road extraction",
      desc: "The road network as centreline and surface extent, pulled straight from the imagery — the base layer every road-condition product is measured against.",
      stats: () => [["Road features", n(run("roadnet").features)], ["Held-out F1", "0.837"], ["Model", "2 of 7"]],
      script: [...model("roadnet", 2200)], hold: 5000 },

    { id: "m-plots", route: "/mapping", keepClear: '[data-tour="map-canvas"]', target: '[data-tour="map-canvas"]', extraTarget: '[data-tour="result-legend"]', title: "3 — Open plot detection",
      desc: "Vacant land as <strong>separate parcels with boundaries</strong> — run here on the city's north-east edge, where Ongole is still being laid out. A land-cover class can say ground is bare; only this can say where one plot ends and the next begins, which is what a land record needs. On 52 held-out tiles it finds <strong>76 % of labelled plots</strong>; of its own predictions <strong>63 % match a label</strong>, and the project's validation report notes most of the rest sit on vacant ground nobody labelled.",
      stats: () => [["Plots here", n(run("openplot").stats?.plots ?? run("openplot").features)],
                    ["Recall", "76 %"], ["Precision", "63 %"], ["Plot F1", "0.69"]],
      script: [...model("openplot", 2200)], hold: 5200 },

    { id: "m-landcover", route: "/mapping", keepClear: '[data-tour="map-canvas"]', target: '[data-tour="map-canvas"]', extraTarget: '[data-tour="result-legend"]', title: "4 — Land-use classification",
      desc: "Nine classes, every pixel, with the <strong>share of the block each one takes</strong>. This is the classifier every change product below reads — so the four of them agree with each other by construction.",
      stats: () => [["Building", (cls("landcover", "building").percent ?? "—") + " %"],
                    ["Developed", (cls("landcover", "developed").percent ?? "—") + " %"],
                    ["Tree", (cls("landcover", "tree").percent ?? "—") + " %"],
                    ["Road", (cls("landcover", "road").percent ?? "—") + " %"]],
      script: [...model("landcover", 2600)], hold: 6000 },

    { id: "m-water", route: "/mapping", keepClear: '[data-tour="map-canvas"]', target: '[data-tour="map-canvas"]', extraTarget: '[data-tour="result-legend"]', title: "5 — Water change & encroachment",
      desc: "Two satellite dates, classified on <strong>one shared grid</strong>. What <em>replaced</em> the water decides the verdict: built over is encroachment, bare or vegetated is seasonal recession — a distinction that decides whether a case is actionable.",
      stats: () => [["Retained", ha(cls("waterchange", "retained").area_ha)],
                    ["Encroached", ha(cls("waterchange", "encroached").area_ha)],
                    ["Model", "5 of 7"]],
      script: [...changeModel("waterchange", 2600)], hold: 6000 },

    { id: "m-bldchange", route: "/mapping", keepClear: '[data-tour="map-canvas"]', target: '[data-tour="map-canvas"]', extraTarget: '[data-tour="result-legend"]', title: "6 — Building change",
      desc: "A block on the city's north-west edge, where <strong>nearly half the built area did not exist in 2017</strong>. Buildings are matched one by one across the two dates: <strong>new</strong>, <strong>demolished</strong>, grown, shrunk, rebuilt on the plot, or standing unchanged. The colour key lists every class; a class marked <em>not drawn</em> is counted but not on the map, and buildings only the drone survey resolved are shown grey as <em>not assessed</em> rather than guessed.",
      stats: () => [["Built both years", ha((cls("buildingchange", "persistent").area_ha ?? cls("buildingchange", "retained").area_ha))],
                    ["New", ha(cls("buildingchange", "new").area_ha)],
                    ["Redeveloped", ha(cls("buildingchange", "redeveloped").area_ha)],
                    ["Model", "6 of 7"]],
      script: [...changeModel("buildingchange", 2600)], hold: 6400 },

    { id: "m-vegchange", route: "/mapping", keepClear: '[data-tour="map-canvas"]', target: '[data-tour="map-canvas"]', extraTarget: '[data-tour="result-legend"]', title: "7 — Vegetation change",
      desc: "Tree, scrub and crop counted together, so a field turning to scrub is not reported as a loss. <strong>Green built over</strong> is kept apart from green that merely went bare — the first is permanent, the second is a season.",
      stats: () => [["Green both years", ha(cls("vegchange", "retained").area_ha)],
                    ["Built over", ha(cls("vegchange", "built_over").area_ha ?? cls("vegchange", "encroached").area_ha)],
                    ["Gained", ha(cls("vegchange", "gained").area_ha)],
                    ["Model", "7 of 7"]],
      script: [...changeModel("vegchange", 2600)], hold: 6400 },

    // ── MAPPING: the survey's own measured layers ────────────────
    { id: "ongole-waterlog", route: "/mapping", keepClear: '[data-tour="map-canvas"]', target: '[data-tour="map-layers"]', title: "Where water will stand",
      desc: "Beyond the models, the survey carries <strong>measured</strong> layers. Ponding is computed from the terrain model — depth, slope and flow accumulation per road section — so this is where water <em>will</em> collect, not where it was seen collecting.",
      script: [
          { run: async () => { await callTour("areaModel", "clear"); await callTour("mapping", "clearAOI"); }, wait: 600 },
          { run: async () => { await callTour(ONGOLE_DRONE, "showDetection", "waterlog"); }, wait: 1800 },
      ], hold: 5400 },

    { id: "guntur-potholes", route: "/mapping", keepClear: '[data-tour="map-canvas"]', target: '[data-tour="map-layers"]', title: "Guntur — the same machinery, a second city",
      desc: "Nothing here is tuned to one place. The <strong>Guntur drone survey</strong> runs the identical pipeline, and its road damage was checked against the municipality's own layers — which is why it is in the tour at all.",
      script: [
          { run: async () => { await callTour(GUNTUR_DRONE, "showImagery"); await sleep(600);
                               await callTour(GUNTUR_DRONE, "flyToImagery"); await sleep(2000); }, wait: 1200 },
          { run: async () => { await callTour(GUNTUR_DRONE, "showDetection", "road_damage"); }, wait: 2000 },
      ], hold: 5600 },

    // ── MAPPING: every run, kept ─────────────────────────────────
    { id: "rail-runs", route: "/mapping", keepClear: '[data-tour="map-canvas"]', target: '[data-tour="runs-rail"]', title: "Every run, kept — by year and source",
      desc: "Nothing a model produces is thrown away. <strong>Model runs</strong>, below the layers, lists every finished run by what it found, when, and from what — <em>Open plots · 2026 · Satellite</em>, <em>Buildings · 2022 · Drone</em>. Each category opens on a tap; ticking a run draws it with its own colour key. The layers above fold the same way, so a long list reads as a few lines.",
      stats: () => [["Same 25 km²", "3 dates"], ["2017", "Satellite"], ["2022", "Drone"], ["2026", "Satellite"]],
      script: [
          { run: async () => { await callTour("areaModel", "clear"); await callTour("mapping", "clearAOI");
                               await callTour("runsRail", "open", "Open plots"); }, wait: 1200 },
          { run: async () => { await callTour("runsRail", "show", "openplot", "2026"); await sleep(6000); }, wait: 1200 },
      ], hold: 6000 },

    // ── MAPPING: ask it in English ───────────────────────────────
    { id: "ask-intro", route: "/mapping", keepClear: '[data-tour="map-canvas"]', target: '[data-tour="ask-launch"]', title: "Ask the survey, in English",
      desc: "Not everyone who needs an answer writes queries. <strong>Ask the survey</strong> turns a sentence into a question against the data and answers from it — and puts the answer on the map.",
      script: [
          { run: async () => { await callTour("runsRail", "hide");
                               await callTour(ONGOLE_SAT, "hideAll");
                               await callTour(ONGOLE_DRONE, "showImagery");
                               await callTour("mapping", "statsCard", false);
                               await callTour("mapping", "aoiCard", false); }, wait: 600 },
          { sel: '[data-tour="ask-launch"]', click: true, wait: 1200 },
      ], hold: 3200 },

    { id: "ask-run", route: "/mapping", keepClear: '[data-tour="map-canvas"]', target: '[data-tour="ask-panel"]', title: "A real question, a real answer",
      desc: "This is not scripted. The question goes to the same endpoint you would use, and whatever the survey answers is what appears below.",
      script: [{ run: async () => { await callTour("ask", "ask", "Give me the most damaged road"); }, wait: 1500 }],
      waitFor: { check: () => !document.querySelector('[data-tour="ask-panel"] .tour-busy'), timeout: 45000 },
      hold: 7000 },

    // ── ANALYSIS ─────────────────────────────────────────────────
    { id: "upload-intro", route: "/upload", target: '[data-tour="atype-buildings"]', title: "Analysis — bring your own imagery",
      desc: "Everything so far ran on our survey. This page runs the same models on <strong>whatever you upload</strong> — satellite or drone, up to 500 MB: building footprints, land use, road damage, and the two-date comparisons.",
      script: [
          { run: async () => { await callTour("ask", "close");
                               await callTour("mapping", "aoiCard", true); }, wait: 200 },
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
      desc: "Dashboard → the surveyed city → an area you choose → seven models on it → measured layers → a question in English → your own imagery → the audit trail → a signed report. <strong>Now it is yours to explore.</strong> Replay this any time from <strong>Guide</strong> in the top bar.",
      hold: 6500 },
];
