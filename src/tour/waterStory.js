/*
 * "AI for Water Bodies" story map — Ongole, AMRUT 2.0 UF-04.
 *
 * The question a ULB cannot answer today: which of the city's tanks and
 * ponds are still holding water, how much they can hold, and what has been
 * built on them.
 *
 * Why this story does not use a water map: there isn't a trustworthy one.
 * The layer the project carried before was derived from OSM road geometry,
 * so its "drains" were roads and its "encroachment" inherited OSM's errors.
 * The land-cover model's own water class is no better on its own — tested
 * against the 2026 near-infrared band, only a quarter of the area it calls
 * water comes back wet. Dark roofs, shadow and tree shade are what a
 * classifier confuses with water, and all three are everywhere in a ward.
 *
 * So water here is agreed between three independent sources before it is
 * drawn:
 *   the land-cover model     proposes where water is;
 *   the near-infrared band   confirms it absorbs NIR, which roofs do not;
 *   the 2022 drone DTM       supplies the depth, and so the volume.
 * The footprints on top come from the building model, run along each
 * confirmed shoreline, and their heights from DSM minus DTM.
 *
 * Static data in /public/tour/water, baked by the scripts named in
 * story.json. Every figure the narration quotes is read out of story.json,
 * so the words and the numbers cannot drift apart.
 *
 * Choreography follows the pothole stops in roadsStory.js: fly to the case,
 * push in, switch the overlay OFF so the thing is visible on the raw
 * imagery, then back on with its measured numbers. A coloured blob proves
 * nothing; the off/on is what makes the claim checkable by the person
 * watching.
 */
import mapboxgl from "mapbox-gl";
import { gpuBase, probeGpu } from "../lib/modelApi";
import { imageryBeforeId } from "../lib/mapOrder";
import { _fx } from "./roadsStory";

const BASE = "/tour/water";
const S = {
    img: "wb-img",
    water: "wb-water",
    claim: "wb-claim",
    margin: "wb-margin",
    bld: "wb-bld",
    chg: "wb-chg",
    road: "wb-road",
};
let story = null;
const data = {};
let markers = [];
let imageryId = null;

/*
 * A baked file, or a clear failure — never a silent one.
 *
 * The site is a single-page app, so a path that does not exist is rewritten
 * to index.html and comes back 200 with `text/html` in it. `res.json()` then
 * throws a SyntaxError from inside whichever step asked for the file, the
 * tour stops where it stood, and nothing on screen says why. That is exactly
 * how this walkthrough failed before /tour/water was baked. So the content
 * type is checked, and a missing bake raises something that names itself.
 */
const readJson = async (url) => {
    const res = await fetch(url);
    const type = res.headers.get("content-type") || "";
    if (!res.ok || !type.includes("json")) {
        throw new Error(
            `the water walkthrough's data is not published yet (${url} returned `
            + `${res.status} ${type.split(";")[0] || "no content type"})`);
    }
    return res.json();
};

const load = async () => (story ||= await readJson(`${BASE}/story.json`));
const get = async (name) =>
    (data[name] ||= await readJson(`${BASE}/${name}.geojson`));

/** Is the bake published? Used to decide whether to offer the tour at all. */
export async function available() {
    try {
        await load();
        return true;
    } catch {
        return false;
    }
}

/**
 * Which parts of the walkthrough have measurements behind them.
 *
 * The bake writes this list, and it grows as the long GPU passes finish, so
 * the tour can be published from whatever is measured and pick up the rest
 * without a code change. An empty set means nothing is published.
 */
export async function sections() {
    try {
        const st = await load();
        return new Set(st.sections || []);
    } catch {
        return new Set();
    }
}

/** Read story.json from anywhere — the step captions quote it. */
export const facts = load;

const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const fly = (map, opts) => _fx.fly(map, opts);

function clearMarkers() {
    markers.forEach((m) => m.remove());
    markers = [];
}

function marker(map, label, lngLat) {
    const el = document.createElement("div");
    el.className = "story-marker";
    el.innerHTML = `<span class="story-marker-pulse"></span><span class="story-marker-dot">${label}</span>`;
    const m = new mapboxgl.Marker({ element: el }).setLngLat(lngLat).addTo(map);
    markers.push(m);
    return m;
}

// Every layer this story owns, newest first, so teardown is one list and a
// re-run cannot leave a half-built stack behind.
const LAYER_IDS = [
    `${S.chg}-line`, `${S.chg}-fill`,
    `${S.road}-line`,
    `${S.bld}-label`, `${S.bld}-line`, `${S.bld}-fill`,
    `${S.margin}-line`, `${S.margin}-fill`,
    `${S.claim}-line`, `${S.claim}-fill`,
    `${S.water}-line`, `${S.water}-fill`,
    S.img,
];
const SOURCE_IDS = [S.chg, S.road, S.bld, S.margin, S.claim, S.water, S.img];

function teardown(map) {
    for (const id of LAYER_IDS) if (map.getLayer(id)) map.removeLayer(id);
    for (const id of SOURCE_IDS) if (map.getSource(id)) map.removeSource(id);
}

/** Fade a layer group without removing it, for the off/on validation beats. */
function fade(map, id, props) {
    for (const [k, v] of Object.entries(props)) {
        if (map.getLayer(id)) map.setPaintProperty(id, k, v);
    }
}

const T = (duration) => ({ duration });

/* ═══ the ground ═══════════════════════════════════════════════════ */

/**
 * Put the epoch the water was measured on under the story.
 *
 * The water layer, the building footprints and the change map all come off
 * the 2026 capture, so that is the imagery the claims are checked against.
 * The drone ortho is sharper but four years older: using it here would show
 * a shoreline from 2022 under a 2026 measurement.
 */
async function groundImagery(map, prefer) {
    if (!(await probeGpu())) return null;
    try {
        const imgs = await (await fetch(`${gpuBase()}/imagery`)).json();
        const pick = (imgs || []).filter((i) => i.status === "ready");
        const img = pick.find((i) => String(i.id).includes(prefer))
                 || pick.find((i) => String(i.id).includes("2026-sat"))
                 || pick.find((i) => String(i.id).includes("ongole-ori"));
        if (!img) return null;
        if (map.getLayer(S.img)) map.removeLayer(S.img);
        if (map.getSource(S.img)) map.removeSource(S.img);
        map.addSource(S.img, {
            type: "raster", tileSize: 512, maxzoom: 21, bounds: img.bounds,
            tiles: [`${gpuBase()}/imagery/${img.id}/tiles/{z}/{x}/{y}.webp?size=512`],
        });
        map.addLayer({ id: S.img, type: "raster", source: S.img,
                       paint: { "raster-opacity": 1 } }, imageryBeforeId(map));
        imageryId = img.id;
        return img;
    } catch {
        return null;   // the basemap is a fine stand-in
    }
}

export async function start(map) {
    const st = await load();
    _fx.stopSpin();
    clearMarkers();
    _fx.badge(map, null);
    teardown(map);
    await groundImagery(map, "2026-sat");
    const [w, s, e, n] = st.bounds;
    _fx.setPoi(map, false);
    await fly(map, { center: [(w + e) / 2, (s + n) / 2], zoom: 13.4,
                     pitch: 0, bearing: 0, duration: 4200 });
}

/* ═══ 1. every water body in the city ══════════════════════════════ */

export async function showWater(map) {
    const st = await load();
    if (!map.getSource(S.water)) {
        map.addSource(S.water, { type: "geojson", data: await get("water") });
        map.addLayer({
            id: `${S.water}-fill`, type: "fill", source: S.water,
            paint: {
                "fill-color": "#38bdf8",
                // Big tanks read as water on their own; a 400 m² pond needs
                // the help to be visible at city zoom at all.
                "fill-opacity": ["interpolate", ["linear"], ["get", "m2"],
                                 200, 0.95, 5000, 0.72, 100000, 0.55],
            },
        });
        map.addLayer({
            id: `${S.water}-line`, type: "line", source: S.water,
            paint: { "line-color": "#0ea5e9", "line-width": 1.4, "line-opacity": 0.9 },
        });
    }
    fade(map, `${S.water}-fill`, { "fill-opacity": 0 });
    const [w, s, e, n] = st.bounds;
    await fly(map, { center: [(w + e) / 2, (s + n) / 2], zoom: 13.1, duration: 2600 });
    fade(map, `${S.water}-fill`, {
        "fill-opacity": ["interpolate", ["linear"], ["get", "m2"],
                         200, 0.95, 5000, 0.72, 100000, 0.55],
    });
    _fx.badge(map, `${st.water.bodies} water bodies · ${st.water.ha} ha confirmed wet`);
}

/* ═══ 2. the classifier's outline, against the waterline ═══════════ */

export async function showClaimed(map) {
    const st = await load();
    if (!map.getSource(S.claim)) {
        map.addSource(S.claim, { type: "geojson", data: await get("claimed") });
        map.addLayer({
            id: `${S.claim}-fill`, type: "fill", source: S.claim,
            paint: { "fill-color": "#94a3b8", "fill-opacity": 0.28 },
        }, `${S.water}-fill`);
        map.addLayer({
            id: `${S.claim}-line`, type: "line", source: S.claim,
            paint: { "line-color": "#cbd5e1", "line-width": 1,
                     "line-dasharray": [2, 2], "line-opacity": 0.85 },
        }, `${S.water}-fill`);
    }
    _fx.badge(map, `grey: what the land-cover model drew, ${st.verify.model_ha} ha · `
                 + `blue: where the water actually is, ${st.water.ha} ha`);
    await wait(900);
    // Push in where the over-draw is widest, so "the outline runs past the
    // shoreline" is something the viewer sees rather than is told.
    const f = st.focus?.overdraw;
    if (f) {
        await fly(map, { center: f.center, zoom: f.zoom || 15.2, duration: 3200 });
        _fx.badge(map, `the same tank: the grey outline runs ${st.verify.overdraw_x}x `
                     + `past the waterline the NIR band measures`);
    }
}

/* ═══ 3. depth and storage, from the drone terrain ═════════════════ */

export async function showDepth(map) {
    const st = await load();
    clearMarkers();
    // Every focus point is baked from the data, so a body dropping out of a
    // re-bake must not strand the tour on a thrown read of `.center`.
    const f = st.focus?.tank;
    if (!f) {
        _fx.badge(map, `${st.terrain.capacity_m3} m³ of storage measured across `
                     + `${st.terrain.bodies} bodies`);
        return;
    }
    await fly(map, { center: f.center, zoom: f.zoom || 15.6, duration: 3400 });
    marker(map, `${f.depth_max_m} m`, f.center);
    _fx.badge(map, `${f.name}: ${f.ha} ha, up to ${f.depth_max_m} m deep, `
                 + `${f.capacity_m3} m³ of storage`);
}

/* ═══ 4. the margin, and what is standing in it ════════════════════ */

async function ensureMargin(map) {
    if (map.getSource(S.margin)) return;
    map.addSource(S.margin, { type: "geojson", data: await get("margin") });
    map.addLayer({
        id: `${S.margin}-fill`, type: "fill", source: S.margin,
        paint: { "fill-color": "#22d3ee", "fill-opacity": 0.16 },
    });
    map.addLayer({
        id: `${S.margin}-line`, type: "line", source: S.margin,
        paint: { "line-color": "#22d3ee", "line-width": 1.2,
                 "line-dasharray": [3, 2], "line-opacity": 0.8 },
    });
}

async function ensureFootprints(map) {
    if (map.getSource(S.bld)) return;
    map.addSource(S.bld, { type: "geojson", data: await get("footprints") });
    // One colour per offence, not per building: on the water, inside the
    // 10 m margin, or out in the 10–30 m band.
    const byBand = ["match", ["get", "band"],
                    "on_water", "#ef4444",
                    "margin_10", "#f97316",
                    "#fbbf24"];
    map.addLayer({
        id: `${S.bld}-fill`, type: "fill", source: S.bld,
        paint: { "fill-color": byBand, "fill-opacity": 0.5 },
    });
    map.addLayer({
        id: `${S.bld}-line`, type: "line", source: S.bld,
        paint: { "line-color": byBand, "line-width": 1.6 },
    });
    map.addLayer({
        id: `${S.bld}-label`, type: "symbol", source: S.bld,
        minzoom: 17,
        layout: {
            "text-field": ["case", [">", ["coalesce", ["get", "height_m"], 0], 0],
                           ["concat", ["to-string", ["get", "height_m"]], " m"], ""],
            "text-size": 11, "text-allow-overlap": false,
        },
        paint: { "text-color": "#fff", "text-halo-color": "#0f172a", "text-halo-width": 1.4 },
    });
}

export async function showMargin(map) {
    const st = await load();
    clearMarkers();
    await ensureMargin(map);
    await ensureFootprints(map);
    const f = st.focus?.margin;
    if (f) await fly(map, { center: f.center, zoom: f.zoom || 16.8, duration: 3400 });
    _fx.badge(map, `${st.encroach.on_water} footprints on the water itself · `
                 + `${st.encroach.margin_10} within 10 m · ${st.encroach.margin_30} at 10–30 m`);
}

/** Walk the worst cases one at a time: overlay off, then on. */
export async function stop(map, i) {
    const st = await load();
    const c = (st.cases || [])[i];
    if (!c) return;
    clearMarkers();
    await ensureMargin(map);
    await ensureFootprints(map);
    await fly(map, { center: c.center, zoom: c.zoom || 17.6, duration: 3000 });
    // Off: the raw imagery, so the structure and the waterline are visible
    // without anything drawn over them.
    fade(map, `${S.bld}-fill`, { "fill-opacity": 0 });
    fade(map, `${S.bld}-line`, { "line-opacity": 0 });
    fade(map, `${S.margin}-fill`, { "fill-opacity": 0 });
    fade(map, `${S.water}-fill`, { "fill-opacity": 0.12 });
    _fx.badge(map, c.before || "the ground as the 2026 capture sees it");
    await wait(2200);
    // On: the measurement.
    fade(map, `${S.bld}-fill`, { "fill-opacity": 0.5 });
    fade(map, `${S.bld}-line`, { "line-opacity": 1 });
    fade(map, `${S.margin}-fill`, { "fill-opacity": 0.16 });
    fade(map, `${S.water}-fill`, { "fill-opacity": 0.45 });
    marker(map, c.label || "1", c.center);
    _fx.badge(map, c.after);
}

/* ═══ 5. roads across water ════════════════════════════════════════ */

export async function showRoads(map) {
    const st = await load();
    clearMarkers();
    if (!map.getSource(S.road)) {
        map.addSource(S.road, { type: "geojson", data: await get("roadcross") });
        map.addLayer({
            id: `${S.road}-line`, type: "line", source: S.road,
            paint: { "line-color": "#a78bfa", "line-width": 3, "line-opacity": 0.95 },
        });
    }
    const f = st.focus?.road;
    if (f) await fly(map, { center: f.center, zoom: f.zoom || 16.6, duration: 3200 });
    _fx.badge(map, `${st.roads.margin_km} km of carriageway inside the 30 m margin · `
                 + `${st.roads.on_water_km} km on the water itself`);
}

/* ═══ 6. 2017 → 2026: what replaced the water ══════════════════════ */

export async function showChange(map) {
    const st = await load();
    clearMarkers();
    if (!map.getSource(S.chg)) {
        map.addSource(S.chg, { type: "geojson", data: await get("change") });
        const byClass = ["match", ["get", "cls"],
                         "new", "#ef4444",
                         "expanded", "#fb923c",
                         "#94a3b8"];
        map.addLayer({
            id: `${S.chg}-fill`, type: "fill", source: S.chg,
            paint: { "fill-color": byClass, "fill-opacity": 0.55 },
        });
        map.addLayer({
            id: `${S.chg}-line`, type: "line", source: S.chg,
            paint: { "line-color": byClass, "line-width": 1.4 },
        });
    }
    const f = st.focus?.change;
    if (f) await fly(map, { center: f.center, zoom: f.zoom || 16.2, duration: 3400 });
    _fx.badge(map, `red: new since 2017 · orange: expanded — `
                 + `${st.change.footprints} footprints, ${st.change.m2} m² on these margins`);
}

/* ═══ 7. the honest beat ═══════════════════════════════════════════ */

export async function showValidation(map) {
    const st = await load();
    clearMarkers();
    const f = st.focus?.validate || st.focus?.margin;
    if (f) await fly(map, { center: f.center, zoom: f.zoom || 17.2, duration: 3000 });
    for (const id of [`${S.chg}-fill`, `${S.bld}-fill`, `${S.margin}-fill`, `${S.water}-fill`]) {
        fade(map, id, { "fill-opacity": 0 });
    }
    _fx.badge(map, "every overlay off — this is the imagery the numbers came from");
    await wait(2600);
    fade(map, `${S.water}-fill`, { "fill-opacity": 0.45 });
    fade(map, `${S.bld}-fill`, { "fill-opacity": 0.5 });
    _fx.badge(map, st.validation?.caption || "water from the NIR band, footprints from the building model");
}

export async function end(map) {
    const st = await load();
    clearMarkers();
    _fx.badge(map, null);
    for (const id of [`${S.claim}-fill`, `${S.claim}-line`]) {
        if (map.getLayer(id)) map.setLayoutProperty(id, "visibility", "none");
    }
    const [w, s, e, n] = st.bounds;
    await fly(map, { center: [(w + e) / 2, (s + n) / 2], zoom: 12.8,
                     pitch: 28, duration: 5200 });
    _fx.spin(map, 0.02);
}

export async function reset(map) {
    _fx.stopSpin();
    clearMarkers();
    _fx.badge(map, null);
    teardown(map);
    _fx.setPoi(map, true);
}
