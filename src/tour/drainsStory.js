/*
 * "AI for Drains & Floodplains" story map — Ongole, UF-04.
 *
 * The question this answers is the one ULBs cannot answer today: what is
 * standing on a drain line or in a flood depression, and when did it arrive.
 *
 * The city holds no drain shapefile, so the drainage network here is not
 * copied from one — it is read off the terrain. `flow_acc` on each scored
 * road section is the upstream cell count from the 2022 drone DSM and DTM,
 * so the top decile of sections is where every street's runoff actually
 * concentrates, and `crosses_channel` marks the sections cutting a natural
 * channel. That is the network, and it is measured rather than asserted.
 *
 * Static data in /public/tour/drains, baked from the survey's own
 * GeoPackages and from the finished 2017 → 2026 change-detection run; the
 * 3 cm ortho streams from the model server when it is online. Every figure
 * the narration quotes is read out of story.json, so the two cannot drift.
 *
 * Choreography is deliberately the same as the pothole stops in
 * roadsStory.js — fly to the case, push in, switch the overlay OFF so the
 * thing is visible on the raw ortho, then back on with its measured numbers.
 * A coloured blob proves nothing; the off/on is what makes a claim checkable
 * by the person watching.
 */
import mapboxgl from "mapbox-gl";
import { gpuBase, probeGpu } from "../lib/modelApi";
import { imageryBeforeId } from "../lib/mapOrder";
import { _fx } from "./roadsStory";

const BASE = "/tour/drains";
const S = {
    img: "dr-img",
    flood: "dr-flood",
    drain: "dr-drain",
    struct: "dr-struct",
    obstr: "dr-obstr",
    chgAll: "dr-chg-all",
    chg: "dr-chg",
};
let story = null;
const data = {};
let markers = [];

const load = async () => (story ||= await (await fetch(`${BASE}/story.json`)).json());
const get = async (name) =>
    (data[name] ||= await (await fetch(`${BASE}/${name}.geojson`)).json());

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
    `${S.chg}-label`, `${S.chg}-line`, `${S.chg}-fill`,
    `${S.chgAll}-line`, `${S.chgAll}-fill`,
    `${S.obstr}-line`, `${S.obstr}-fill`,
    `${S.struct}-label`, `${S.struct}-line`, `${S.struct}-fill`,
    `${S.drain}-core`, `${S.drain}-glow`,
    `${S.flood}-line`, `${S.flood}-fill`,
    S.img,
];
const SOURCE_IDS = [S.chg, S.chgAll, S.obstr, S.struct, S.drain, S.flood, S.img];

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

export async function start(map) {
    const st = await load();
    _fx.stopSpin();
    clearMarkers();
    _fx.badge(map, null);
    teardown(map);

    // The 3 cm ortho under everything, when the model server is up. Without
    // it the story still plays, on the satellite basemap.
    if (await probeGpu()) {
        try {
            const imgs = await (await fetch(`${gpuBase()}/imagery`)).json();
            const ortho = (imgs || []).find(
                (i) => String(i.id).includes("ongole-ori") && i.status === "ready");
            if (ortho) {
                map.addSource(S.img, { type: "raster", tileSize: 512, maxzoom: 21,
                    bounds: ortho.bounds,
                    tiles: [`${gpuBase()}/imagery/${ortho.id}/tiles/{z}/{x}/{y}.webp?size=512`] });
                map.addLayer({ id: S.img, type: "raster", source: S.img,
                    paint: { "raster-opacity": 1 } }, imageryBeforeId(map));
            }
        } catch { /* the basemap is a fine stand-in */ }
    }

    const [w, s, e, n] = st.bounds;
    _fx.setPoi(map, false);
    await fly(map, { center: [(w + e) / 2, (s + n) / 2], zoom: 14.2, pitch: 0, bearing: 0, duration: 4200 });
}

/* ═══ 1. the drainage network, off the terrain ═════════════════════ */

export async function showDrains(map) {
    const st = await load();
    if (!map.getSource(S.drain)) {
        map.addSource(S.drain, { type: "geojson", data: await get("drain") });
        // Two passes: a wide blur so the network reads as a system at city
        // zoom, and a thin core so an individual line is still legible when
        // pushed in. One line width cannot do both.
        map.addLayer({ id: `${S.drain}-glow`, type: "line", source: S.drain,
            paint: { "line-color": "#38BDF8", "line-blur": 3,
                     "line-width": ["interpolate", ["linear"], ["zoom"], 13, 4, 19, 16],
                     "line-opacity": 0, "line-opacity-transition": T(1400) } });
        map.addLayer({ id: `${S.drain}-core`, type: "line", source: S.drain,
            paint: {
                // Risk is the survey's own waterlogging verdict for that
                // section, so the colour carries a measurement rather than a
                // decoration.
                "line-color": ["match", ["get", "risk"],
                    "high", "#1D4ED8", "medium", "#38BDF8", "#7DD3FC"],
                "line-width": ["interpolate", ["linear"], ["zoom"], 13, 0.8, 19, 3.5],
                "line-opacity": 0, "line-opacity-transition": T(1400) } });
    }
    fade(map, `${S.drain}-glow`, { "line-opacity": 0.3 });
    fade(map, `${S.drain}-core`, { "line-opacity": 0.95 });
    const [w, s, e, n] = st.bounds;
    await fly(map, { center: [(w + e) / 2, (s + n) / 2], zoom: 14.6, duration: 2600 });
}

/* ═══ 2. the floodplain, off the terrain ═══════════════════════════ */

export async function showFlood(map) {
    const st = await load();
    if (!map.getSource(S.flood)) {
        map.addSource(S.flood, { type: "geojson", data: await get("flood") });
        map.addLayer({ id: `${S.flood}-fill`, type: "fill", source: S.flood,
            paint: {
                "fill-color": ["interpolate", ["linear"],
                    ["coalesce", ["get", "max_depth_m"], 0],
                    0.20, "#BFDBFE", 0.35, "#60A5FA", 0.50, "#1E40AF"],
                "fill-opacity": 0, "fill-opacity-transition": T(1500) } },
            map.getLayer(`${S.drain}-glow`) ? `${S.drain}-glow` : undefined);
        map.addLayer({ id: `${S.flood}-line`, type: "line", source: S.flood, minzoom: 16,
            paint: { "line-color": "#1E3A8A", "line-width": 0.8,
                     "line-opacity": 0, "line-opacity-transition": T(1500) } },
            map.getLayer(`${S.drain}-glow`) ? `${S.drain}-glow` : undefined);
    }
    fade(map, `${S.flood}-fill`, { "fill-opacity": 0.72 });
    fade(map, `${S.flood}-line`, { "line-opacity": 0.6 });
    // A depression is a few square metres. At the zoom that reads the
    // drainage network city-wide they are under a pixel, and this beat
    // played over what looked like an empty map. story.json carries the
    // centre of the densest 400 m cell of them, found from the data at bake
    // time, so the camera follows a re-bake instead of a typed coordinate.
    const f = st.focus?.flood?.center;
    if (f) await fly(map, { center: f, zoom: 17.2, duration: 3000 });
    await wait(1400);
}

/* ═══ 3. what is standing in it ════════════════════════════════════ */

export async function showStanding(map) {
    const st = await load();
    if (!map.getSource(S.obstr)) {
        map.addSource(S.obstr, { type: "geojson", data: await get("obstructions") });
        map.addLayer({ id: `${S.obstr}-fill`, type: "fill", source: S.obstr,
            paint: { "fill-color": "#F97316", "fill-opacity": 0,
                     "fill-opacity-transition": T(1300) } });
        map.addLayer({ id: `${S.obstr}-line`, type: "line", source: S.obstr,
            paint: { "line-color": "#FB923C", "line-width": 1, "line-opacity": 0,
                     "line-opacity-transition": T(1300) } });
    }
    if (!map.getSource(S.struct)) {
        map.addSource(S.struct, { type: "geojson", data: await get("structures") });
        // A structure standing ON the network is the finding; the other 182
        // are drawn faintly so the viewer can see the finding is a subset of
        // a larger surveyed layer and not a hand-picked list.
        map.addLayer({ id: `${S.struct}-fill`, type: "fill", source: S.struct,
            paint: { "fill-color": ["case", ["==", ["get", "in_zone"], 1], "#DC2626", "#9CA3AF"],
                     "fill-opacity": 0, "fill-opacity-transition": T(1300) } });
        map.addLayer({ id: `${S.struct}-line`, type: "line", source: S.struct,
            paint: { "line-color": ["case", ["==", ["get", "in_zone"], 1], "#FCA5A5", "#9CA3AF"],
                     "line-width": ["case", ["==", ["get", "in_zone"], 1], 2.2, 0.6],
                     "line-opacity": 0, "line-opacity-transition": T(1300) } });
        map.addLayer({ id: `${S.struct}-label`, type: "symbol", source: S.struct,
            minzoom: 17.5, filter: ["==", ["get", "in_zone"], 1],
            layout: {
                "text-field": ["concat",
                    ["number-format", ["get", "height_max_m"], { "max-fraction-digits": 1 }], " m"],
                "text-size": 11.5, "text-offset": [0, -1.4], "text-allow-overlap": true,
                "text-font": ["DIN Offc Pro Medium", "Arial Unicode MS Bold"] },
            paint: { "text-color": "#FFFFFF", "text-halo-color": "#991B1B",
                     "text-halo-width": 1.6, "text-opacity-transition": T(1300) } });
    }
    fade(map, `${S.obstr}-fill`, { "fill-opacity": 0.45 });
    fade(map, `${S.obstr}-line`, { "line-opacity": 0.8 });
    fade(map, `${S.struct}-fill`, { "fill-opacity": 0.6 });
    fade(map, `${S.struct}-line`, { "line-opacity": 1 });
    // Same reason as the depressions: these are objects a few metres across.
    const f = st.focus?.standing?.center;
    if (f) await fly(map, { center: f, zoom: 17.8, duration: 3000 });
    await wait(1400);
}

/* ═══ 4. the cases, checked on the raw ortho ═══════════════════════ */

function overlays(map, on) {
    fade(map, `${S.struct}-fill`, { "fill-opacity": on ? 0.6 : 0 });
    fade(map, `${S.struct}-line`, { "line-opacity": on ? 1 : 0 });
    fade(map, `${S.struct}-label`, { "text-opacity": on ? 1 : 0 });
    fade(map, `${S.obstr}-fill`, { "fill-opacity": on ? 0.45 : 0 });
    fade(map, `${S.obstr}-line`, { "line-opacity": on ? 0.8 : 0 });
    fade(map, `${S.flood}-fill`, { "fill-opacity": on ? 0.72 : 0 });
    fade(map, `${S.flood}-line`, { "line-opacity": on ? 0.6 : 0 });
    fade(map, `${S.drain}-glow`, { "line-opacity": on ? 0.3 : 0 });
    fade(map, `${S.drain}-core`, { "line-opacity": on ? 0.95 : 0 });
}

/**
 * Case i: fly to it, push in, then switch every overlay off so the structure
 * is visible on the raw 3 cm ortho, and back on with its measured numbers.
 */
export async function stop(map, i) {
    const st = await load();
    const p = st.stops?.[i];
    if (!p) return;
    _fx.stopSpin();
    clearMarkers();
    overlays(map, true);
    marker(map, i + 1, p.center);
    await fly(map, { center: p.center, zoom: 18.6, duration: 2800 });
    await wait(700);
    clearMarkers();
    await fly(map, { center: p.center, zoom: 20.4, duration: 1700, curve: 1.1 });
    await wait(900);

    overlays(map, false);
    _fx.badge(map, "Layers off — raw 3 cm ortho: the structure is really there");
    await wait(2400);
    overlays(map, true);
    if (p.kind === "flood") {
        _fx.badge(map, `Depression · ${Math.round(p.depth_m * 100)} cm deep · `
            + `${p.area_m2} m² · holds ${p.volume_m3} m³`);
    } else {
        const where = p.on_drain && p.in_flood ? "on a drain line, inside a depression"
            : p.on_drain ? `on a drain line (${p.drain_dist_m} m)`
                : "inside a flood depression";
        _fx.badge(map, `Structure · ${p.area_m2} m² · ${p.height_m} m tall · `
            + `${p.volume_m3} m³ · ${where}`);
    }
    await wait(2200);
    _fx.badge(map, null);
}

/* ═══ 5. when it arrived — 2017 → 2026 ════════════════════════════ */

export async function showChange(map) {
    const st = await load();
    clearMarkers();
    _fx.badge(map, null);
    if (!map.getSource(S.chgAll)) {
        map.addSource(S.chgAll, { type: "geojson", data: await get("change_all") });
        map.addLayer({ id: `${S.chgAll}-fill`, type: "fill", source: S.chgAll,
            paint: { "fill-color": "#94A3B8", "fill-opacity": 0,
                     "fill-opacity-transition": T(1300) } });
        map.addLayer({ id: `${S.chgAll}-line`, type: "line", source: S.chgAll,
            paint: { "line-color": "#CBD5E1", "line-width": 0.7, "line-opacity": 0,
                     "line-opacity-transition": T(1300) } });
    }
    if (!map.getSource(S.chg)) {
        map.addSource(S.chg, { type: "geojson", data: await get("change") });
        map.addLayer({ id: `${S.chg}-fill`, type: "fill", source: S.chg,
            paint: { "fill-color": ["match", ["get", "chg"], "NEW", "#DC2626", "#D97706"],
                     "fill-opacity": 0, "fill-opacity-transition": T(1400) } });
        map.addLayer({ id: `${S.chg}-line`, type: "line", source: S.chg,
            paint: { "line-color": ["match", ["get", "chg"], "NEW", "#FCA5A5", "#FCD34D"],
                     "line-width": 2.2, "line-opacity": 0,
                     "line-opacity-transition": T(1400) } });
        map.addLayer({ id: `${S.chg}-label`, type: "symbol", source: S.chg, minzoom: 17.5,
            layout: { "text-field": ["get", "chg"], "text-size": 10.5,
                      "text-offset": [0, -1.2], "text-allow-overlap": true,
                      "text-font": ["DIN Offc Pro Medium", "Arial Unicode MS Bold"] },
            paint: { "text-color": "#FFFFFF", "text-halo-color": "#7F1D1D",
                     "text-halo-width": 1.5, "text-opacity-transition": T(1400) } });
    }
    // The surveyed encroachment layer comes off here: this beat is about the
    // change run, and leaving both on makes it impossible to tell which layer
    // a given polygon came from.
    fade(map, `${S.obstr}-fill`, { "fill-opacity": 0 });
    fade(map, `${S.obstr}-line`, { "line-opacity": 0 });
    fade(map, `${S.struct}-fill`, { "fill-opacity": 0 });
    fade(map, `${S.struct}-line`, { "line-opacity": 0 });
    fade(map, `${S.struct}-label`, { "text-opacity": 0 });
    fade(map, `${S.chgAll}-fill`, { "fill-opacity": 0.3 });
    fade(map, `${S.chgAll}-line`, { "line-opacity": 0.5 });

    const [w, s, e, n] = st.change.bounds;
    await fly(map, { center: [(w + e) / 2, (s + n) / 2], zoom: 16.4, duration: 3000 });
    await wait(900);
    // Only now the subset that lands on the network, so the eye sees it
    // separate out of the 410 rather than appear alongside them.
    fade(map, `${S.chg}-fill`, { "fill-opacity": 0.72 });
    fade(map, `${S.chg}-line`, { "line-opacity": 1 });
    await wait(1500);
}

/** Push in on the largest new footprint sitting on the network. */
export async function changeStop(map) {
    const fc = await get("change");
    let best = null, bestA = -1;
    for (const f of fc.features) {
        const a = Number(f.properties?.area_m2) || 0;
        if (a > bestA) { bestA = a; best = f; }
    }
    if (!best) return;
    const ring = best.geometry.type === "Polygon"
        ? best.geometry.coordinates[0] : best.geometry.coordinates?.[0]?.[0];
    if (!Array.isArray(ring) || !ring.length) return;
    let x = 0, y = 0;
    for (const c of ring) { x += c[0]; y += c[1]; }
    const centre = [x / ring.length, y / ring.length];
    const p = best.properties || {};

    await fly(map, { center: centre, zoom: 19.6, duration: 2600 });
    await wait(800);
    overlays(map, false);
    fade(map, `${S.chg}-fill`, { "fill-opacity": 0 });
    fade(map, `${S.chg}-line`, { "line-opacity": 0 });
    fade(map, `${S.chg}-label`, { "text-opacity": 0 });
    _fx.badge(map, "Layers off — this ground was open in 2017");
    await wait(2300);
    fade(map, `${S.chg}-fill`, { "fill-opacity": 0.72 });
    fade(map, `${S.chg}-line`, { "line-opacity": 1 });
    fade(map, `${S.chg}-label`, { "text-opacity": 1 });
    fade(map, `${S.drain}-core`, { "line-opacity": 0.95 });
    fade(map, `${S.drain}-glow`, { "line-opacity": 0.3 });
    const ward = p.ward_no != null ? ` · ward ${String(p.ward_no).replace(/\.0$/, "")}` : "";
    const road = p.road_name ? ` · ${p.road_name}` : "";
    _fx.badge(map, `${p.chg} · ${Math.round(Number(p.area_m2))} m²`
        + `${p.on_drain ? " · on a drain line" : " · in a flood depression"}${ward}${road}`);
    await wait(2600);
    _fx.badge(map, null);
}

/* ═══ 6. the check ════════════════════════════════════════════════ */

/**
 * Both layers at once, over the change run's own ground.
 *
 * This is the only honest way to show the agreement figure: the surveyed
 * encroachment layer and the change footprints drawn together, so a viewer
 * sees them land on the same objects rather than being told they do.
 */
export async function showValidation(map) {
    const st = await load();
    fade(map, `${S.obstr}-fill`, { "fill-opacity": 0.5 });
    fade(map, `${S.obstr}-line`, { "line-opacity": 0.95 });
    fade(map, `${S.struct}-fill`, { "fill-opacity": 0.6 });
    fade(map, `${S.struct}-line`, { "line-opacity": 1 });
    fade(map, `${S.chg}-fill`, { "fill-opacity": 0.35 });
    fade(map, `${S.chg}-line`, { "line-opacity": 1 });
    const [w, s, e, n] = st.change.bounds;
    await fly(map, { center: [(w + e) / 2, (s + n) / 2], zoom: 17.2, duration: 2600 });
    const v = st.validation;
    if (v?.surveyed_in_change_ground) {
        _fx.badge(map, `${v.covered_by_a_change_footprint} of `
            + `${v.surveyed_in_change_ground} surveyed obstructions on this ground `
            + `are covered by a change footprint`);
    }
    await wait(2600);
    _fx.badge(map, null);
}

export async function end(map) {
    const st = await load();
    _fx.stopSpin();
    _fx.badge(map, null);
    clearMarkers();
    fade(map, `${S.chgAll}-fill`, { "fill-opacity": 0 });
    fade(map, `${S.chgAll}-line`, { "line-opacity": 0 });
    overlays(map, true);
    const [w, s, e, n] = st.bounds;
    await fly(map, { center: [(w + e) / 2, (s + n) / 2], zoom: 14.2, duration: 3000 });
    map.setPadding({ top: 0, left: 0, right: 0, bottom: 0 });
    _fx.setPoi(map, true);
}

/** Leave the map as the story found it. */
export async function reset(map) {
    _fx.stopSpin();
    _fx.badge(map, null);
    clearMarkers();
    teardown(map);
    _fx.setPoi(map, true);
    map.setPadding({ top: 0, left: 0, right: 0, bottom: 0 });
}
