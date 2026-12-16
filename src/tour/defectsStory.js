/*
 * Road defects, class by class, and then one clean block in close-up.
 *
 * Two things make this different from the older Ongole story:
 *
 *  1. The data is static, under /tour/roads/ongole. The old story pulled
 *     9,312 defects and 11,127 ponds live through the Cloudflare quick
 *     tunnel every time it played. None of it changes between runs, and a
 *     walkthrough that stalls because a tunnel is rotating is worse than no
 *     walkthrough - so it is baked and served with the app.
 *
 *  2. It separates the damage classes. Potholes outnumber cracks 13:1, so in
 *     one mixed layer the cracks are invisible; each class gets its own layer
 *     and its own beat.
 *
 * The choreography is the one the rest of the walkthrough uses: fly to the
 * subject, push in on the single best example, drop the overlay so the thing
 * is visible on the raw 3 cm ortho, then bring it back with its measurement.
 * A static fly-to shows a coloured blob and proves nothing.
 */
import { gpuBase, probeGpu } from "../lib/modelApi";
import { imageryBeforeId } from "../lib/mapOrder";
import { _fx } from "./roadsStory";

const BASE = "/tour/roads/ongole";
const IMG = "dfx-img";

// Drawn faintest-first so potholes never cover a crack.
export const CLASSES = [
    { slug: "pothole", label: "Pothole", colour: "#EF4444",
      note: "A hole in the surface. 8,475 on the carriageway - the class that carries the repair bill." },
    { slug: "longitudinal_crack", label: "Longitudinal crack", colour: "#F59E0B",
      note: "Running with the traffic, usually along a joint or a wheel path. Cheap now, a pothole later." },
    { slug: "transverse_crack", label: "Transverse crack", colour: "#A78BFA",
      note: "Across the carriageway. Thermal movement and base failure show up this way first." },
    { slug: "alligator_crack", label: "Alligator crack", colour: "#EC4899",
      note: "Interlocking blocks - fatigue right through the pavement. The one that means reconstruction, not patching." },
    { slug: "repair_patch", label: "Repair patch", colour: "#34D399",
      note: "Work already done. Detected for the same reason as the damage: a patch that keeps failing is a drainage problem, not a surfacing one." },
];

const sid = (s) => `dfx-${s}`;
let loaded = [];          // class slugs currently on the map
let summary = null;
let best = {};            // slug -> best feature props + centre
let clipLayers = [];

const get = async (f) => (await fetch(`${BASE}/${f}`)).json();
export const loadSummary = async () => (summary ||= await get("summary.json"));

function centreOf(g) {
    if (!g) return null;
    if (g.type === "Point") return g.coordinates;
    const ring = g.type === "Polygon" ? g.coordinates[0] : g.coordinates?.[0]?.[0];
    if (!Array.isArray(ring) || !ring.length) return null;
    let x = 0, y = 0;
    for (const c of ring) { x += c[0]; y += c[1]; }
    return [x / ring.length, y / ring.length];
}

/* Removes both shapes of layer this module makes: the fill+line pair that
 * shares a source id, and a bare single layer such as the cost circles. */
function dropLayer(map, id) {
    for (const l of [`${id}-line`, `${id}-fill`, id]) {
        if (map.getLayer(l)) map.removeLayer(l);
    }
    if (map.getSource(id)) map.removeSource(id);
}

/** The 3 cm ortho, when the server is reachable. Falls back to the basemap. */
async function addOrtho(map) {
    if (map.getLayer(IMG)) return;
    try {
        if (!(await probeGpu())) return;
        const imgs = await (await fetch(`${gpuBase()}/imagery`)).json();
        const o = (imgs || []).find((i) => String(i.id).includes("ongole-ori") && i.status === "ready");
        if (!o) return;
        map.addSource(IMG, { type: "raster", tileSize: 512, maxzoom: 21, bounds: o.bounds,
            tiles: [`${gpuBase()}/imagery/${o.id}/tiles/{z}/{x}/{y}.webp?size=512`] });
        map.addLayer({ id: IMG, type: "raster", source: IMG, paint: { "raster-opacity": 1 } },
                     imageryBeforeId(map));
    } catch { /* the basemap is a fine stand-in; the overlays are the point */ }
}

function addClass(map, c, data) {
    const id = sid(c.slug);
    dropLayer(map, id);
    map.addSource(id, { type: "geojson", data });
    map.addLayer({ id: `${id}-fill`, type: "fill", source: id,
        paint: { "fill-color": c.colour, "fill-opacity": 0,
                 "fill-opacity-transition": { duration: 900 } } });
    map.addLayer({ id: `${id}-line`, type: "line", source: id,
        paint: { "line-color": c.colour,
                 "line-width": ["interpolate", ["linear"], ["zoom"], 14, 0.8, 20, 2.4],
                 "line-opacity": 0, "line-opacity-transition": { duration: 900 } } });
}

/** Fade a class in or out without removing it, so the carpet can rebuild. */
function showClass(map, slug, fill, line) {
    const id = sid(slug);
    if (!map.getLayer(`${id}-fill`)) return;
    map.setPaintProperty(`${id}-fill`, "fill-opacity", fill);
    map.setPaintProperty(`${id}-line`, "line-opacity", line);
}

/* ── 1. every class at once, over the corridor ───────────────────────────── */
export async function cracksStart(map) {
    _fx.stopSpin();
    _fx.clearMarkers();
    _fx.badge(map, null);
    const st = await loadSummary();
    await addOrtho(map);

    loaded = [];
    for (const c of CLASSES) {
        const data = await get(`cls_${c.slug}.geojson`);
        addClass(map, c, data);
        loaded.push(c.slug);
        // Remember the most confident example of each class to fly to later.
        const f = data.features[0];
        if (f) best[c.slug] = { props: f.properties || {}, centre: centreOf(f.geometry) };
    }

    const b = st.clip13_bounds;
    _fx.setPoi(map, false);
    await _fx.fly(map, { center: [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2],
                         zoom: 14.6, pitch: 0, bearing: 0, duration: 3000 });
    // Raise them together: the carpet is the point of this beat.
    for (const c of CLASSES) showClass(map, c.slug, 0.45, 0.9);
    _fx.badge(map, `${st.damage_total_on_road.toLocaleString()} defects, all on the carriageway`);
    await _fx.wait(1600);
    _fx.badge(map, null);
}

/* ── 2. one class at a time, with its best example in close-up ───────────── */
export async function crackClass(map, i) {
    const c = CLASSES[i];
    if (!c) return;
    const st = await loadSummary();
    const n = st.damage_by_class[c.label] || 0;

    _fx.stopSpin();
    _fx.clearMarkers();
    // Everything else drops away, so what is left on screen is this class only.
    for (const o of CLASSES) showClass(map, o.slug, o.slug === c.slug ? 0.5 : 0, o.slug === c.slug ? 1 : 0);
    _fx.badge(map, `${c.label} — ${n.toLocaleString()} found`);
    await _fx.wait(1200);

    const b = best[c.slug];
    if (!b?.centre) { _fx.badge(map, null); return; }
    _fx.pushMarker(_fx.marker(map, i + 1, b.centre));
    await _fx.fly(map, { center: b.centre, zoom: 19.4, pitch: 0, bearing: 0, duration: 2100 });
    _fx.clearMarkers();
    await _fx.fly(map, { center: b.centre, zoom: 21.0, pitch: 0, bearing: 0, duration: 1300, curve: 1.1 });
    await _fx.wait(400);

    // The reveal: overlay off, so the defect has to stand on the image alone.
    showClass(map, c.slug, 0, 0);
    _fx.badge(map, "Overlay off — the raw 3 cm image");
    await _fx.wait(1800);
    showClass(map, c.slug, 0.5, 1);
    const p = b.props;
    const size = Number(p.size_m);
    _fx.badge(map, `${c.label} · confidence ${Number(p.confidence || 0).toFixed(2)}`
                   + (Number.isFinite(size) && size ? ` · ${size.toFixed(2)} m` : ""));
    await _fx.wait(1500);
    _fx.badge(map, null);
}

/** Bring every class back and pull out, so the five read as one survey. */
export async function cracksWide(map) {
    _fx.clearMarkers();
    const st = await loadSummary();
    for (const c of CLASSES) showClass(map, c.slug, 0.45, 0.9);
    const b = st.clip13_bounds;
    await _fx.fly(map, { center: [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2],
                         zoom: 14.2, pitch: 0, bearing: 0, duration: 2800 });
    _fx.badge(map, "Five classes, one pass over the city");
    await _fx.wait(1400);
    _fx.badge(map, null);
}

export function cracksEnd(map) {
    _fx.stopSpin();
    _fx.clearMarkers();
    _fx.badge(map, null);
    for (const s of loaded) dropLayer(map, sid(s));
    loaded = [];
}

/* ── 3. clip 13 in close-up: depth, water, encroachment, cost ────────────── */
const CLIP = {
    depth: {
        file: "clip13_depth.geojson", label: "Pothole depth",
        rank: (p) => Number(p.depth_max_m) || 0,
        say: (p) => `${(Number(p.depth_max_m) * 100).toFixed(0)} cm deep · ${Number(p.volume_m3).toFixed(3)} m³ to fill`,
        colour: ["interpolate", ["linear"], ["coalesce", ["get", "depth_max_m"], 0],
                 0.02, "#FDE68A", 0.08, "#F59E0B", 0.18, "#DC2626"],
        zoom: 20.6,
    },
    ponds: {
        file: "clip13_ponds.geojson", label: "Where water stands",
        rank: (p) => Number(p.volume_m3) || 0,
        say: (p) => `${(Number(p.max_depth_m) * 100).toFixed(0)} cm deep · ${Number(p.volume_m3).toFixed(1)} m³ held`,
        colour: ["interpolate", ["linear"], ["coalesce", ["get", "max_depth_m"], 0],
                 0.03, "#93C5FD", 0.15, "#3B82F6", 0.35, "#1D4ED8"],
        zoom: 19.8,
    },
    // Longitudinal cracking only. The other damage classes are not shown over
    // Ongole at all: on concrete they do not hold up, and a walkthrough that
    // shows a client detections the survey cannot stand behind is worse than
    // one that shows fewer.
    cracks: {
        file: "ongole_longitudinal.geojson", label: "Longitudinal cracking",
        rank: (p) => Number(p.confidence) || 0,
        say: (p) => `Longitudinal crack · confidence ${Number(p.confidence || 0).toFixed(2)}`
                    + (Number(p.size_m) ? ` · ${Number(p.size_m).toFixed(2)} m` : ""),
        colour: ["interpolate", ["linear"], ["coalesce", ["get", "confidence"], 0],
                 0.25, "#FDE68A", 0.45, "#F59E0B", 0.7, "#DC2626"],
        zoom: 20.4,
    },
    encroach: {
        file: "clip13_encroach.geojson", label: "Inside the right of way",
        rank: (p) => Number(p.volume_m3) || Number(p.area_m2) || 0,
        say: (p) => `${p.kind === "structure" ? "Structure" : "Obstruction"} · `
                    + `${Number(p.area_m2).toFixed(0)} m² · ${Number(p.height_max_m || 0).toFixed(1)} m tall`,
        colour: ["case", ["==", ["get", "kind"], "structure"], "#DC2626", "#F97316"],
        zoom: 20.0,
    },
};

/*
 * Pinned spots: one named location each, given as a coordinate.
 *
 * clipLayer picks whatever scores highest on its rank function, which finds
 * the worst example in a block but cannot be told "this one". These are the
 * features actually standing at a given point, baked with their neighbours
 * for context, so a walkthrough can show the encroachment, the ponding, the
 * crack and the patch that were chosen rather than whatever the data happens
 * to rank first.
 *
 * `rank` here is distance-to-point inverted: the feature ON the coordinate
 * wins, and the rest are context around it.
 */
export const SPOTS = {
    encroachment: {
        file: "spot_encroachment.geojson", label: "Inside the right of way",
        centre: [80.04131591, 15.49364242], zoom: 20.2,
        say: (p) => `${Number(p.area_m2).toFixed(1)} m² · ${Number(p.height_max_m || 0).toFixed(1)} m tall`
                    + ` · ${Number(p.volume_m3 || 0).toFixed(1)} m³ in the road reserve`,
        colour: ["case", ["==", ["get", "is_building"], 1], "#DC2626", "#F97316"],
    },
    waterlog: {
        file: "spot_waterlog.geojson", label: "Where water stands",
        centre: [80.04822585, 15.49031184], zoom: 19.6,
        say: (p) => `${(Number(p.max_depth_m) * 100).toFixed(0)} cm deep · ${Number(p.area_m2).toFixed(0)} m²`
                    + ` · ${Number(p.volume_m3).toFixed(1)} m³ held`,
        colour: ["interpolate", ["linear"], ["coalesce", ["get", "max_depth_m"], 0],
                 0.03, "#93C5FD", 0.15, "#3B82F6", 0.35, "#1D4ED8"],
    },
    longitudinal: {
        file: "spot_longitudinal.geojson", label: "Longitudinal cracking",
        centre: [80.01514015, 15.50089729], zoom: 20.4,
        say: (p) => `Longitudinal crack · confidence ${Number(p.confidence || 0).toFixed(2)}`
                    + ` · ${Number(p.size_m || 0).toFixed(1)} m long`,
        colour: ["interpolate", ["linear"], ["coalesce", ["get", "confidence"], 0],
                 0.25, "#FDE68A", 0.45, "#F59E0B", 0.7, "#DC2626"],
    },
    repair_patch: {
        file: "spot_repair_patch.geojson", label: "Repair already carried out",
        centre: [80.01280868, 15.49874967], zoom: 20.4,
        say: (p) => `Repair patch · confidence ${Number(p.confidence || 0).toFixed(2)}`
                    + ` · ${Number(p.width_m || 0).toFixed(1)} × ${Number(p.height_m || 0).toFixed(1)} m`,
        colour: ["interpolate", ["linear"], ["coalesce", ["get", "confidence"], 0],
                 0.25, "#A7F3D0", 0.5, "#34D399", 0.75, "#059669"],
    },
    depth: {
        file: "spot_depth.geojson", label: "Pothole depth, measured",
        centre: [80.03605497, 15.50032166], zoom: 20.6,
        say: (p) => `${(Number(p.depth_max_m) * 100).toFixed(1)} cm deep · ${Number(p.area_m2).toFixed(2)} m²`
                    + ` · confidence ${Number(p.confidence || 0).toFixed(2)}`,
        colour: ["interpolate", ["linear"], ["coalesce", ["get", "depth_max_m"], 0],
                 0.02, "#FDE68A", 0.08, "#F59E0B", 0.18, "#DC2626"],
    },
};

/** Fly to a pinned spot and show the feature standing on it. */
export async function spotLayer(map, which) {
    const spec = SPOTS[which];
    if (!spec) return;
    _fx.stopSpin();
    _fx.clearMarkers();
    for (const id of clipLayers) dropLayer(map, id);
    clipLayers = [];

    await addOrtho(map);
    const data = await get(spec.file);
    const id = sid(`spot-${which}`);
    map.addSource(id, { type: "geojson", data });
    map.addLayer({ id: `${id}-fill`, type: "fill", source: id,
        paint: { "fill-color": spec.colour, "fill-opacity": 0,
                 "fill-opacity-transition": { duration: 900 } } });
    map.addLayer({ id: `${id}-line`, type: "line", source: id,
        paint: { "line-color": spec.colour,
                 "line-width": ["interpolate", ["linear"], ["zoom"], 15, 0.8, 21, 2.6],
                 "line-opacity": 0, "line-opacity-transition": { duration: 900 } } });
    clipLayers = [id];

    await _fx.fly(map, { center: spec.centre, zoom: spec.zoom, pitch: 0, bearing: 0, duration: 2400 });
    map.setPaintProperty(`${id}-fill`, "fill-opacity", 0.55);
    map.setPaintProperty(`${id}-line`, "line-opacity", 1);
    _fx.badge(map, `${spec.label} — ${data.features.length} here`);
    await _fx.wait(1500);

    // Off, then on: the only honest way to show that the polygon sits on
    // something real rather than being drawn over blank ground.
    map.setPaintProperty(`${id}-fill`, "fill-opacity", 0);
    map.setPaintProperty(`${id}-line`, "line-opacity", 0);
    _fx.badge(map, "Overlay off — the raw 3 cm image");
    await _fx.wait(1800);
    map.setPaintProperty(`${id}-fill`, "fill-opacity", 0.55);
    map.setPaintProperty(`${id}-line`, "line-opacity", 1);

    const onPoint = data.features[0];     // baked nearest-first
    _fx.badge(map, spec.say(onPoint?.properties || {}));
    await _fx.wait(1800);
    _fx.badge(map, null);
}

let clipBest = {};
let clipData = {};

/** Frame clip 13 — the block flown cleanest, so detail survives the zoom. */
export async function clipStart(map) {
    _fx.stopSpin();
    _fx.clearMarkers();
    _fx.badge(map, null);
    const st = await loadSummary();
    await addOrtho(map);
    const b = st.clip13_bounds;
    _fx.setPoi(map, false);
    await _fx.fly(map, { center: [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2],
                         zoom: 16.2, pitch: 0, bearing: 0, duration: 2800 });
    _fx.badge(map, "Clip 13 — the cleanest block of the 24-clip survey");
    await _fx.wait(1500);
    _fx.badge(map, null);
}

/** Draw one clip-13 layer and settle on its worst feature. */
export async function clipLayer(map, which) {
    const spec = CLIP[which];
    if (!spec) return;
    _fx.stopSpin();
    _fx.clearMarkers();

    for (const id of clipLayers) dropLayer(map, id);
    clipLayers = [];

    const data = await get(spec.file);
    clipData[which] = data;
    const id = sid(`clip-${which}`);
    map.addSource(id, { type: "geojson", data });
    map.addLayer({ id: `${id}-fill`, type: "fill", source: id,
        paint: { "fill-color": spec.colour, "fill-opacity": 0,
                 "fill-opacity-transition": { duration: 1000 } } });
    map.addLayer({ id: `${id}-line`, type: "line", source: id,
        paint: { "line-color": spec.colour,
                 "line-width": ["interpolate", ["linear"], ["zoom"], 15, 0.7, 21, 2.4],
                 "line-opacity": 0, "line-opacity-transition": { duration: 1000 } } });
    clipLayers = [id];

    let top = null, topV = -1;
    for (const f of data.features) {
        const v = spec.rank(f.properties || {});
        if (v > topV) { topV = v; top = f; }
    }
    clipBest[which] = top;

    map.setPaintProperty(`${id}-fill`, "fill-opacity", 0.55);
    map.setPaintProperty(`${id}-line`, "line-opacity", 1);
    _fx.badge(map, `${spec.label} — ${data.features.length.toLocaleString()} in this block`);
    await _fx.wait(1500);
    _fx.badge(map, null);

    const c = centreOf(top?.geometry);
    if (!c) return;
    await _fx.fly(map, { center: c, zoom: spec.zoom, pitch: 0, bearing: 0, duration: 2200 });
    await _fx.wait(400);
    map.setPaintProperty(`${id}-fill`, "fill-opacity", 0);
    map.setPaintProperty(`${id}-line`, "line-opacity", 0);
    _fx.badge(map, "Overlay off — the raw 3 cm image");
    await _fx.wait(1700);
    map.setPaintProperty(`${id}-fill`, "fill-opacity", 0.55);
    map.setPaintProperty(`${id}-line`, "line-opacity", 1);
    _fx.badge(map, spec.say(top.properties || {}));
    await _fx.wait(1500);
    _fx.badge(map, null);
}

/*
 * Costing. The depth layer already carries cost_inr per hole - volume to
 * fill, converted to tonnes of mix at the rate the estimate was built on -
 * so this beat recolours the same features by what each one costs and counts
 * the block's total up on screen. Nothing new is computed here; it is the
 * delivered number, shown.
 */
export async function clipCost(map) {
    const st = await loadSummary();
    const d = st.clip13_depth;
    // Stand on its own feet. Someone clicking Next quickly can land here
    // before the depth beat has finished loading, and a cost map with no
    // data behind it is the one thing this step must not be.
    if (!clipData.depth) {
        await addOrtho(map);
        clipData.depth = await get(CLIP.depth.file);
    }
    const id = sid("clip-depth");
    const COST_COLOUR = ["interpolate", ["linear"], ["coalesce", ["get", "cost_inr"], 0],
                         100, "#BBF7D0", 800, "#FACC15", 3000, "#DC2626"];
    if (map.getLayer(`${id}-fill`)) {
        map.setPaintProperty(`${id}-fill`, "fill-color", COST_COLOUR);
        map.setPaintProperty(`${id}-line`, "line-color", COST_COLOUR);
    }

    /*
     * A pothole is about half a metre across, which is below one pixel at the
     * zoom this beat pulls back to - so recolouring the polygons alone left
     * the map looking empty while the narration talked about a bill. Each
     * hole also gets a dot, sized by what it costs, which is what makes the
     * block read as a cost map rather than a list.
     */
    const pts = {
        type: "FeatureCollection",
        features: (clipData.depth?.features || []).map((f) => {
            const c = centreOf(f.geometry);
            return c && { type: "Feature", properties: f.properties, geometry: { type: "Point", coordinates: c } };
        }).filter(Boolean),
    };
    const pid = sid("cost-pts");
    if (map.getLayer(pid)) map.removeLayer(pid);
    if (map.getSource(pid)) map.removeSource(pid);
    map.addSource(pid, { type: "geojson", data: pts });
    map.addLayer({ id: pid, type: "circle", source: pid,
        paint: {
            "circle-color": COST_COLOUR,
            "circle-stroke-color": "#0B1220",
            "circle-stroke-width": 0.6,
            "circle-opacity": 0,
            "circle-opacity-transition": { duration: 900 },
            // Sized so the cheapest hole is still a legible dot at the zoom
            // this beat sits at, and the dearest is unmistakably bigger.
            "circle-radius": ["interpolate", ["linear"], ["zoom"],
                14, ["interpolate", ["linear"], ["coalesce", ["get", "cost_inr"], 0], 100, 2.5, 3000, 6],
                16, ["interpolate", ["linear"], ["coalesce", ["get", "cost_inr"], 0], 100, 5, 3000, 13],
                19, ["interpolate", ["linear"], ["coalesce", ["get", "cost_inr"], 0], 100, 12, 3000, 30]],
        } });
    if (!clipLayers.includes(pid)) clipLayers.push(pid);

    // Frame the block itself rather than a fixed zoom: the point of this beat
    // is the spread of cost across the whole of clip 13, and a zoom chosen by
    // hand showed a corner of it.
    const b = st.clip13_bounds;
    map.fitBounds([[b[0], b[1]], [b[2], b[3]]],
                  { padding: { top: 70, left: 40, right: 460, bottom: 170 },
                    duration: 2400, essential: true });
    await _fx.wait(2600);
    map.setPaintProperty(pid, "circle-opacity", 0.92);

    // Count the bill up rather than stating it: the number is the point.
    const total = d.cost_inr;
    const t0 = performance.now();
    const DUR = 2200;
    await new Promise((done) => {
        const step = () => {
            const k = Math.min(1, (performance.now() - t0) / DUR);
            const v = Math.round(total * (1 - Math.pow(1 - k, 3)));
            _fx.badge(map, `${d.measured} holes · ${d.volume_m3} m³ · ${d.tonnes} t of mix · ₹${v.toLocaleString("en-IN")}`);
            if (k < 1) requestAnimationFrame(step); else done();
        };
        requestAnimationFrame(step);
    });
    await _fx.wait(1800);
    _fx.badge(map, `At ₹${d.rate_inr_per_t.toLocaleString("en-IN")} per tonne — the whole city comes to ₹${(st.city_depth.cost_inr / 1e5).toFixed(1)} lakh`);
    await _fx.wait(2200);
    _fx.badge(map, null);
}

export function clipEnd(map) {
    _fx.stopSpin();
    _fx.clearMarkers();
    _fx.badge(map, null);
    for (const id of clipLayers) dropLayer(map, id);
    clipLayers = [];
    clipBest = {};
    clipData = {};
    if (map.getLayer(IMG)) map.removeLayer(IMG);
    if (map.getSource(IMG)) map.removeSource(IMG);
    map.setPadding({ top: 0, left: 0, right: 0, bottom: 0 });
    _fx.setPoi(map, true);
}
