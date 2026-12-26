import { useEffect, useRef, useState } from "react";
import { Box, Download, RotateCw, Square } from "lucide-react";
import mapboxgl from "mapbox-gl";
import { gpuBase, gpuOnlyFetch } from "../lib/modelApi";
import { featurePopupHTML, featureTitle } from "../lib/sopAttributes";
import { getSourceSafe, hasLayer, hasSource } from "../lib/mapSafe";

/*
 * 3D city model run, drawn on the basemap the operator already has on.
 *
 * Two layers. Every object the detectors found stands as a raised outline
 * from the moment it is found - at its measured height where the elevation
 * survey covers it - and as each 3D model finishes it takes its object's
 * place, at the outline's centre, in real metres. The run keeps filling in
 * while it works, so what is on screen is the pipeline as it happens.
 *
 * Model names stay off the screen: this is "the 3D city model", whatever
 * produced it.
 */

// The spotlight: everything OUTSIDE the drawn area, dimmed.
//
// One polygon whose outer ring is the whole world and whose holes are the
// AOI rings - so the fill covers the map everywhere except the area of
// interest. A mask drawn the other way round (fill the AOI, hope the rest
// shows through) cannot work: a fill paints where its geometry is, and
// "not here" is not a geometry Mapbox has.
const SRC_DIM = "s3d-dim";
const L_DIM = "s3d-dim-fill";
// Just inside the antimeridian and the poles. Exactly +-180/+-90 makes a
// ring that some projections fold onto itself, which renders as nothing at
// all - a mask that silently does not appear.
const WORLD = [[-179.9, -89.9], [179.9, -89.9], [179.9, 89.9], [-179.9, 89.9], [-179.9, -89.9]];

const SRC_OBJ = "s3d-objects";
const SRC_MOD = "s3d-models";
const L_OBJ = "s3d-objects-extrude";
const L_MOD = "s3d-models-layer";
const POLL_MS = 5000;
// Models are fetched here, a few at a time, and handed to the map by name.
// Letting the map ask for all of them at once (361 files, ~145 MB) swamped
// the server's tunnel: about half came back as errors with no CORS header,
// the browser dropped them, and the scene stayed raised outlines only.
// From the R2 bucket (Cloudflare) many at once; through the tunnel fewer.
const MODEL_CONCURRENCY_R2 = 12;
const MODEL_CONCURRENCY = 8;
const MODEL_RETRIES = 5;
// The Mapping panel's own result layers: the flat footprints drawn as the run
// finds them. Hidden from here when the operator wants only the 3D scene.
const FOOTPRINT_LAYERS = ["area-model-fill", "area-model-line", "area-model-label",
                          "area-model-centreline", "area-model-preview-fill",
                          "area-model-preview-line"];

const TONE = { building: "#d8cfbf", tree: "#4f8a3c", car: "#5b7fa8", truck: "#8a6fc0",
               bus: "#d06aa0", openplot: "#c9a56a" };

// Is [lng, lat] inside a ring / a GeoJSON polygon? Ray casting.
function inRing(pt, ring) {
    let inside = false;
    for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
        const [xi, yi] = ring[i], [xj, yj] = ring[j];
        if ((yi > pt[1]) !== (yj > pt[1])
            && pt[0] < ((xj - xi) * (pt[1] - yi)) / (yj - yi) + xi) inside = !inside;
    }
    return inside;
}
function inGeom(pt, g) {
    if (!g) return false;
    if (g.type === "Polygon") return inRing(pt, g.coordinates[0]);
    if (g.type === "MultiPolygon") return g.coordinates.some((p) => inRing(pt, p[0]));
    return false;
}
const LAYER_OF = { building: "buildings", tree: "trees", car: "vehicles", truck: "vehicles",
                   bus: "vehicles", openplot: "open_plots" };
const esc = (v) => String(v ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

// Height of a stand-in where no survey measured it - rough, and only until
// the model or a measurement replaces it.
function guessHeight(o) {
    if (o.h_meas) return o.h_meas;
    if (o.cls === "tree") return Math.max(3, 1.2 * Math.sqrt(o.area_m2 || 9));
    if (o.cls === "car") return 1.6;
    if (o.cls === "truck" || o.cls === "bus") return 3.0;
    if (o.cls === "openplot") return 0.15;
    return Math.min(12, 3.2 * (1 + Math.floor(Math.sqrt(o.area_m2 || 30) / 9)));
}

export default function Scene3DLayer({ map, jobId, status, aoi }) {
    const [scene, setScene] = useState(null);
    const [tilted, setTilted] = useState(false);
    const [spinning, setSpinning] = useState(false);
    const [show, setShow] = useState({ footprints: true, models: true, outlines: true,
                                       // On by default for a 3D run: the point of
                                       // generating a model of one block is to look
                                       // at that block.
                                       spotlight: true });
    const spinRef = useRef(0);
    const doneRef = useRef(false);
    // Models fetched and registered with the map: "id@version" -> map model name.
    const loadedRef = useRef(new Map());
    const inflightRef = useRef(new Set());
    // Presigned R2 links per model id, refreshed with every scene read; and
    // whether R2 answers this browser at all (no CORS rule on the bucket ->
    // it is dropped for the session and the tunnel serves the rest).
    const urlsRef = useRef({});
    const r2okRef = useRef(true);
    const aliveRef = useRef(true);
    const blobsRef = useRef([]);
    const [loadedN, setLoadedN] = useState(0);
    // "Export for QGIS": built on the server in the background, then downloaded.
    const [exp, setExp] = useState(null);       // null | {state, bytes, why}
    const exportRun = async () => {
        if (!jobId) return;
        try {
            setExp({ state: "building" });
            let r = await gpuOnlyFetch(`/area/${jobId}/export3d`, { method: "POST" });
            let d = await r.json();
            if (!r.ok) { setExp({ state: "failed", why: d?.detail || `HTTP ${r.status}` }); return; }
            for (let i = 0; i < 1200 && (d.state === "building" || d.state === "uploading"); i++) {
                setExp(d);
                await new Promise((res) => setTimeout(res, 3000));
                r = await gpuOnlyFetch(`/area/${jobId}/export3d`);
                d = await r.json();
            }
            setExp(d);
            if (d.state === "ready") {
                const a = document.createElement("a");
                // From the R2 bucket when the server put it there - straight
                // from Cloudflare, not through the server's tunnel.
                a.href = d.url || `${gpuBase()}/area/${jobId}/export3d?download=1`;
                a.download = `city3d_${jobId}.zip`;
                document.body.appendChild(a); a.click(); a.remove();
            }
        } catch (e) {
            setExp({ state: "failed", why: String(e?.message || e) });
        }
    };

    // ---- poll the run ------------------------------------------------------
    useEffect(() => {
        if (!jobId) return undefined;
        let gone = false;
        doneRef.current = false;
        const tick = async () => {
            try {
                const r = await gpuOnlyFetch(`/area/${jobId}/scene3d`);
                if (r.ok && !gone) {
                    const d = await r.json();
                    urlsRef.current = d.model_urls || {};
                    setScene(d);
                    // Finished, unless its models are still being copied to
                    // the bucket - then keep reading until the links arrive.
                    if (["done", "failed", "cancelled"].includes(d.status) && d.model_store !== "uploading")
                        doneRef.current = true;
                }
            } catch { /* the next tick tries again */ }
        };
        tick();
        const t = setInterval(() => { if (!doneRef.current) tick(); }, POLL_MS);
        return () => { gone = true; clearInterval(t); };
    }, [jobId]);

    // One more read when the job finishes, for the colour-graded models.
    useEffect(() => {
        if (!jobId || !["done"].includes(status)) return;
        const t = setTimeout(async () => {
            try {
                const r = await gpuOnlyFetch(`/area/${jobId}/scene3d`);
                if (r.ok) {
                    const d = await r.json();
                    urlsRef.current = d.model_urls || {};
                    setScene(d);
                }
            } catch { /* keep what is drawn */ }
        }, 1500);
        return () => clearTimeout(t);
    }, [jobId, status]);

    // ---- fetch the models, a few at a time ---------------------------------------
    useEffect(() => {
        if (!map || !scene || !jobId) return undefined;
        const v = scene.version || 1;
        const base = gpuBase();
        // Not restarted by the 5 s poll: a model already downloading keeps
        // going, and only new ones are queued.
        const key = (m) => `${m.id}@${v}`;
        const todo = (scene.models || []).filter(
            (m) => !loadedRef.current.has(key(m)) && !inflightRef.current.has(key(m)));
        if (!todo.length) return undefined;
        todo.forEach((m) => inflightRef.current.add(key(m)));
        aliveRef.current = true;
        let bump = null;
        const tick = () => {           // redraw at most twice a second, not per model
            if (bump) return;
            bump = setTimeout(() => { bump = null; if (aliveRef.current) setLoadedN(loadedRef.current.size); }, 500);
        };
        const one = async (m) => {
            const tunnel = `${base}/area/${jobId}/model/${String(m.id).padStart(5, "0")}.glb?v=${v}`;
            for (let a = 0; a < MODEL_RETRIES && aliveRef.current; a++) {
                const fromR2 = r2okRef.current && urlsRef.current[m.id];
                const url = fromR2 || tunnel;
                try {
                    let r;
                    try {
                        r = await fetch(url);
                    } catch (e) {
                        // A refused cross-site read throws here: R2 has no
                        // CORS rule for this site. Use the tunnel from now on.
                        if (fromR2) { r2okRef.current = false; a -= 1; continue; }
                        throw e;
                    }
                    if (!r.ok) throw new Error(`HTTP ${r.status}`);
                    const blob = await r.blob();
                    if (!aliveRef.current) return;
                    const href = URL.createObjectURL(blob);
                    blobsRef.current.push(href);
                    const name = `s3d-${jobId}-${m.id}-${v}`;
                    map.addModel(name, href);
                    loadedRef.current.set(key(m), name);
                    inflightRef.current.delete(key(m));
                    tick();
                    return;
                } catch {
                    await new Promise((res) => setTimeout(res, 1500 * (a + 1)));
                }
            }
            inflightRef.current.delete(key(m));   // gave up: a later poll may try it again
        };
        (async () => {
            const queue = [...todo];
            const worker = async () => { while (aliveRef.current && queue.length) await one(queue.shift()); };
            const n = Object.keys(urlsRef.current).length && r2okRef.current
                ? MODEL_CONCURRENCY_R2 : MODEL_CONCURRENCY;
            await Promise.all(Array.from({ length: n }, worker));
        })();
        return undefined;
    }, [map, scene, jobId]);

    // ---- draw ---------------------------------------------------------------
    useEffect(() => {
        if (!map || !scene) return;
        const v = scene.version || 1;
        // Only models that have arrived; the rest stand as raised outlines
        // until theirs does, so nothing is ever a hole in the scene.
        const ready = (scene.models || []).filter((m) => loadedRef.current.has(`${m.id}@${v}`));
        const modelled = new Set(ready.map((m) => m.id));
        const objFC = {
            type: "FeatureCollection",
            features: (scene.objects || [])
                .filter((o) => !modelled.has(o.id) && o.ring?.length > 3)
                .map((o) => ({
                    type: "Feature",
                    geometry: { type: "Polygon", coordinates: [o.ring] },
                    properties: { id: o.id, cls: o.cls, h: guessHeight(o),
                                  base: o.cls === "tree" ? guessHeight(o) * 0.35 : 0 },
                })),
        };
        const modFC = {
            type: "FeatureCollection",
            features: ready.map((m) => ({
                type: "Feature",
                geometry: { type: "Point", coordinates: [m.lon, m.lat] },
                properties: {
                    id: m.id, cls: m.cls, height_m: m.height_m,
                    "model-uri": loadedRef.current.get(`${m.id}@${v}`),
                },
            })),
        };
        const put = () => {
            if (hasSource(map, SRC_OBJ)) getSourceSafe(map, SRC_OBJ)?.setData(objFC);
            else map.addSource(SRC_OBJ, { type: "geojson", data: objFC });
            if (hasSource(map, SRC_MOD)) getSourceSafe(map, SRC_MOD)?.setData(modFC);
            else map.addSource(SRC_MOD, { type: "geojson", data: modFC });
            if (!hasLayer(map, L_OBJ)) {
                map.addLayer({
                    id: L_OBJ, type: "fill-extrusion", source: SRC_OBJ,
                    paint: {
                        "fill-extrusion-color": ["match", ["get", "cls"],
                            "tree", TONE.tree, "car", TONE.car, "truck", TONE.truck, "bus", TONE.bus,
                            "openplot", TONE.openplot, TONE.building],
                        "fill-extrusion-height": ["get", "h"],
                        "fill-extrusion-base": ["get", "base"],
                        "fill-extrusion-opacity": 0.92,
                    },
                });
            }
            if (!hasLayer(map, L_MOD)) {
                try {
                    map.addLayer({
                        id: L_MOD, type: "model", source: SRC_MOD,
                        layout: { "model-id": ["get", "model-uri"] },
                        paint: {
                            "model-scale": [1, 1, 1],
                            "model-rotation": [0, 0, 0],
                            "model-type": "common-3d",
                            "model-cast-shadows": true,
                            "model-receive-shadows": true,
                            "model-opacity": 1,
                        },
                    });
                } catch (e) {
                    // A map library without model layers still shows the
                    // raised outlines; say so once in the console.
                    console.warn("3D model layer unavailable:", e?.message || e);
                }
            }
        };
        if (map.isStyleLoaded()) put(); else map.once("idle", put);
    }, [map, scene, jobId, loadedN]);

    // ---- click a model or a raised outline: its attributes ----------------------------
    useEffect(() => {
        if (!map || !scene) return undefined;
        const onClick = (e) => {
            // Over a visible footprint the panel's own popup answers the click.
            if (show.footprints && hasLayer(map, "area-model-fill")
                && map.queryRenderedFeatures(e.point, { layers: ["area-model-fill"] }).length) return;
            const pt = [e.lngLat.lng, e.lngLat.lat];
            let obj = null;
            if (hasLayer(map, L_OBJ) && show.outlines) {
                const hit = map.queryRenderedFeatures(e.point, { layers: [L_OBJ] })[0];
                if (hit) obj = (scene.objects || []).find((o) => o.id === hit.properties.id);
            }
            if (!obj) {
                // A model stands on its outline, so the outline under the click
                // names it; the smallest wins where a tree overhangs a plot.
                const under = (scene.objects || []).filter((o) => o.ring?.length > 3 && inRing(pt, o.ring));
                under.sort((a, b) => (a.cls === "openplot") - (b.cls === "openplot") || a.area_m2 - b.area_m2);
                obj = under[0] || null;
            }
            if (!obj) return;
            const model = (scene.models || []).find((m) => m.id === obj.id);
            // The building's own attributes, as the run recorded them.
            let props = { layer: LAYER_OF[obj.cls] || obj.cls, area_m2: obj.area_m2 };
            try {
                const data = map.getSource("area-model-src")?.serialize?.()?.data;
                const f = (data?.features || []).find((ft) => inGeom(pt, ft.geometry)
                    && String(ft.properties?.layer || "buildings").toLowerCase() === props.layer);
                if (f) props = { ...f.properties, ...props, area_m2: f.properties?.area_m2 ?? obj.area_m2 };
            } catch { /* the outline's own figures are enough */ }
            if (obj.cls !== "building") props.kind = obj.cls;
            const state = model ? "built" : obj.model ? "being made" : "raised outline (past the model limit)";
            const extra = `<div style="margin-top:6px;border-top:1px solid #2a313c;padding-top:6px;font-size:11px">
                <b>3D model</b><table style="width:100%;margin-top:2px">
                <tr><td style="color:#8b949e">State</td><td>${esc(state)}</td></tr>
                ${model?.height_m != null ? `<tr><td style="color:#8b949e">Height (from the model)</td><td>${esc(model.height_m)} m</td></tr>` : ""}
                ${model?.fit_iou != null ? `<tr><td style="color:#8b949e">Fit to outline</td><td>${Math.round(model.fit_iou * 100)}%</td></tr>` : ""}
                <tr><td style="color:#8b949e">Object</td><td>${esc(obj.cls)} #${esc(obj.id)}</td></tr>
                </table></div>`;
            new mapboxgl.Popup({ maxWidth: "320px", className: "sop-popup" })
                .setLngLat(e.lngLat)
                .setHTML(featurePopupHTML(props, { title: featureTitle(props) }) + extra)
                .addTo(map);
        };
        map.on("click", onClick);
        return () => map.off("click", onClick);
    }, [map, scene, show.footprints, show.outlines]);

    // ---- spotlight: dim the map outside the drawn area --------------------------------
    //
    // Added UNDER the scene's own layers, not over them: a dim drawn on top
    // would grey the buildings it is meant to show off. `beforeId` puts it
    // below the first 3D layer that exists, and below nothing when neither
    // is up yet, which is the state during the first seconds of a run.
    useEffect(() => {
        if (!map) return;
        let cancelled = false;

        // The AOI arrives as the panel's own state - an ARRAY of features -
        // not a FeatureCollection. It was first wired to a ref read during
        // render, and a ref assigned inside an effect never re-renders the
        // child, so the prop stayed null and the mask was never added at
        // all: the toggle was on and nothing dimmed. Both shapes are
        // accepted now so neither spelling can break it again.
        const feats = Array.isArray(aoi) ? aoi : (aoi?.features || []);
        const rings = [];
        for (const f of feats) {
            const g = f?.geometry;
            if (!g) continue;
            // A drawn area is a Polygon; an uploaded boundary is often a
            // MultiPolygon. Every ring of either becomes a hole.
            if (g.type === "Polygon") rings.push(...(g.coordinates || []));
            else if (g.type === "MultiPolygon") {
                for (const poly of (g.coordinates || [])) rings.push(...poly);
            }
        }

        // No AOI? Use what the scene itself covers.
        //
        // A run REPLAYED from Recent runs draws its objects but does not put
        // the boundary back in the panel - the panel says "draw an area
        // first" while 2,724 objects sit on the map. The mask then had
        // nothing to cut a hole in and drew nothing, which looked exactly
        // like the feature being broken. The objects' own extent is the
        // honest answer to "what is this run about", and for a fresh run the
        // AOI above is used instead because it is the thing actually drawn.
        if (!rings.length && (scene?.objects || []).length) {
            let w = 180, s_ = 90, e = -180, n = -90;
            for (const o of scene.objects) {
                for (const c of (o.ring || [])) {
                    if (!Array.isArray(c) || c.length < 2) continue;
                    if (c[0] < w) w = c[0];
                    if (c[0] > e) e = c[0];
                    if (c[1] < s_) s_ = c[1];
                    if (c[1] > n) n = c[1];
                }
            }
            if (e > w && n > s_) {
                // A little air, so a building on the edge is not clipped by
                // the very mask meant to show it off. ~40 m.
                const pad = 0.0004;
                rings.push([[w - pad, s_ - pad], [e + pad, s_ - pad],
                            [e + pad, n + pad], [w - pad, n + pad], [w - pad, s_ - pad]]);
            }
        }

        const draw = () => {
            if (cancelled || !map.isStyleLoaded?.()) return;
            const wanted = show.spotlight && rings.length > 0;
            if (!wanted) {
                if (hasLayer(map, L_DIM)) map.removeLayer(L_DIM);
                if (hasSource(map, SRC_DIM)) map.removeSource(SRC_DIM);
                return;
            }
            const data = {
                type: "Feature", properties: {},
                geometry: { type: "Polygon", coordinates: [WORLD, ...rings] },
            };
            const src = getSourceSafe(map, SRC_DIM);
            if (src) { src.setData(data); return; }
            map.addSource(SRC_DIM, { type: "geojson", data });
            const under = hasLayer(map, L_OBJ) ? L_OBJ
                : hasLayer(map, L_MOD) ? L_MOD : undefined;
            map.addLayer({
                id: L_DIM, type: "fill", source: SRC_DIM,
                paint: {
                    "fill-color": "#05070a",
                    // Dark enough that the eye goes straight to the area,
                    // light enough that the surrounding streets still read -
                    // an operator checking a boundary needs to see what is
                    // just outside it.
                    "fill-opacity": 0.72,
                },
            }, under);
        };

        draw();
        // The panel and the scene both rebuild layers as a run streams in,
        // and a style reload drops anything added by hand.
        map.on("styledata", draw);
        return () => {
            cancelled = true;
            map.off("styledata", draw);
            if (hasLayer(map, L_DIM)) map.removeLayer(L_DIM);
            if (hasSource(map, SRC_DIM)) map.removeSource(SRC_DIM);
        };
    }, [map, aoi, show.spotlight, scene]);

    // ---- what is shown: footprints, 3D models, raised outlines ------------------------
    useEffect(() => {
        if (!map) return;
        const vis = (on) => (on ? "visible" : "none");
        const apply = () => {
            for (const l of FOOTPRINT_LAYERS) {
                if (hasLayer(map, l)) map.setLayoutProperty(l, "visibility", vis(show.footprints));
            }
            if (hasLayer(map, L_MOD)) map.setLayoutProperty(L_MOD, "visibility", vis(show.models));
            if (hasLayer(map, L_OBJ)) map.setLayoutProperty(L_OBJ, "visibility", vis(show.outlines));
        };
        apply();
        // The panel redraws its layers as results stream in; keep the choice.
        map.on("styledata", apply);
        return () => {
            map.off("styledata", apply);
            for (const l of FOOTPRINT_LAYERS) {
                if (hasLayer(map, l)) map.setLayoutProperty(l, "visibility", "visible");
            }
        };
    }, [map, show, scene]);

    // ---- remove everything when the run is closed ------------------------------
    useEffect(() => () => {
        aliveRef.current = false;
        if (!map) return;
        cancelAnimationFrame(spinRef.current);
        for (const l of [L_MOD, L_OBJ]) if (hasLayer(map, l)) map.removeLayer(l);
        for (const s of [SRC_MOD, SRC_OBJ]) if (hasSource(map, s)) map.removeSource(s);
        for (const name of loadedRef.current.values()) {
            try { if (map.hasModel(name)) map.removeModel(name); } catch { /* map gone */ }
        }
        loadedRef.current.clear();
        inflightRef.current.clear();
        for (const href of blobsRef.current) URL.revokeObjectURL(href);
        blobsRef.current = [];
    }, [map]);

    // ---- view controls -------------------------------------------------------------
    const tilt = (on) => {
        if (!map) return;
        setTilted(on);
        map.easeTo({ pitch: on ? 62 : 0, bearing: on ? map.getBearing() - 25 : 0,
                     zoom: on ? Math.max(map.getZoom(), 17) : map.getZoom(), duration: 1400 });
        if (!on) spin(false);
    };
    const spin = (on) => {
        setSpinning(on);
        cancelAnimationFrame(spinRef.current);
        if (!on || !map) return;
        if (map.getPitch() < 30) tilt(true);
        let last = performance.now();
        const step = (t) => {
            map.setBearing(map.getBearing() + (t - last) * 0.004);
            last = t;
            spinRef.current = requestAnimationFrame(step);
        };
        spinRef.current = requestAnimationFrame(step);
        // Any hand on the map stops the turn.
        const stop = () => { cancelAnimationFrame(spinRef.current); setSpinning(false); };
        map.once("mousedown", stop);
        map.once("touchstart", stop);
        map.once("wheel", stop);
    };
    useEffect(() => () => cancelAnimationFrame(spinRef.current), []);

    if (!scene) return null;
    const objs = scene.objects || [];
    const by = { building: 0, tree: 0, car: 0, truck: 0, bus: 0, openplot: 0 };
    for (const o of objs) by[o.cls] = (by[o.cls] || 0) + 1;
    const toModel = objs.filter((o) => o.model).length;
    const made = (scene.models || []).length;
    const onMap = Math.min(loadedN, made);
    const measured = objs.filter((o) => o.h_meas).length;
    const running = !["done", "failed", "cancelled"].includes(scene.status);

    return (
        <div className="space-y-1.5 border-t pt-2" style={{ borderColor: "var(--line)" }}>
            <div className="flex items-center justify-between text-[11px]">
                <span style={{ color: "var(--text-primary)" }}>
                    <Box size={11} className="mr-1 inline" /> 3D city model
                </span>
                <span className="mono" style={{ color: "var(--text-dim)" }}>
                    {made} / {toModel || "…"} in 3D{onMap < made ? ` · ${onMap} loaded` : ""}
                </span>
            </div>
            <div className="text-[10px]" style={{ color: "var(--text-dim)" }}>
                <span className="mono">{by.building}</span> buildings ·{" "}
                <span className="mono">{by.tree}</span> trees ·{" "}
                <span className="mono">{by.car}</span> cars
                {by.truck > 0 && <> · <span className="mono">{by.truck}</span> trucks</>}
                {by.bus > 0 && <> · <span className="mono">{by.bus}</span> buses</>}
                {by.openplot > 0 && <> · <span className="mono">{by.openplot}</span> open plots (fenced)</>}
                {measured > 0 && <> · <span className="mono">{measured}</span> with surveyed height</>}
            </div>
            {running && (
                <div className="text-[10px]" style={{ color: "var(--text-mute)" }}>
                    {objs.length ? "Models appear on the map as they finish; the rest stand as raised outlines."
                                 : "Finding the objects - they appear on the map as they are found."}
                </div>
            )}
            <div className="flex gap-1.5">
                <button type="button" onClick={() => tilt(!tilted)}
                        className="rounded border px-2 py-1 text-[10px]"
                        style={{ borderColor: tilted ? "var(--accent)" : "var(--line)",
                                 color: tilted ? "var(--accent)" : "var(--text-dim)" }}>
                    {tilted ? <><Square size={10} className="mr-1 inline" />Flat view</>
                            : <><Box size={10} className="mr-1 inline" />3D view</>}
                </button>
                <button type="button" onClick={() => spin(!spinning)}
                        className="rounded border px-2 py-1 text-[10px]"
                        style={{ borderColor: spinning ? "var(--accent)" : "var(--line)",
                                 color: spinning ? "var(--accent)" : "var(--text-dim)" }}>
                    <RotateCw size={10} className="mr-1 inline" />{spinning ? "Stop turning" : "Turn around"}
                </button>
            </div>
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[10px]"
                 style={{ color: "var(--text-dim)" }}>
                <span>Show:</span>
                {[["footprints", "Footprints"], ["models", "3D models"], ["outlines", "Raised outlines"],
                  ["spotlight", "Dim outside area"]]
                    .map(([k, label]) => (
                        <label key={k} className="flex cursor-pointer items-center gap-1">
                            <input type="checkbox" checked={show[k]}
                                   onChange={(e) => setShow((s) => ({ ...s, [k]: e.target.checked }))}
                                   className="accent-[var(--accent)]" />
                            {label}
                        </label>
                    ))}
            </div>
            {scene.status === "done" && made > 0 && (
                <div className="space-y-1">
                    <button type="button" onClick={exportRun} disabled={exp?.state === "building" || exp?.state === "uploading"}
                            className="w-full rounded-md border px-2 py-1 text-[10px]"
                            style={{ borderColor: "var(--line)", color: "var(--text-primary)" }}
                            title="A zip to share: open city3d.qgz in QGIS 3.34 or newer, then View > 3D Map Views > New 3D Map View. Also holds the GeoPackage, the imagery and one scene.glb for 3D Viewer or PowerPoint.">
                        <Download size={10} className="mr-1 inline" />
                        {exp?.state === "building" ? "Packing for QGIS… (a few minutes for a big run)"
                            : exp?.state === "uploading" ? "Uploading to cloud storage…"
                                : "Export for QGIS (3D package)"}
                    </button>
                    {exp?.state === "ready" && (
                        <p className="text-[10px]" style={{ color: "var(--text-dim)" }}>
                            Downloading ({Math.round((exp.bytes || 0) / 1e6)} MB). Unzip, open city3d.qgz and allow its macro - it adds the 3D models from the folder it is in.
                        </p>
                    )}
                    {exp?.state === "failed" && (
                        <p className="text-[10px]" style={{ color: "var(--danger, #e5484d)" }}>
                            Export failed: {exp.why}
                        </p>
                    )}
                </div>
            )}
        </div>
    );
}
