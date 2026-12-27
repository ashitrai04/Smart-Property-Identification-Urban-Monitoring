/*
 * Inland Water — primary productivity and water quality of standing inland
 * water bodies, from Sentinel-2.
 *
 * Everything this feature does happens on this one map. That is a deliberate
 * constraint, not a layout accident: the unit of work is a water body, the
 * water body is a place, and splitting "where it is", "what it reads" and
 * "what to do about it" across separate screens made the reader hold the
 * place in their head while looking at a table. Here the inventory, the
 * retrieval, the siting ranking, the provenance and the refusals are all
 * reachable without leaving the map, and the map always shows what the
 * panels are talking about.
 *
 * Two modes over the same polygons:
 *
 *   Survey  colours each body by the trophic class of its latest reading,
 *           and leaves every body nobody has observed in grey. The grey is
 *           the point — a planner must be able to see the gap in coverage
 *           rather than infer it from an absence of rows.
 *
 *   Siting  colours only the observed bodies, by their suitability score for
 *           one intervention. An unobserved tank is absent from this mode
 *           rather than ranked last, because ranking it would be ranking our
 *           own survey coverage.
 *
 * The retrieval itself is never run just because something was clicked.
 * Selecting a body shows its stored history immediately and costs nothing;
 * a new Sentinel-2 retrieval is an explicit action, because the Copernicus
 * free tier is shared with the rest of this platform.
 */
import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import mapboxgl from "mapbox-gl";
import "mapbox-gl/dist/mapbox-gl.css";
import {
    AlertTriangle, ChevronDown, ChevronUp, Droplets, Fish, Layers,
    PanelLeftClose, PanelLeftOpen, PlayCircle, Radio, Search, ShieldQuestion,
    SlidersHorizontal,
} from "lucide-react";
import { Button, Empty, Spinner, inputCls } from "../components/ui";
import { useBaseMap } from "../lib/mapPrefs";
import { useGpuStatus } from "../lib/modelApi";
import {
    OFFLINE, TROPHIC_COLOUR, TROPHIC_MEANING, floaterTone, iwDistricts,
    iwFloaters, iwInventory, iwObserved, iwSuitability, iwSummary,
    trophicColour,
} from "../lib/inlandWaterApi";
import InlandWaterReadout from "../components/InlandWaterReadout";
import FloaterPanel from "../components/FloaterPanel";
import { registerTour, unregisterTour } from "../tour/tourBus";
import { ReferenceSheet } from "../components/InlandWaterSheets";

const MAPBOX_TOKEN = import.meta.env.VITE_MAPBOX_TOKEN;

const SRC = "iw-bodies";
const FILL = "iw-bodies-fill";
const LINE = "iw-bodies-line";
const SEL_SRC = "iw-selected";
const SEL_LINE = "iw-selected-line";
const OVERLAY_SRC = "iw-overlay";
const OVERLAY_LAYER = "iw-overlay-layer";
/* Planned field floaters: the in-water half of the measurement. */
const FL_SRC = "iw-floaters";
const FL_HALO = "iw-floaters-halo";
const FL_DOT = "iw-floaters-dot";
const FL_LABEL = "iw-floaters-label";

/* Unsurveyed. Slate, low opacity: present on the map, visibly not measured. */
const UNOBSERVED = "#64748B";
/* Observed, but no readable water on that date — a dry or encroached bed. */
const DRY = "#785A3C";

/* Suitability bands, warm-to-cool so the ranking reads without a legend. */
const BAND_COLOUR = {
    "very high": "#22C55E",
    high: "#84CC16",
    moderate: "#F5A524",
    low: "#F97316",
    "very low": "#EF4444",
};

/*
 * What each colour means, in words a district fisheries officer can act on.
 * The limnological term stays as the heading - it is what a reviewer looks
 * for - and the plain meaning sits under it.
 */
const LEGEND = {
    survey: [
        ["Oligotrophic", TROPHIC_COLOUR.oligotrophic, TROPHIC_MEANING.oligotrophic.plain],
        ["Mesotrophic", TROPHIC_COLOUR.mesotrophic, TROPHIC_MEANING.mesotrophic.plain],
        ["Eutrophic", TROPHIC_COLOUR.eutrophic, TROPHIC_MEANING.eutrophic.plain],
        ["Hypereutrophic", TROPHIC_COLOUR.hypereutrophic, TROPHIC_MEANING.hypereutrophic.plain],
        ["Dry or built over", DRY, "Mapped as a water body but holding no water on this date — a drawdown, a seasonal tank out of season, or encroachment."],
        ["Not yet surveyed", UNOBSERVED, "Mapped and ready to measure. Select it and run a retrieval to add it to the survey."],
    ],
    siting: [
        ["Very high", BAND_COLOUR["very high"], "A strong candidate for this intervention on every criterion scored."],
        ["High", BAND_COLOUR.high, "A good candidate, with one criterion short of ideal."],
        ["Moderate", BAND_COLOUR.moderate, "Workable, and likely to need management input to perform."],
        ["Low", BAND_COLOUR.low, "Poorly matched to this intervention. Another use of the same water may score far higher."],
        ["Very low", BAND_COLOUR["very low"], "Not recommended for this intervention here."],
    ],
};

const INTERVENTIONS = [
    { key: "stocking", label: "Stocking" },
    { key: "cage_culture", label: "Cage culture" },
    { key: "remediation", label: "Remediation" },
];

export default function InlandWater() {
    const mapEl = useRef(null);
    const map = useRef(null);
    const [ready, setReady] = useState(false);
    const [baseMap] = useBaseMap();
    const gpu = useGpuStatus();

    const [districts, setDistricts] = useState([]);
    const [district, setDistrict] = useState("ahmedabad");
    const [inventory, setInventory] = useState(null);
    const [summary, setSummary] = useState(null);
    const [observed, setObserved] = useState({});
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState("");

    const [mode, setMode] = useState("survey");          // survey | siting
    const [intervention, setIntervention] = useState("stocking");
    const [ranking, setRanking] = useState(null);

    const [query, setQuery] = useState("");
    const [minAreaHa, setMinAreaHa] = useState(1);
    const [namedOnly, setNamedOnly] = useState(false);
    const [railOpen, setRailOpen] = useState(true);

    const [selected, setSelected] = useState(null);      // the GeoJSON feature
    const [overlayFor, setOverlayFor] = useState("");    // id whose raster is drawn
    const [sheet, setSheet] = useState("");              // "" | reliability | method | calibration
    const [legendOpen, setLegendOpen] = useState(true);  // expanded: terms explained

    /*
     * Planned field floaters.
     *
     * Kept beside the satellite layers rather than behind a separate page,
     * because the argument for the hardware is only legible next to the
     * thing it complements: the buoy pin sits inside the lake whose
     * chlorophyll the satellite measured, and the panel compares the two.
     */
    const [floaters, setFloaters] = useState(null);
    const [floaterOpen, setFloaterOpen] = useState(false);
    const [floaterFocus, setFloaterFocus] = useState("");
    const [floaterBody, setFloaterBody] = useState("");

    /* ── map boot ───────────────────────────────────────────────── */
    useEffect(() => {
        if (map.current || !mapEl.current) return;
        mapboxgl.accessToken = MAPBOX_TOKEN;
        const m = new mapboxgl.Map({
            container: mapEl.current,
            style: `mapbox://styles/mapbox/${baseMap}`,
            center: [72.58, 23.02],
            zoom: 9.2,
            attributionControl: true,
        });
        m.addControl(new mapboxgl.NavigationControl({ visualizePitch: false }), "bottom-right");
        m.addControl(new mapboxgl.ScaleControl({ unit: "metric" }), "bottom-right");
        m.on("load", () => setReady(true));
        map.current = m;
        return () => { m.remove(); map.current = null; };
        // Base map is handled by its own effect; re-creating the map on a
        // style change would throw away the sources with it.
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, []);

    /*
     * A base-map change replaces the whole style, and with it every source
     * and layer we added. Mapbox fires styledata once the new style is in,
     * which is the only safe moment to put ours back.
     */
    useEffect(() => {
        const m = map.current;
        if (!m || !ready) return;
        const current = m.getStyle()?.sprite || "";
        if (current.includes(baseMap)) return;
        setReady(false);
        m.once("styledata", () => setReady(true));
        m.setStyle(`mapbox://styles/mapbox/${baseMap}`);
    }, [baseMap, ready]);

    /* ── data ───────────────────────────────────────────────────── */
    useEffect(() => {
        let dead = false;
        iwDistricts()
            .then((d) => { if (!dead) setDistricts(d.districts || []); })
            .catch(() => { /* health is reported by the banner below */ });
        return () => { dead = true; };
    }, [gpu.ok]);

    const loadDistrict = useCallback(async (key) => {
        setLoading(true);
        setError("");
        /*
         * Clear the selection only when the district actually changes.
         *
         * This effect also re-runs whenever the node's health flips, and the
         * probe re-checks every 30 seconds — so a single blip used to close
         * the reader's open panel and throw away the camera, mid-sentence,
         * for no reason they could see.
         */
        setSelected((cur) => (cur && cur.properties.district === key ? cur : null));
        try {
            const [fc, sum, obs] = await Promise.all([
                iwInventory(key, { category: "standing" }),
                iwSummary(key),
                iwObserved(key),
            ]);
            setInventory(fc);
            setSummary(sum);
            setObserved(obs.observed || {});
        } catch (e) {
            setInventory(null);
            setObserved({});
            setError(e?.message === OFFLINE
                ? "No processing node is online, so the inventory cannot be "
                  + "loaded. This feature is served from the GPU server because "
                  + "that is where the Copernicus credentials live."
                : (e?.message || "could not load the inventory"));
        } finally {
            setLoading(false);
        }
    }, []);

    useEffect(() => { if (gpu.ok) loadDistrict(district); }, [district, gpu.ok, loadDistrict]);

    /*
     * Fold the trophic key down to its one-line strip while the floater
     * panel is open. Three expanded panels and a map leave no map: the key
     * is 310 px of explanation for a palette that is not what the reader is
     * looking at in that moment. It springs back when the panel closes.
     */
    useEffect(() => { if (floaterOpen) setLegendOpen(false); }, [floaterOpen]);

    /* The floater deployment plan for this district. Small and cheap. */
    useEffect(() => {
        if (!gpu.ok) return undefined;
        let dead = false;
        iwFloaters(district)
            .then((d) => !dead && setFloaters(d))
            .catch(() => !dead && setFloaters(null));
        return () => { dead = true; };
    }, [district, gpu.ok]);

    /* Siting needs the ranking; survey does not. */
    useEffect(() => {
        if (mode !== "siting" || !gpu.ok) return;
        let dead = false;
        iwSuitability(district, intervention)
            .then((r) => { if (!dead) setRanking(r); })
            .catch(() => { if (!dead) setRanking(null); });
        return () => { dead = true; };
    }, [mode, intervention, district, gpu.ok]);

    const scoreById = useMemo(() => {
        const out = {};
        for (const r of ranking?.ranked || []) out[r.water_body_id] = r;
        return out;
    }, [ranking]);

    /* ── what the map and the list both show ────────────────────── */
    const visible = useMemo(() => {
        const feats = (inventory?.features || []).filter((f) => {
            const p = f.properties;
            if ((p.area_ha || 0) < minAreaHa) return false;
            if (namedOnly && !p.named) return false;
            if (mode === "siting" && !scoreById[p.id]) return false;
            if (query.trim()) {
                const q = query.trim().toLowerCase();
                const hay = `${p.label || ""} ${p.name || ""} ${p.locality || ""}`.toLowerCase();
                if (!hay.includes(q)) return false;
            }
            return true;
        });
        /*
         * Colour is computed here rather than in a paint expression. The
         * inputs come from three different requests (inventory, observed,
         * ranking) and a Mapbox expression cannot join them; injecting the
         * resolved colour keeps one source of truth and one setData.
         */
        return feats.map((f) => {
            const p = f.properties;
            let fill = UNOBSERVED;
            let opacity = 0.25;
            if (mode === "siting") {
                fill = BAND_COLOUR[scoreById[p.id]?.band] || UNOBSERVED;
                opacity = 0.55;
            } else {
                const o = observed[p.id];
                if (o) {
                    fill = o.reportable && (o.water_ha || 0) > 0
                        ? trophicColour(o.trophic_class) : DRY;
                    opacity = 0.55;
                }
            }
            return { ...f, properties: { ...p, _fill: fill, _opacity: opacity } };
        });
    }, [inventory, minAreaHa, namedOnly, query, mode, scoreById, observed]);

    /* The list is the map's index: same features, biggest first. */
    const listed = useMemo(
        () => [...visible].sort((a, b) => {
            if (mode === "siting") {
                return (scoreById[b.properties.id]?.score ?? -1)
                     - (scoreById[a.properties.id]?.score ?? -1);
            }
            return (b.properties.area_ha || 0) - (a.properties.area_ha || 0);
        }).slice(0, 400),
        [visible, mode, scoreById]);

    /* ── paint ──────────────────────────────────────────────────── */
    useEffect(() => {
        const m = map.current;
        if (!m || !ready) return;
        const data = { type: "FeatureCollection", features: visible };

        if (!m.getSource(SRC)) {
            m.addSource(SRC, { type: "geojson", data });
            m.addLayer({
                id: FILL, type: "fill", source: SRC,
                paint: { "fill-color": ["get", "_fill"], "fill-opacity": ["get", "_opacity"] },
            });
            m.addLayer({
                id: LINE, type: "line", source: SRC,
                paint: {
                    "line-color": ["get", "_fill"],
                    "line-width": ["interpolate", ["linear"], ["zoom"], 9, 0.6, 14, 1.8],
                    "line-opacity": 0.9,
                },
            });
            m.addSource(SEL_SRC, { type: "geojson", data: { type: "FeatureCollection", features: [] } });
            m.addLayer({
                id: SEL_LINE, type: "line", source: SEL_SRC,
                paint: { "line-color": "#2DD4BF", "line-width": 2.6, "line-opacity": 1 },
            });
            /*
             * Look the clicked body up in our own data by id rather than
             * using the feature Mapbox hands back.
             *
             * Mapbox round-trips feature properties through its worker, and
             * anything nested comes back as a JSON *string*: `bbox` arrives
             * as "[72.5,23.0,72.6,23.1]" and `centroid` as "[72.6,23.0]".
             * Destructuring those gives single characters, so the camera
             * fit gets nonsense and `centroid[1].toFixed()` throws — taking
             * the whole page down with it, because a throw during render
             * unmounts the tree. Our own array is already correct, so the
             * id is the only thing worth taking from the click.
             */
            m.on("click", FILL, (e) => {
                const id = e.features?.[0]?.properties?.id;
                if (!id) return;
                const full = (inventoryRef.current?.features || [])
                    .find((x) => x.properties.id === id);
                if (full) setSelected(full);
            });
            m.on("mouseenter", FILL, () => { m.getCanvas().style.cursor = "pointer"; });
            m.on("mouseleave", FILL, () => { m.getCanvas().style.cursor = ""; });
        } else {
            m.getSource(SRC).setData(data);
        }

        /*
         * Hide the inventory fill for the body whose measured raster is on
         * screen. Pariag Reservoir is why: its mapped outline is 449 ha, it
         * held 54.66 ha of water on the date shown, and the amber fill over
         * the whole outline read as "the entire reservoir is eutrophic"
         * while the overlay underneath was saying the opposite. The outline
         * stays, so the mapped extent is still legible as an extent — but
         * what is coloured is what was measured.
         */
        if (m.getLayer(FILL)) {
            m.setFilter(FILL, overlayFor ? ["!=", ["get", "id"], overlayFor] : null);
        }
    }, [visible, ready, overlayFor]);

    /* Selection outline + camera. */
    useEffect(() => {
        const m = map.current;
        if (!m || !ready || !m.getSource(SEL_SRC)) return;
        m.getSource(SEL_SRC).setData({
            type: "FeatureCollection",
            features: selected ? [selected] : [],
        });
        if (selected?.properties?.bbox) {
            const [w, s, e, n] = selected.properties.bbox;
            m.fitBounds([[w, s], [e, n]], { padding: { top: 90, bottom: 90, left: railOpen ? 420 : 140, right: 460 }, duration: 700, maxZoom: 16 });
        }
        // railOpen is read for padding only; refitting on a rail toggle would
        // yank the camera while the reader is looking at the numbers.
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [selected, ready]);

    /*
     * Floater pins.
     *
     * Drawn as a halo plus a dot so a buoy stays findable over a dark lake
     * at low zoom, and coloured by dissolved oxygen against the CPCB
     * thresholds rather than by trophic state - the polygon underneath is
     * already saying what the satellite thinks, and a pin repeating it in
     * the same palette would add nothing. Where the two disagree, that
     * disagreement is the whole point of having both.
     */
    useEffect(() => {
        const m = map.current;
        if (!m || !ready) return;
        const data = floaters && floaters.features
            ? {
                type: "FeatureCollection",
                features: floaters.features.map((f) => ({
                    ...f,
                    properties: {
                        id: f.properties.id,
                        station: f.properties.station,
                        water_body_id: f.properties.water_body_id,
                        water_body: f.properties.water_body,
                        _tone: floaterTone(f.properties.latest?.do_mg_l),
                        _do: f.properties.latest?.do_mg_l ?? null,
                    },
                })),
            }
            : { type: "FeatureCollection", features: [] };

        if (!m.getSource(FL_SRC)) {
            m.addSource(FL_SRC, { type: "geojson", data });
            m.addLayer({
                id: FL_HALO, type: "circle", source: FL_SRC,
                paint: {
                    "circle-radius": ["interpolate", ["linear"], ["zoom"], 9, 5, 15, 13],
                    "circle-color": ["get", "_tone"],
                    "circle-opacity": 0.22,
                    "circle-stroke-width": 1,
                    "circle-stroke-color": ["get", "_tone"],
                    "circle-stroke-opacity": 0.55,
                },
            });
            m.addLayer({
                id: FL_DOT, type: "circle", source: FL_SRC,
                paint: {
                    "circle-radius": ["interpolate", ["linear"], ["zoom"], 9, 2.2, 15, 4.6],
                    "circle-color": ["get", "_tone"],
                    "circle-stroke-width": 1.2,
                    "circle-stroke-color": "#0B1220",
                },
            });
            m.addLayer({
                id: FL_LABEL, type: "symbol", source: FL_SRC,
                minzoom: 12,
                layout: {
                    "text-field": ["get", "id"],
                    "text-size": 10,
                    "text-offset": [0, 1.4],
                    "text-anchor": "top",
                    "text-allow-overlap": false,
                },
                paint: {
                    "text-color": "#E6EDF7",
                    "text-halo-color": "#0B1220",
                    "text-halo-width": 1.4,
                },
            });
            const open = (e) => {
                const p = e.features?.[0]?.properties;
                if (!p?.id) return;
                setFloaterBody(p.water_body_id);
                setFloaterFocus(p.id);
                setFloaterOpen(true);
                /* Open the water body too, so the satellite panel and the
                 * buoy panel are on screen together. That pairing is the
                 * argument; either one alone is half of it. */
                const full = (inventoryRef.current?.features || [])
                    .find((x) => x.properties.id === p.water_body_id);
                if (full) setSelected(full);
            };
            m.on("click", FL_DOT, open);
            m.on("click", FL_HALO, open);
            for (const l of [FL_DOT, FL_HALO]) {
                m.on("mouseenter", l, () => { m.getCanvas().style.cursor = "pointer"; });
                m.on("mouseleave", l, () => { m.getCanvas().style.cursor = ""; });
            }
        } else {
            m.getSource(FL_SRC).setData(data);
        }
    }, [floaters, ready]);

    /* The trophic overlay raster for whichever observation is on screen. */
    const showOverlay = useCallback((overlay, forId = "") => {
        const m = map.current;
        if (!m || !ready) return;
        if (m.getLayer(OVERLAY_LAYER)) m.removeLayer(OVERLAY_LAYER);
        if (m.getSource(OVERLAY_SRC)) m.removeSource(OVERLAY_SRC);
        if (!overlay?.png_base64 || !overlay?.bounds) { setOverlayFor(""); return; }
        setOverlayFor(forId);
        const [w, s, e, n] = overlay.bounds;
        m.addSource(OVERLAY_SRC, {
            type: "image",
            url: `data:image/png;base64,${overlay.png_base64}`,
            coordinates: [[w, n], [e, n], [e, s], [w, s]],
        });
        /* Under the floater pins: a buoy hidden by the raster it is there
         * to corroborate would defeat the point of drawing both. */
        m.addLayer({ id: OVERLAY_LAYER, type: "raster", source: OVERLAY_SRC,
                     paint: { "raster-opacity": 0.85, "raster-resampling": "nearest" } },
                   m.getLayer(SEL_LINE) ? SEL_LINE : undefined);
        /* Re-raise the pins: addLayer above inserted the raster below the
         * selection outline, but the buoy markers were added after it. */
        for (const l of [FL_HALO, FL_DOT, FL_LABEL]) {
            if (m.getLayer(l)) m.moveLayer(l);
        }
    }, [ready]);

    useEffect(() => { if (!selected) showOverlay(null); }, [selected, showOverlay]);

    const flyTo = useCallback((f) => setSelected(f), []);

    /*
     * Let the guided walkthrough drive this page.
     *
     * The tour operates the real controls rather than replaying a recording,
     * so what a viewer watches is this district's actual inventory and this
     * water body's actual measurements. If the data changes, the walkthrough
     * changes with it and cannot quietly go stale.
     */
    /*
     * The walkthrough reads the inventory through a ref, not through the
     * closure. Registering against the closure meant the handler captured
     * whatever `inventory` was at registration time — usually null, because
     * the tour starts while the district is still downloading — so `select`
     * found nothing, returned quietly, and the narration went on describing
     * a lake that was never opened.
     */
    const inventoryRef = useRef(null);
    inventoryRef.current = inventory;
    const floatersRef = useRef(null);
    floatersRef.current = floaters;

    useEffect(() => {
        registerTour("inlandwater", {
            district: (key) => setDistrict(key),
            mode: (m) => setMode(m),
            intervention: (k) => setIntervention(k),
            sheet: (k) => setSheet(k),
            legend: (open) => setLegendOpen(!!open),
            rail: (open) => setRailOpen(!!open),
            clear: () => setSelected(null),
            /*
             * Open the floater panel on a named buoy. Takes the station id
             * ("KNK-03") rather than an index, so a step reads as the thing
             * it is about and survives the fleet being re-ordered.
             */
            floater: async (stationId) => {
                if (!stationId) { setFloaterOpen(false); return true; }
                for (let i = 0; i < 60; i++) {
                    const f = (floatersRef.current?.features || [])
                        .find((x) => x.properties.id === stationId);
                    if (f) {
                        setFloaterBody(f.properties.water_body_id);
                        setFloaterFocus(f.properties.id);
                        setFloaterOpen(true);
                        map.current?.flyTo({
                            center: f.geometry.coordinates, zoom: 15.2, duration: 1100,
                        });
                        return true;
                    }
                    await new Promise((r) => setTimeout(r, 150));
                }
                console.warn("walkthrough: no floater", stationId);
                return false;
            },
            /*
             * Select by name, so a step reads "Kankaria Lake" not an OSM id.
             * Waits for the inventory rather than failing quietly: a tour
             * step that silently does nothing is worse than a slow one.
             */
            select: async (needle) => {
                const q = String(needle).toLowerCase();
                for (let i = 0; i < 80; i++) {
                    const f = (inventoryRef.current?.features || []).find(
                        (x) => String(x.properties.label || x.properties.name || "")
                            .toLowerCase().includes(q));
                    if (f) { setSelected(f); return true; }
                    await new Promise((r) => setTimeout(r, 150));
                }
                console.warn("walkthrough: no water body matching", needle);
                return false;
            },
            /* How many bodies the district actually holds, for the copy. */
            counts: () => ({
                standing: summary?.standing_count,
                assessable: summary?.assessable,
                surveyed: Object.keys(observed).length,
                area_ha: summary?.total_standing_area_ha,
            }),
        });
        return () => unregisterTour("inlandwater");
    }, [summary, observed]);

    /* ── render ─────────────────────────────────────────────────── */
    return (
        <div className="relative h-full w-full" style={{ background: "var(--ink)" }}>
            <div ref={mapEl} data-tour="iw-map" style={{ position: "absolute", inset: 0 }} />

            {/* Top bar: district, mode, provenance. Floats over the map. */}
            <div className="pointer-events-none absolute inset-x-0 top-0 z-20 flex flex-wrap items-start gap-2 p-3">
                <div data-tour="iw-district" className="pointer-events-auto flex items-center gap-2 rounded-[8px] px-2 py-1.5"
                     style={{ background: "var(--surface)", border: "1px solid var(--line)", boxShadow: "var(--sh-md)" }}>
                    <Droplets size={14} style={{ color: "var(--signal)" }} />
                    <select className={inputCls} style={{ width: 230 }}
                            value={district} onChange={(e) => setDistrict(e.target.value)}>
                        {districts.map((d) => (
                            <option key={d.key} value={d.key}>{d.label}</option>
                        ))}
                    </select>
                </div>

                <div data-tour="iw-mode" className="pointer-events-auto flex items-center gap-1 rounded-[8px] p-1"
                     style={{ background: "var(--surface)", border: "1px solid var(--line)", boxShadow: "var(--sh-md)" }}>
                    <Button variant={mode === "survey" ? "active" : "subtle"} onClick={() => setMode("survey")}>
                        <Layers size={13} /> Survey
                    </Button>
                    <Button variant={mode === "siting" ? "active" : "subtle"} onClick={() => setMode("siting")}>
                        <Fish size={13} /> Siting
                    </Button>
                </div>

                {mode === "siting" && (
                    <div className="pointer-events-auto flex items-center gap-2 rounded-[8px] px-2 py-1.5"
                         style={{ background: "var(--surface)", border: "1px solid var(--line)", boxShadow: "var(--sh-md)" }}>
                        <SlidersHorizontal size={13} style={{ color: "var(--text-mute)" }} />
                        <select className={inputCls} style={{ width: 150 }}
                                value={intervention} onChange={(e) => setIntervention(e.target.value)}>
                            {INTERVENTIONS.map((i) => (
                                <option key={i.key} value={i.key}>{i.label}</option>
                            ))}
                        </select>
                    </div>
                )}

                {/* Field floaters. Sits beside the satellite controls
                    deliberately: it is the other half of the same
                    measurement, not a separate product. */}
                {!!floaters?.features?.length && (
                    <div data-tour="iw-floaters-btn"
                         className="pointer-events-auto flex items-center gap-1 rounded-[8px] p-1"
                         style={{ background: "var(--surface)", border: "1px solid var(--line)", boxShadow: "var(--sh-md)" }}>
                        <Button variant={floaterOpen ? "active" : "subtle"}
                                onClick={() => {
                                    if (floaterOpen) { setFloaterOpen(false); return; }
                                    /* Open on whichever buoy was last looked
                                     * at, else the first, and take the camera
                                     * with it — a panel describing a mooring
                                     * 90 km off screen explains nothing. */
                                    const feat = floaters.features
                                        .find((x) => x.properties.id === floaterFocus)
                                        || floaters.features[0];
                                    const f = feat.properties;
                                    setFloaterBody(f.water_body_id);
                                    setFloaterFocus(f.id);
                                    setFloaterOpen(true);
                                    const full = (inventoryRef.current?.features || [])
                                        .find((x) => x.properties.id === f.water_body_id);
                                    if (full) setSelected(full);
                                    map.current?.flyTo({
                                        center: feat.geometry.coordinates,
                                        zoom: 15.2, duration: 1200,
                                    });
                                }}>
                            <Radio size={13} /> Floaters
                            <span className="mono ml-1 text-[10px]" style={{ opacity: 0.75 }}>
                                {floaters.features.length}
                            </span>
                        </Button>
                    </div>
                )}

                {/* The walkthrough is offered where the feature is, not only
                    from the command bar: someone who lands on this screen
                    cold needs it more than someone who went looking. */}
                <div className="pointer-events-auto ml-auto flex items-center gap-1 rounded-[8px] p-1"
                     style={{ background: "var(--surface)", border: "1px solid var(--line)", boxShadow: "var(--sh-md)" }}>
                    <Button variant="primary"
                            onClick={() => window.dispatchEvent(
                                new CustomEvent("sp:tour", { detail: { tour: "inland" } }))}>
                        <PlayCircle size={13} /> Walkthrough
                    </Button>
                </div>

                <div data-tour="iw-refs" className="pointer-events-auto flex items-center gap-1 rounded-[8px] p-1"
                     style={{ background: "var(--surface)", border: "1px solid var(--line)", boxShadow: "var(--sh-md)" }}>
                    <Button variant={sheet === "reliability" ? "active" : "subtle"}
                            onClick={() => setSheet(sheet === "reliability" ? "" : "reliability")}>
                        <ShieldQuestion size={13} /> Accuracy &amp; scope
                    </Button>
                    <Button variant={sheet === "method" ? "active" : "subtle"}
                            onClick={() => setSheet(sheet === "method" ? "" : "method")}>
                        Method
                    </Button>
                    <Button variant={sheet === "calibration" ? "active" : "subtle"}
                            onClick={() => setSheet(sheet === "calibration" ? "" : "calibration")}>
                        Calibration
                    </Button>
                </div>
            </div>

            {/* Left rail: the map's index. */}
            {railOpen ? (
                <div data-tour="iw-rail" className="absolute bottom-3 left-3 top-[60px] z-10 flex w-[300px] flex-col overflow-hidden rounded-[8px]"
                     style={{ background: "var(--surface)", border: "1px solid var(--line)", boxShadow: "var(--sh-lg)" }}>
                    <div className="flex items-center justify-between gap-2 px-3 py-2"
                         style={{ borderBottom: "1px solid var(--line)" }}>
                        <span className="panel-title">Water bodies</span>
                        <Button variant="subtle" onClick={() => setRailOpen(false)} aria-label="Hide list">
                            <PanelLeftClose size={14} />
                        </Button>
                    </div>

                    <div data-tour="iw-filters" className="space-y-2 px-3 py-2" style={{ borderBottom: "1px solid var(--line)" }}>
                        <div className="relative">
                            <Search size={13} className="absolute left-2 top-1/2 -translate-y-1/2"
                                    style={{ color: "var(--text-mute)" }} />
                            <input className={inputCls} style={{ paddingLeft: 26 }} placeholder="Search by name…"
                                   value={query} onChange={(e) => setQuery(e.target.value)} />
                        </div>
                        <label className="flex items-center justify-between text-[11px]" style={{ color: "var(--text-dim)" }}>
                            <span>Minimum area</span>
                            <span className="mono" style={{ color: "var(--text)" }}>{minAreaHa} ha</span>
                        </label>
                        <input type="range" min={0} max={50} step={0.5} value={minAreaHa}
                               onChange={(e) => setMinAreaHa(Number(e.target.value))}
                               className="w-full" style={{ accentColor: "var(--signal)" }} />
                        <label className="flex cursor-pointer items-center gap-2 text-[11px]" style={{ color: "var(--text-dim)" }}>
                            <input type="checkbox" checked={namedOnly} style={{ accentColor: "var(--signal)" }}
                                   onChange={(e) => setNamedOnly(e.target.checked)} />
                            Named only
                        </label>
                    </div>

                    {summary && (
                        <div data-tour="iw-counts" className="px-3 py-2 text-[11px] leading-relaxed"
                             style={{ color: "var(--text-mute)", borderBottom: "1px solid var(--line)" }}>
                            <span className="mono" style={{ color: "var(--text)" }}>{summary.standing_count}</span> standing ·{" "}
                            <span className="mono" style={{ color: "var(--text)" }}>{summary.assessable}</span> assessable ·{" "}
                            <span className="mono" style={{ color: "var(--text)" }}>{Object.keys(observed).length}</span> surveyed
                            <div className="mt-1">
                                {summary.assessable} are 1 ha or larger, which Sentinel-2 measures at full
                                accuracy. The rest are mapped and screened.
                            </div>
                            {/*
                              * Snapshot date, on screen.
                              *
                              * "Is this current?" is the first question anyone
                              * sensibly asks of a base layer, and the honest
                              * answer here is good — these polygons are pulled
                              * live from Overpass. Saying when, in the product,
                              * is cheaper than being asked.
                              */}
                            {summary.metadata?.fetched && (
                                <div className="mt-1.5 pt-1.5" style={{ borderTop: "1px solid var(--line-soft)" }}>
                                    OpenStreetMap via Overpass, pulled{" "}
                                    <span className="mono" style={{ color: "var(--text-dim)" }}>
                                        {summary.metadata.fetched.slice(0, 10)}
                                    </span>
                                    . Licensed ODbL.
                                </div>
                            )}
                        </div>
                    )}

                    <div className="min-h-0 flex-1 overflow-y-auto">
                        {loading && (
                            <div className="px-3 py-4 text-[12px]" style={{ color: "var(--text-dim)" }}>
                                <span className="flex items-center gap-2"><Spinner /> loading inventory…</span>
                                {/* An uncached district is fetched from Overpass on
                                    first use. That takes minutes, and an unexplained
                                    spinner for that long reads as a hang. */}
                                {districts.find((d) => d.key === district)?.cached === false && (
                                    <p className="mt-2 text-[11px] leading-relaxed" style={{ color: "var(--text-mute)" }}>
                                        First visit to this district: the water-body inventory is being fetched
                                        from OpenStreetMap. This takes a few minutes and is cached afterwards.
                                    </p>
                                )}
                            </div>
                        )}
                        {!loading && error && (
                            <div className="px-3 py-3 text-[11px] leading-relaxed" style={{ color: "var(--alert)" }}>
                                <AlertTriangle size={13} className="mb-1" /> {error}
                            </div>
                        )}
                        {!loading && !error && listed.length === 0 && (
                            <Empty>
                                {mode === "siting"
                                    ? "Siting ranks water bodies that have been measured. Pick one on the map and run a retrieval to add it to the ranking."
                                    : "No water body matches these filters."}
                            </Empty>
                        )}
                        {listed.map((f) => {
                            const p = f.properties;
                            const o = observed[p.id];
                            const r = scoreById[p.id];
                            const active = selected?.properties?.id === p.id;
                            return (
                                <button key={p.id} onClick={() => flyTo(f)}
                                        className="flex w-full items-center gap-2 px-3 py-2 text-left transition-colors"
                                        style={{
                                            background: active ? "var(--signal-dim)" : "transparent",
                                            borderLeft: `2px solid ${active ? "var(--signal)" : "transparent"}`,
                                        }}>
                                    <span className="h-2.5 w-2.5 shrink-0 rounded-sm" style={{ background: p._fill }} />
                                    <span className="min-w-0 flex-1">
                                        <span className="block truncate text-[12px]" style={{ color: "var(--text)" }}>
                                            {p.label || p.name || "Water body"}
                                        </span>
                                        <span className="mono block truncate text-[10px]" style={{ color: "var(--text-mute)" }}>
                                            {(p.area_ha ?? 0).toFixed(1)} ha
                                            {mode === "siting" && r?.score != null && ` · score ${r.score}`}
                                            {mode === "survey" && o?.trophic_class
                                                && ` · ${TROPHIC_MEANING[o.trophic_class]?.short || o.trophic_class}`}
                                            {mode === "survey" && !o && " · not yet surveyed"}
                                        </span>
                                    </span>
                                </button>
                            );
                        })}
                    </div>
                </div>
            ) : (
                <Button variant="ghost" onClick={() => setRailOpen(true)}
                        className="absolute left-3 top-[60px] z-10"
                        style={{ background: "var(--surface)", boxShadow: "var(--sh-md)" }}>
                    <PanelLeftOpen size={14} /> Water bodies
                </Button>
            )}

            {/*
              * Legend.
              *
              * It used to be six bare words - "oligotrophic, mesotrophic,
              * eutrophic, hypereutrophic" - which is the correct vocabulary
              * and tells a fisheries officer nothing. Each class now carries
              * what it means for fish, because the colour on the map is
              * useless to someone who cannot read the key.
              */}
            <div data-tour="iw-legend" className="absolute bottom-3 z-10 rounded-[8px]"
                 style={{ left: floaterOpen ? 380 : (railOpen ? 316 : 12), background: "var(--surface)", border: "1px solid var(--line)", boxShadow: "var(--sh-md)", width: 310 }}>
                <button onClick={() => setLegendOpen((v) => !v)}
                        className="flex w-full items-center gap-2 px-3 py-2 text-left">
                    <span className="panel-title flex-1">
                        {mode === "siting" ? "Suitability for this use" : "How productive the water is"}
                    </span>
                    {legendOpen ? <ChevronDown size={13} style={{ color: "var(--text-mute)" }} />
                                : <ChevronUp size={13} style={{ color: "var(--text-mute)" }} />}
                </button>

                {!legendOpen && (
                    <div className="flex flex-wrap gap-x-3 gap-y-1 px-3 pb-2">
                        {LEGEND[mode].map(([label, colour]) => (
                            <span key={label} className="flex items-center gap-1 text-[10px]" style={{ color: "var(--text-dim)" }}>
                                <span className="h-2 w-2 rounded-sm" style={{ background: colour }} /> {label}
                            </span>
                        ))}
                    </div>
                )}

                {legendOpen && (
                    <div className="px-3 pb-2">
                        {LEGEND[mode].map(([label, colour, meaning]) => (
                            <div key={label} className="flex gap-2 py-1"
                                 style={{ borderTop: "1px solid var(--line-soft)" }}>
                                <span className="mt-[4px] h-2.5 w-2.5 shrink-0 rounded-sm" style={{ background: colour }} />
                                <div className="min-w-0">
                                    <div className="text-[11px]" style={{ color: "var(--text)" }}>{label}</div>
                                    <div className="text-[10px] leading-snug" style={{ color: "var(--text-mute)" }}>{meaning}</div>
                                </div>
                            </div>
                        ))}
                    </div>
                )}
            </div>

            {/* The readout. Only ever about the body outlined on the map. */}
            {selected && (
                <InlandWaterReadout
                    key={selected.properties.id}
                    feature={selected}
                    district={district}
                    onClose={() => setSelected(null)}
                    onOverlay={(o) => showOverlay(o, selected.properties.id)}
                    onObserved={() => iwObserved(district).then((o) => setObserved(o.observed || {})).catch(() => {})}
                />
            )}

            {/* The floater panel. Overlays the rail rather than squeezing
                the map: both are left-hand furniture and only one of them
                is the subject at a time. */}
            {floaterOpen && (
                <FloaterPanel
                    waterBodyId={floaterBody}
                    waterBodyName={
                        (floaters?.features || [])
                            .find((f) => f.properties.water_body_id === floaterBody)
                            ?.properties.water_body || ""}
                    focusId={floaterFocus}
                    onClose={() => setFloaterOpen(false)}
                    onFocus={(f) => {
                        setFloaterFocus(f.id);
                        map.current?.flyTo({ center: [f.lon, f.lat], zoom: 15.4, duration: 900 });
                    }}
                />
            )}

            {/* Node banner. The feature is honest about needing a node. */}
            {!gpu.ok && (
                <div className="absolute inset-x-0 bottom-0 z-30 flex items-center justify-center gap-2 px-3 py-2 text-[11px]"
                     style={{ background: "var(--alert-dim)", borderTop: "1px solid var(--alert)", color: "var(--alert)" }}>
                    <AlertTriangle size={13} />
                    No processing node is online. The inventory, the retrievals and the stored history are all served from the GPU server.
                </div>
            )}

            {sheet && <ReferenceSheet tab={sheet} onTab={setSheet} onClose={() => setSheet("")} />}
        </div>
    );
}
