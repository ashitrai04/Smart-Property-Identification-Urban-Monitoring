import React, { useEffect, useRef, useState, useMemo } from "react";
import mapboxgl from "mapbox-gl";
import "mapbox-gl/dist/mapbox-gl.css";
import StatCard from "../components/StatCard";
import { Building, Building2, Car, Droplets, GitCompareArrows, Layers, LandPlot, Route, Trees } from "lucide-react";
import ONG from "../data/ongoleDashboard.json";
import { Pill } from "../components/ui";
import { addArcGISFeatureLayer, removeLayerGroup } from "../utils/mapLayers";
import { registerTour, unregisterTour } from "../tour/tourBus";
import {
    BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer,
    PieChart, Pie, Cell, Legend, AreaChart, Area, CartesianGrid,
} from "recharts";

const MAPBOX_TOKEN = import.meta.env.VITE_MAPBOX_TOKEN;

// ── District FeatureServer URLs (boundary = layer 0) ──
const DISTRICT_FS = {
    "Visakhapatnam": "https://services5.arcgis.com/73n8CSGpSSyHr1T9/arcgis/rest/services/final_visakhapatnam/FeatureServer",
    "Vijayawada": "https://services5.arcgis.com/73n8CSGpSSyHr1T9/arcgis/rest/services/vijayawada_layers/FeatureServer",
    "Guntur": "https://services5.arcgis.com/73n8CSGpSSyHr1T9/arcgis/rest/services/guntur_layer/FeatureServer",
    "Anantapur": "https://services5.arcgis.com/73n8CSGpSSyHr1T9/arcgis/rest/services/anantapur_layers/FeatureServer",
    "Nellore": "https://services5.arcgis.com/73n8CSGpSSyHr1T9/arcgis/rest/services/nellore_shpfiles/FeatureServer",
};

// ── District-wise dummy data ──
const DISTRICT_DATA = {
    "Visakhapatnam": {
        center: [83.25, 17.93], zoom: 11,
        stats: { properties: "2,84,103", plots: "72,418", water: "4,219", changes: "2,847", roads: "12,856", builtup: "428" },
        trends: { properties: 4.2, plots: 2.8, water: -1.3, changes: 12.4 },
        landUse: [{ name: "Built-up", value: 38, color: "#d97706" }, { name: "Vegetation", value: 24, color: "#16a34a" }, { name: "Agriculture", value: 16, color: "#65a30d" }, { name: "Water", value: 12, color: "#2563eb" }, { name: "Barren", value: 10, color: "#9ca3af" }],
        monthly: [{ month: "Jul", properties: 268000, changes: 340 }, { month: "Aug", properties: 272000, changes: 410 }, { month: "Sep", properties: 275000, changes: 280 }, { month: "Oct", properties: 278000, changes: 520 }, { month: "Nov", properties: 281000, changes: 380 }, { month: "Dec", properties: 284000, changes: 450 }],
    },
    "Vijayawada": {
        center: [80.62, 16.51], zoom: 11,
        stats: { properties: "1,98,472", plots: "48,291", water: "3,812", changes: "1,923", roads: "9,240", builtup: "312" },
        trends: { properties: 3.1, plots: 1.9, water: 0.5, changes: 8.7 },
        landUse: [{ name: "Built-up", value: 42, color: "#d97706" }, { name: "Vegetation", value: 18, color: "#16a34a" }, { name: "Agriculture", value: 20, color: "#65a30d" }, { name: "Water", value: 14, color: "#2563eb" }, { name: "Barren", value: 6, color: "#9ca3af" }],
        monthly: [{ month: "Jul", properties: 188000, changes: 220 }, { month: "Aug", properties: 190000, changes: 310 }, { month: "Sep", properties: 192000, changes: 190 }, { month: "Oct", properties: 194000, changes: 350 }, { month: "Nov", properties: 196000, changes: 270 }, { month: "Dec", properties: 198000, changes: 310 }],
    },
    "Guntur": {
        center: [80.45, 16.30], zoom: 11,
        stats: { properties: "1,76,830", plots: "52,108", water: "3,291", changes: "1,487", roads: "8,124", builtup: "286" },
        trends: { properties: 2.4, plots: 3.2, water: -0.8, changes: 6.3 },
        landUse: [{ name: "Built-up", value: 30, color: "#d97706" }, { name: "Vegetation", value: 22, color: "#16a34a" }, { name: "Agriculture", value: 28, color: "#65a30d" }, { name: "Water", value: 10, color: "#2563eb" }, { name: "Barren", value: 10, color: "#9ca3af" }],
        monthly: [{ month: "Jul", properties: 168000, changes: 170 }, { month: "Aug", properties: 170000, changes: 240 }, { month: "Sep", properties: 172000, changes: 150 }, { month: "Oct", properties: 174000, changes: 310 }, { month: "Nov", properties: 175000, changes: 200 }, { month: "Dec", properties: 177000, changes: 260 }],
    },
    "Anantapur": {
        center: [77.60, 14.68], zoom: 10,
        stats: { properties: "1,42,918", plots: "61,204", water: "2,108", changes: "982", roads: "6,892", builtup: "198" },
        trends: { properties: 1.8, plots: 4.1, water: -2.1, changes: 4.9 },
        landUse: [{ name: "Built-up", value: 22, color: "#d97706" }, { name: "Vegetation", value: 18, color: "#16a34a" }, { name: "Agriculture", value: 34, color: "#65a30d" }, { name: "Water", value: 6, color: "#2563eb" }, { name: "Barren", value: 20, color: "#9ca3af" }],
        monthly: [{ month: "Jul", properties: 136000, changes: 110 }, { month: "Aug", properties: 138000, changes: 160 }, { month: "Sep", properties: 139000, changes: 90 }, { month: "Oct", properties: 140000, changes: 200 }, { month: "Nov", properties: 141000, changes: 140 }, { month: "Dec", properties: 143000, changes: 180 }],
    },
    "Nellore": {
        center: [79.99, 14.44], zoom: 10,
        stats: { properties: "1,31,069", plots: "44,826", water: "4,862", changes: "1,284", roads: "5,744", builtup: "168" },
        trends: { properties: 2.9, plots: 2.0, water: 1.2, changes: 7.1 },
        landUse: [{ name: "Built-up", value: 26, color: "#d97706" }, { name: "Vegetation", value: 28, color: "#16a34a" }, { name: "Agriculture", value: 24, color: "#65a30d" }, { name: "Water", value: 14, color: "#2563eb" }, { name: "Barren", value: 8, color: "#9ca3af" }],
        monthly: [{ month: "Jul", properties: 124000, changes: 150 }, { month: "Aug", properties: 126000, changes: 200 }, { month: "Sep", properties: 127000, changes: 120 }, { month: "Oct", properties: 128000, changes: 260 }, { month: "Nov", properties: 130000, changes: 180 }, { month: "Dec", properties: 131000, changes: 220 }],
    },
};

// AP total (aggregated)
const AP_TOTAL = {
    stats: { properties: "12,48,392", plots: "3,21,847", water: "18,492", changes: "8,723", roads: "42,856", builtup: "1,392" },
    trends: { properties: 4.2, plots: 2.8, water: -1.3, changes: 12.4 },
    landUse: [{ name: "Built-up", value: 32, color: "#d97706" }, { name: "Vegetation", value: 22, color: "#16a34a" }, { name: "Agriculture", value: 24, color: "#65a30d" }, { name: "Water", value: 10, color: "#2563eb" }, { name: "Barren", value: 12, color: "#9ca3af" }],
    monthly: [{ month: "Jul", properties: 1120000, changes: 720 }, { month: "Aug", properties: 1145000, changes: 810 }, { month: "Sep", properties: 1168000, changes: 640 }, { month: "Oct", properties: 1192000, changes: 920 }, { month: "Nov", properties: 1218000, changes: 780 }, { month: "Dec", properties: 1248000, changes: 870 }],
};

// ── Ongole: measured, not dummy ──
// Every figure below comes from finished model runs over one area of the city
// (src/data/ongoleDashboard.json, written by local-server/dashboard_stats.py
// from the runs copied to the laptop). Re-run that script after new runs and
// the page follows.
const ONGOLE = "Ongole";
const fmt = (v, d = 0) => (v === null || v === undefined || Number.isNaN(v))
    ? "—" : Number(v).toLocaleString("en-IN", { maximumFractionDigits: d, minimumFractionDigits: d });
const sumVals = (o) => Object.values(o || {}).reduce((a, b) => a + (Number(b) || 0), 0);
const titleCase = (t) => String(t).replace(/[_-]+/g, " ").replace(/^./, (c) => c.toUpperCase());

const BC_COLOURS = { new: "#00E676", expanded: "#FF9100", redeveloped: "#D500F9", reduced: "#FFD600", demolished: "#FF1744" };
const RC_COLOURS = { new: "#22c55e", extended: "#4ade80", widened: "#86efac", demolished: "#ef4444" };

const ONG_ROW = {
    properties: fmt(ONG.buildings?.count),
    plots: fmt(ONG.open_plots?.count),
    water: fmt(ONG.water?.patches),
    changes: fmt(sumVals(ONG.building_change?.count)),
};

const DISTRICT_NAMES = [ONGOLE, ...Object.keys(DISTRICT_DATA)];

// Chart chrome in the console palette
const AXIS = { fontSize: 10, fill: "#64748B", fontFamily: "JetBrains Mono, monospace" };
const AXIS_DIM = { fontSize: 10, fill: "#92A0B5" };
const TOOLTIP = { background: "#131C2B", border: "1px solid #2A3A50", borderRadius: 6, color: "#E7ECF3", fontSize: 11, boxShadow: "0 4px 16px rgba(0,0,0,0.45)" };

export default function Home() {
    const mapContainerRef = useRef(null);
    const mapRef = useRef(null);
    const boundaryIdRef = useRef(null);
    const [selectedDistrict, setSelectedDistrict] = useState(ONGOLE);
    const isOngole = selectedDistrict === ONGOLE;

    // Expose district selection to the guided tour
    useEffect(() => {
        registerTour("home", { selectDistrict: (n) => setSelectedDistrict(n) });
        return () => unregisterTour("home");
    }, []);

    // Current data based on selection
    const data = (selectedDistrict && DISTRICT_DATA[selectedDistrict]) || AP_TOTAL;
    const s = data.stats;
    const t = data.trends;

    const ONG_STATS = [
        { icon: Building2, label: "Buildings detected", value: fmt(ONG.buildings?.count), color: "#2DD4BF" },
        { icon: Building, label: "Built footprint (km²)", value: fmt(ONG.buildings?.footprint_km2, 2), color: "#A78BFA" },
        { icon: LandPlot, label: `Open plots (${fmt(ONG.open_plots?.area_ha)} ha)`, value: fmt(ONG.open_plots?.count), color: "#34D399" },
        { icon: Droplets, label: "Water (ha)", value: fmt(ONG.water?.area_ha, 1), color: "#38BDF8" },
        { icon: Route, label: "Road network (km)", value: fmt(ONG.roads?.centreline_km, 1), color: "#FBBF24" },
        { icon: Car, label: "Parking lots", value: fmt(ONG.parking?.count), color: "#F472B6" },
    ];
    const bc = ONG.building_change?.count || {};
    const rc = ONG.road_change?.km || {};
    const wc = ONG.water_change?.area_ha || {};
    const gc = ONG.green_change?.area_ha || {};
    const fc = ONG.floor_change?.count || {};
    const ONG_CHANGE = [
        { icon: Building2, label: "New buildings", value: fmt(bc.new), color: "#00E676" },
        { icon: GitCompareArrows, label: "Buildings demolished", value: fmt(bc.demolished), color: "#FF1744" },
        { icon: Layers, label: "Surveyed buildings with added floors", value: fmt(fc["vertical-growth"]), color: "#F5A524" },
        { icon: Route, label: "New + extended roads (km)", value: fmt((rc.new || 0) + (rc.extended || 0), 1), color: "#22c55e" },
        { icon: Droplets, label: "Water encroached (ha)", value: fmt(wc.encroached, 1), color: "#ef4444" },
        { icon: Trees, label: "Green built over (ha)", value: fmt(gc.built_over, 1), color: "#E3000F" },
    ];
    const bcBars = ["new", "expanded", "redeveloped", "reduced", "demolished"]
        .filter((k) => bc[k] !== undefined).map((k) => ({ name: titleCase(k), value: bc[k], fill: BC_COLOURS[k] }));
    const rcBars = ["new", "extended", "widened", "demolished"]
        .filter((k) => rc[k] !== undefined).map((k) => ({ name: titleCase(k), value: rc[k], fill: RC_COLOURS[k] }));
    const ongLandUse = (ONG.land_use?.classes || []).map((c) => ({
        name: titleCase(c.name), value: c.percent, ha: c.area_ha,
        color: c.color && c.color.toUpperCase() !== "#FFFFFF" ? c.color : "#CBD5E1",
    }));

    const STATS = [
        { icon: Building2, label: "Total properties", value: s.properties, trend: t.properties, color: "#2DD4BF" },
        { icon: LandPlot, label: "Open plots", value: s.plots, trend: t.plots, color: "#34D399" },
        { icon: Droplets, label: "Water bodies", value: s.water, trend: t.water, color: "#38BDF8" },
        { icon: GitCompareArrows, label: "Change detections", value: s.changes, trend: t.changes, color: "#F5A524" },
        { icon: Route, label: "Road network (km)", value: s.roads, trend: 0, color: "#FBBF24" },
        { icon: Building, label: "Built-up (km²)", value: s.builtup, trend: 0, color: "#A78BFA" },
    ];

    const districtBarData = useMemo(() =>
        Object.keys(DISTRICT_DATA).map(name => ({ name, Properties: parseInt(DISTRICT_DATA[name].stats.properties.replace(/,/g, "")) })),
        []);

    useEffect(() => {
        mapboxgl.accessToken = MAPBOX_TOKEN;
        const map = new mapboxgl.Map({
            container: mapContainerRef.current,
            style: "mapbox://styles/mapbox/satellite-streets-v12",
            center: [80.0, 15.9],
            zoom: 6.2,
            interactive: true,
        });
        map.addControl(new mapboxgl.NavigationControl({ showCompass: false }), "top-right");
        mapRef.current = map;
        return () => { mapRef.current = null; map.remove(); };
    }, []);

    // Fly to district on selection + load boundary
    useEffect(() => {
        const map = mapRef.current;
        if (!map) return;

        // Remove old boundary
        if (boundaryIdRef.current) {
            removeLayerGroup(map, boundaryIdRef.current);
            boundaryIdRef.current = null;
        }

        const ONG_IDS = ["home-ongole-area-line", "home-ongole-area-fill", "home-ongole-boundary-line"];
        const clearOngole = () => {
            if (!map.getStyle()) return;
            ONG_IDS.forEach((id) => { if (map.getLayer(id)) map.removeLayer(id); });
            ["home-ongole-area", "home-ongole-boundary"].forEach((id) => { if (map.getSource(id)) map.removeSource(id); });
        };
        if (map.isStyleLoaded()) clearOngole();

        if (selectedDistrict === ONGOLE) {
            const [w, s, e, n] = ONG.area?.bounds || [80.0126, 15.4801, 80.0592, 15.5253];
            map.fitBounds([[w, s], [e, n]], { padding: 24, duration: 1500 });
            const add = () => {
                clearOngole();
                // The survey outline, where this deployment has it; the measured square either way.
                fetch("/data/ongole_boundary.geojson").then((r) => (r.ok ? r.json() : null)).then((gj) => {
                    if (!gj || mapRef.current !== map || !map.getSource("home-ongole-area") || map.getSource("home-ongole-boundary")) return;
                    map.addSource("home-ongole-boundary", { type: "geojson", data: gj });
                    map.addLayer({ id: "home-ongole-boundary-line", type: "line", source: "home-ongole-boundary",
                        paint: { "line-color": "#CCFF00", "line-width": 1.6, "line-opacity": 0.75, "line-dasharray": [2, 2] } },
                        map.getLayer("home-ongole-area-fill") ? "home-ongole-area-fill" : undefined);
                }).catch(() => {});
                map.addSource("home-ongole-area", { type: "geojson", data: { type: "Feature", properties: {},
                    geometry: { type: "Polygon", coordinates: [[[w, s], [e, s], [e, n], [w, n], [w, s]]] } } });
                map.addLayer({ id: "home-ongole-area-fill", type: "fill", source: "home-ongole-area",
                    paint: { "fill-color": "#2DD4BF", "fill-opacity": 0.08 } });
                map.addLayer({ id: "home-ongole-area-line", type: "line", source: "home-ongole-area",
                    paint: { "line-color": "#2DD4BF", "line-width": 2 } });
            };
            if (map.isStyleLoaded()) add();
            else map.once("load", add);
        } else if (selectedDistrict && DISTRICT_DATA[selectedDistrict]) {
            const d = DISTRICT_DATA[selectedDistrict];
            map.flyTo({ center: d.center, zoom: d.zoom, duration: 1500 });

            // Load boundary from ArcGIS
            const fs = DISTRICT_FS[selectedDistrict];
            if (fs) {
                const bId = `home-boundary-${selectedDistrict.toLowerCase().replace(/\s+/g, "-")}`;
                boundaryIdRef.current = bId;
                // Wait for map to be loaded/styled before adding layers
                const loadBoundary = () => {
                    addArcGISFeatureLayer(map, {
                        id: bId,
                        featureServerUrl: `${fs}/0`, // layer 0 = boundary
                        where: "1=1",
                        fit: false,
                        paintOverrides: {
                            fill: { "fill-color": "transparent", "fill-opacity": 0 },
                            glow: { "line-color": "#CCFF00", "line-width": 9, "line-opacity": 0.3, "line-blur": 6 },
                            outline: { "line-color": "#CCFF00", "line-width": 2.2 },
                        },
                    }).catch(err => console.warn("Home boundary load failed:", err));
                };
                if (map.isStyleLoaded()) loadBoundary();
                else map.once("load", loadBoundary);
            }
        } else {
            map.flyTo({ center: [80.0, 15.9], zoom: 6.2, duration: 1500 });
        }
    }, [selectedDistrict]);

    const scope = selectedDistrict || "Andhra Pradesh";
    const measuredOn = ONG.runs?.hisup?.finished || ONG.generated;

    return (
        <div className="flex flex-col gap-4">
            {/* Header */}
            <div className="page-head">
                <div>
                    <div className="page-eyebrow">Overview</div>
                    <h1 className="page-title">{scope} urban monitoring</h1>
                    <p className="page-sub">
                        {isOngole
                            ? <>Measured by the model runs over {fmt(ONG.area?.km2, 1)} km² of central Ongole (the teal square on the map), finished {measuredOn}. Change figures compare 2017 with 2026.</>
                            : "Property identification and land use, extracted by the segmentation model from satellite and drone imagery."}
                    </p>
                </div>
                <div className="flex items-end gap-2">
                    <label>
                        <span className="panel-title mb-1 block" style={{ fontSize: 10 }}>State</span>
                        <select disabled className="dark-select" style={{ width: "auto" }}>
                            <option>Andhra Pradesh</option>
                        </select>
                    </label>
                    <label>
                        <span className="panel-title mb-1 block" style={{ fontSize: 10 }}>District</span>
                        <select
                            value={selectedDistrict}
                            onChange={e => setSelectedDistrict(e.target.value)}
                            className="dark-select"
                            data-tour="home-district"
                            style={{ width: "auto", minWidth: 160 }}
                        >
                            <option value="">All districts</option>
                            {DISTRICT_NAMES.map(d => <option key={d} value={d}>{d}</option>)}
                        </select>
                    </label>
                </div>
            </div>

            {/* Stat cards — keyed by scope so they replay their entrance on change */}
            <div key={scope} className="stagger grid gap-3" style={{ gridTemplateColumns: "repeat(auto-fill, minmax(200px, 1fr))" }}>
                {(isOngole ? ONG_STATS : STATS).map((st) => <StatCard key={st.label} {...st} />)}
            </div>

            {isOngole && (
                <div className="dash-section">
                    <div className="dash-section-title">What changed, 2017 → 2026</div>
                    <div key={`${scope}-chg`} className="stagger grid gap-3" style={{ gridTemplateColumns: "repeat(auto-fill, minmax(200px, 1fr))" }}>
                        {ONG_CHANGE.map((st) => <StatCard key={st.label} {...st} />)}
                    </div>
                </div>
            )}

            {/* Charts + map */}
            <div className="grid gap-3" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(300px, 1fr))" }}>
                {isOngole ? (
                <div className="dash-section">
                    <div className="dash-section-title">Building change, 2017 → 2026 (buildings)</div>
                    <ResponsiveContainer width="100%" height={220}>
                        <BarChart data={bcBars} layout="vertical" margin={{ left: 0, right: 10 }}>
                            <XAxis type="number" tick={AXIS} axisLine={false} tickLine={false} tickFormatter={v => v >= 1000 ? `${(v / 1000).toFixed(0)}k` : v} />
                            <YAxis type="category" dataKey="name" tick={AXIS_DIM} axisLine={false} tickLine={false} width={90} />
                            <Tooltip formatter={v => fmt(v)} contentStyle={TOOLTIP} cursor={{ fill: "rgba(45,212,191,0.06)" }} />
                            <Bar dataKey="value" name="Buildings" radius={[0, 3, 3, 0]} animationDuration={700}>
                                {bcBars.map(d => <Cell key={d.name} fill={d.fill} />)}
                            </Bar>
                        </BarChart>
                    </ResponsiveContainer>
                </div>
                ) : (
                <div className="dash-section">
                    <div className="dash-section-title">Properties by district</div>
                    <ResponsiveContainer width="100%" height={220}>
                        <BarChart data={districtBarData} layout="vertical" margin={{ left: 0, right: 10 }}>
                            <XAxis type="number" tick={AXIS} axisLine={false} tickLine={false} tickFormatter={v => `${(v / 1000).toFixed(0)}k`} />
                            <YAxis type="category" dataKey="name" tick={AXIS_DIM} axisLine={false} tickLine={false} width={90} />
                            <Tooltip formatter={v => v.toLocaleString()} contentStyle={TOOLTIP} cursor={{ fill: "rgba(45,212,191,0.06)" }} />
                            <Bar dataKey="Properties" radius={[0, 3, 3, 0]} animationDuration={700}>
                                {districtBarData.map(d => (
                                    <Cell key={d.name} fill={!selectedDistrict || d.name === selectedDistrict ? "#2DD4BF" : "#22304A"} />
                                ))}
                            </Bar>
                        </BarChart>
                    </ResponsiveContainer>
                </div>
                )}

                <div className="dash-section" style={{ padding: 0 }}>
                    <div className="flex items-center justify-between px-3.5 pb-2 pt-3.5">
                        <div className="dash-section-title" style={{ marginBottom: 0 }}>{scope} · map</div>
                        <Pill colour="var(--signal)" mono>{isOngole ? "Measured area" : selectedDistrict ? "District" : "State"}</Pill>
                    </div>
                    <div ref={mapContainerRef} style={{ height: "236px", width: "100%" }} />
                </div>

                <div className="dash-section">
                    <div className="dash-section-title">
                        Land use distribution
                    </div>
                    {isOngole && ONG.land_use?.unclassified_percent ? (
                        <div style={{ fontSize: 10.5, color: "var(--text-dim, #92A0B5)", marginTop: -4 }}>
                            Shares of the {fmt(100 - ONG.land_use.unclassified_percent, 0)}% of ground the model could classify
                        </div>
                    ) : null}
                    <ResponsiveContainer width="100%" height={220}>
                        <PieChart>
                            <Pie data={isOngole ? ongLandUse : data.landUse} cx="50%" cy="45%" innerRadius={52} outerRadius={78} dataKey="value"
                                paddingAngle={2} stroke="#131C2B" strokeWidth={2} animationDuration={700}>
                                {(isOngole ? ongLandUse : data.landUse).map((e, i) => <Cell key={i} fill={e.color} />)}
                            </Pie>
                            <Legend iconSize={8} iconType="square" wrapperStyle={{ fontSize: 10, color: "#92A0B5" }} />
                            <Tooltip formatter={(v, _n, it) => it?.payload?.ha !== undefined ? `${v}% · ${fmt(it.payload.ha, 1)} ha` : `${v}%`} contentStyle={TOOLTIP} />
                        </PieChart>
                    </ResponsiveContainer>
                </div>
            </div>

            {/* Monthly trend (Ongole: road, water and green change) */}
            {isOngole ? (
            <div className="grid gap-3" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(300px, 1fr))" }}>
                <div className="dash-section">
                    <div className="dash-section-title">Road change, 2017 → 2026 (km)</div>
                    <ResponsiveContainer width="100%" height={200}>
                        <BarChart data={rcBars} margin={{ left: 0, right: 10, top: 5 }}>
                            <CartesianGrid strokeDasharray="3 3" stroke="rgba(42,58,80,0.55)" vertical={false} />
                            <XAxis dataKey="name" tick={AXIS_DIM} axisLine={false} tickLine={false} />
                            <YAxis tick={AXIS} axisLine={false} tickLine={false} />
                            <Tooltip formatter={v => `${fmt(v, 1)} km`} contentStyle={TOOLTIP} cursor={{ fill: "rgba(45,212,191,0.06)" }} />
                            <Bar dataKey="value" name="Length" radius={[3, 3, 0, 0]} animationDuration={700}>
                                {rcBars.map(d => <Cell key={d.name} fill={d.fill} />)}
                            </Bar>
                        </BarChart>
                    </ResponsiveContainer>
                </div>
                <div className="dash-section">
                    <div className="dash-section-title">Water and green cover, 2017 → 2026 (ha)</div>
                    <table className="data-table">
                        <thead><tr><th></th><th style={{ textAlign: "right" }}>Water</th><th style={{ textAlign: "right" }}>Green</th></tr></thead>
                        <tbody>
                            {[["retained", "Kept"], ["gained", "Gained"], ["encroached", "Encroached / built over"], ["receded", "Receded / bare"], ["lost_unclear", "Lost, cause unclear"]].map(([k, lab]) => (
                                <tr key={k}>
                                    <td>{lab}</td>
                                    <td className="mono" style={{ textAlign: "right" }}>{fmt(wc[k], 1)}</td>
                                    <td className="mono" style={{ textAlign: "right" }}>{fmt(k === "encroached" ? gc.built_over : k === "receded" ? gc.bare : gc[k], 1)}</td>
                                </tr>
                            ))}
                        </tbody>
                    </table>
                    <div style={{ fontSize: 10.5, color: "var(--text-dim, #92A0B5)", marginTop: 8 }}>
                        Floor check of {fmt(ONG.floor_change?.assessed)} surveyed buildings: {fmt(fc["vertical-growth"])} with added floors, {fmt(fc["possible-removal"])} possibly removed, {fmt(fc.consistent)} unchanged{fc.unassessed ? <>, and {fmt(fc.unassessed)} not assessed - mostly where the 2026 elevation surface is a copy of the 2017 storey layer, so there is no new height to compare</> : null}.
                    </div>
                </div>
            </div>
            ) : (
            <div className="dash-section">
                <div className="dash-section-title">Monthly property identification trend</div>
                <ResponsiveContainer width="100%" height={200}>
                    <AreaChart data={data.monthly} margin={{ left: 10, right: 10, top: 5 }}>
                        <defs>
                            <linearGradient id="trendFill" x1="0" y1="0" x2="0" y2="1">
                                <stop offset="0%" stopColor="#2DD4BF" stopOpacity={0.28} />
                                <stop offset="100%" stopColor="#2DD4BF" stopOpacity={0} />
                            </linearGradient>
                        </defs>
                        <CartesianGrid strokeDasharray="3 3" stroke="rgba(42,58,80,0.55)" vertical={false} />
                        <XAxis dataKey="month" tick={AXIS_DIM} axisLine={false} tickLine={false} />
                        <YAxis tick={AXIS} axisLine={false} tickLine={false} tickFormatter={v => v >= 1000000 ? `${(v / 1000000).toFixed(2)}M` : `${(v / 1000).toFixed(0)}k`} />
                        <Tooltip formatter={v => v.toLocaleString()} contentStyle={TOOLTIP} cursor={{ stroke: "#2A3A50" }} />
                        <Area type="monotone" dataKey="properties" stroke="#2DD4BF" fill="url(#trendFill)" strokeWidth={2} animationDuration={900}
                            activeDot={{ r: 4, fill: "#2DD4BF", stroke: "#0B1220", strokeWidth: 2 }} />
                    </AreaChart>
                </ResponsiveContainer>
            </div>
            )}

            {/* District table */}
            <div className="dash-section" data-tour="home-summary" style={{ padding: 0 }}>
                <div className="px-3.5 py-3" style={{ borderBottom: "1px solid var(--line)" }}>
                    <div className="dash-section-title" style={{ marginBottom: 0 }}>District-wise summary</div>
                </div>
                <div style={{ overflowX: "auto" }}>
                    <table className="data-table">
                        <thead>
                            <tr>
                                <th>District</th>
                                <th style={{ textAlign: "right" }}>Properties</th>
                                <th style={{ textAlign: "right" }}>Open plots</th>
                                <th style={{ textAlign: "right" }}>Water bodies</th>
                                <th style={{ textAlign: "right" }}>Changes</th>
                                <th style={{ textAlign: "center" }}>Status</th>
                            </tr>
                        </thead>
                        <tbody>
                            {DISTRICT_NAMES.map(name => {
                                const d = name === ONGOLE ? { stats: ONG_ROW } : DISTRICT_DATA[name];
                                const isSelected = selectedDistrict === name;
                                return (
                                    <tr key={name}
                                        onClick={() => setSelectedDistrict(isSelected ? "" : name)}
                                        style={{ cursor: "pointer", background: isSelected ? "var(--signal-dim)" : undefined, boxShadow: isSelected ? "inset 2px 0 0 var(--signal)" : undefined }}
                                    >
                                        <td style={{ fontWeight: 500, color: isSelected ? "var(--signal)" : "var(--text)" }}>{name}</td>
                                        <td className="mono" style={{ textAlign: "right" }}>{d.stats.properties}</td>
                                        <td className="mono" style={{ textAlign: "right" }}>{d.stats.plots}</td>
                                        <td className="mono" style={{ textAlign: "right" }}>{d.stats.water}</td>
                                        <td className="mono" style={{ textAlign: "right" }}>{d.stats.changes}</td>
                                        <td style={{ textAlign: "center" }}>
                                            {name === ONGOLE
                                                ? <Pill colour="var(--signal)">Measured · {fmt(ONG.area?.km2, 0)} km²</Pill>
                                                : <Pill colour="var(--ok)"><span className="live-dot" /> Active</Pill>}
                                        </td>
                                    </tr>
                                );
                            })}
                        </tbody>
                    </table>
                </div>
            </div>
        </div>
    );
}
