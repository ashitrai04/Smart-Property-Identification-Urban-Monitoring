import { useCallback, useEffect, useRef, useState } from "react";
import mapboxgl from "mapbox-gl";
import { ChevronDown, ChevronRight, Crosshair, Droplets, Image as ImageIcon, LandPlot, Route, ScanSearch, Building2 } from "lucide-react";
import { gpuBase, probeGpu, useGpuStatus } from "../lib/modelApi";
import { GRID_BEFORE, clipNumber } from "./DroneGrid";
import { imageryBeforeId } from "../lib/mapOrder";
import { Empty, Spinner, ToggleRow } from "./ui";
import { registerTour, unregisterTour } from "../tour/tourBus";
import { getSourceSafe, hasLayer, hasSource } from "../lib/mapSafe";
import { LAYER_COLOUR as C } from "../lib/layerPalette";

/*
 * Drone imagery of a district (Ongole, Guntur) + its detection layers, in the left rail as ordinary layers:
 *   road damage (road-gated potholes / cracks), buildings, roads, water bodies, open areas.
 * Everything comes from the GPU server: the latest finished job of each kind for the
 * imagery. Vectors load for the visible area only, from a sensible zoom, and sit beneath
 * the Ongole grid so its boundary stays on top.
 */
const DETECTIONS = [
    // "refine" = seamless, cleaned, SAM-sharpened version of a segmentation (+ re-checked potholes);
    // the newest finished job wins, so refined layers replace the raw ones once ready.
    // "gtgate" = road damage kept to the district's ground-truth roads (newest wins)
    { layer: "road_damage", label: "Road damage", sub: "potholes & cracks on roads", color: C.road_damage, task: ["pothole", "refine", "gtgate"], minzoom: 14, icon: ScanSearch },
    { layer: "buildings", label: "Buildings", color: C.buildings, task: ["fusion", "segment", "refine"], minzoom: 15, icon: Building2 },
    { layer: "roads", label: "Roads", color: C.roads, task: ["segment", "fusion", "refine"], minzoom: 13, icon: Route },
    // The road model ("roadnet") files its surface under "roads" and its
    // measured spine under "road_centrelines". Only the spine is offered here:
    // the surface polygon is a wide ribbon that hides the road it traces, and
    // the centreline carries the measurements anyway - name, measured width,
    // recorded carriageway, and how far apart the two are.
    { layer: "road_centrelines", label: "Road centrelines", sub: "measured width vs the recorded road", color: C.road_centrelines, task: ["roadnet", "roadnet_v2"], minzoom: 13, icon: Route, line: true },
    { layer: "waterbodies", label: "Water bodies", color: C.waterbodies, task: ["segment", "fusion", "refine"], minzoom: 12, icon: Droplets },
    { layer: "openareas", label: "Open areas", color: C.openareas, task: ["segment", "refine"], minzoom: 14, icon: LandPlot },
    // step-3 products: measured on the DSM/DTM, not predicted from the image
    { layer: "pothole_depth", label: "Pothole depth", sub: "measured from the DSM", color: C.pothole_depth, task: ["pothole"], minzoom: 16, icon: ScanSearch },
    { layer: "waterlog", label: "Waterlogging risk", sub: "ponding, slope and flow", color: C.waterlog, task: ["segment"], minzoom: 14, icon: Droplets },
    { layer: "encroachment", label: "Encroachment", sub: "obstructions in the road, or water built over", color: C.encroachment, task: ["segment"], minzoom: 15, icon: LandPlot },
    // District runs. The model's own footprints are a separate layer from
    // "Buildings", which under the 2017 image is the municipal survey.
    { layer: "detected_buildings", label: "Buildings (detected)", sub: "the model's footprints", color: C.detected_buildings, task: ["segment"], minzoom: 15, icon: Building2 },
    { layer: "parking", label: "Parking lots", sub: "confirmed by parked vehicles", color: C.parking, task: ["segment"], minzoom: 14, icon: LandPlot },
    { layer: "lu_built", label: "Built-up area", sub: "land use, not footprints", color: C.lu_built, task: ["segment"], minzoom: 13, icon: LandPlot },
    { layer: "lu_road", label: "Road area", sub: "land use", color: C.lu_road, task: ["segment"], minzoom: 13, icon: LandPlot },
    { layer: "lu_water", label: "Water area", sub: "land use", color: C.lu_water, task: ["segment"], minzoom: 13, icon: LandPlot },
    { layer: "trees", label: "Trees", sub: "land use", color: C.trees, task: ["segment"], minzoom: 13, icon: LandPlot },
    { layer: "agriculture", label: "Agriculture", sub: "land use", color: C.agriculture, task: ["segment"], minzoom: 13, icon: LandPlot },
    { layer: "rangeland", label: "Rangeland & scrub", sub: "land use", color: C.rangeland, task: ["segment"], minzoom: 13, icon: LandPlot },
    { layer: "bareland", label: "Bare land", sub: "land use", color: C.bareland, task: ["segment"], minzoom: 13, icon: LandPlot },
    { layer: "developed", label: "Developed land", sub: "land use", color: C.developed, task: ["segment"], minzoom: 13, icon: LandPlot },
    { layer: "water_quality", label: "Water quality", sub: "water graded from Sentinel-2", color: C.water_quality, task: ["segment"], minzoom: 12, icon: Droplets },
];
// Districts with their own drone section in the rail (kept out of "Server imagery").
// Change detection between two dates (task "change", stored on the newer image).
const CHANGES = [
    { layer: "new_buildings", label: "New buildings", color: C.new_buildings, task: ["change"], minzoom: 13, icon: Building2 },
    { layer: "removed_buildings", label: "Demolished buildings", color: C.removed_buildings, task: ["change"], minzoom: 13, icon: Building2 },
    { layer: "new_roads", label: "New roads", color: C.new_roads, task: ["change"], minzoom: 13, icon: Route },
    { layer: "water_gained", label: "Water gained", color: C.water_gained, task: ["change"], minzoom: 12, icon: Droplets },
    { layer: "water_lost", label: "Water lost", color: C.water_lost, task: ["change"], minzoom: 12, icon: Droplets },
    { layer: "demolished_roads", label: "Removed roads", color: C.demolished_roads, task: ["change"], minzoom: 13, icon: Route },
    { layer: "extended_roads", label: "Extended roads", color: C.extended_roads, task: ["change"], minzoom: 13, icon: Route },
    { layer: "widened_roads", label: "Widened roads", color: C.widened_roads, task: ["change"], minzoom: 13, icon: Route },
    { layer: "altered_buildings", label: "Altered buildings", sub: "enlarged, reduced or redeveloped", color: C.altered_buildings, task: ["change"], minzoom: 13, icon: Building2 },
    { layer: "veg_gained", label: "Green cover gained", color: C.veg_gained, task: ["change"], minzoom: 13, icon: LandPlot },
    { layer: "veg_built_over", label: "Green cover built over", color: C.veg_built_over, task: ["change"], minzoom: 13, icon: LandPlot },
    { layer: "veg_bare", label: "Green cover now bare", color: C.veg_bare, task: ["change"], minzoom: 13, icon: LandPlot },
    { layer: "veg_lost", label: "Green cover lost", sub: "replacement unclear", color: C.veg_lost, task: ["change"], minzoom: 13, icon: LandPlot },
    { layer: "floor_growth", label: "Floors added", sub: "since the 2017 survey", color: C.floor_growth, task: ["change"], minzoom: 14, icon: Building2 },
    { layer: "floor_removal", label: "Possible removal", sub: "lower than the 2017 survey", color: C.floor_removal, task: ["change"], minzoom: 14, icon: Building2 },
];

export const DRONE_DISTRICTS = ["ongole", "guntur"];

// Land-use classes are their own category in the rail; everything else an
// image carries is a detection.
const isLandUse = (det) => det.sub === "land use" || det.layer.startsWith("lu_");

/*
 * A category in the rail: a small arrow, its name and how many layers it
 * holds. Closed until tapped, so a long list of layers reads as a few lines.
 */
export function RailGroup({ title, count, open, onToggle, children, indent = true }) {
    const Arrow = open ? ChevronDown : ChevronRight;
    return (
        <div>
            <button type="button" onClick={onToggle}
                    className="flex w-full items-center gap-1 rounded-[5px] px-2 pb-0.5 pt-1 text-left text-[10px] uppercase tracking-[0.09em] hover:bg-[var(--surface-2)]"
                    style={{ color: "var(--text-mute)" }} aria-expanded={open}>
                <Arrow size={11} />
                <span className="flex-1">{title}</span>
                {count != null && <span className="mono normal-case tracking-normal">{count}</span>}
            </button>
            {open && <div className={indent ? "ml-1" : ""}>{children}</div>}
        </div>
    );
}

/*
 * Imagery is tagged by whoever ingested it, and the same survey has been
 * filed under both the city and the revenue district it sits in: the Ongole
 * drone mosaic and the 2017 satellite scene are tagged "Prakasam", while the
 * 2026 scene is tagged "ongole". An exact match therefore hid the 42.7 GB
 * orthomosaic behind "No Ongole drone imagery on the GPU server yet" while
 * the file sat there, ready.
 *
 * Matching through this map fixes the display without rewriting rows in
 * someone's database, and keeps working whichever way the next ingest is
 * labelled.
 */
const DISTRICT_ALIASES = {
    ongole: ["ongole", "prakasam"],
    guntur: ["guntur"],
};
const districtMatches = (tag, want) =>
    (DISTRICT_ALIASES[want] || [want]).includes(String(tag || "").toLowerCase());
// Neon red for potholes: #EF4444 is muted and vanishes against grey tarmac.
const NEON_RED = C.pothole_depth;
const below = (map) => (hasLayer(map, GRID_BEFORE) ? GRID_BEFORE : undefined);

function bbox(map) {
    const b = map.getBounds();
    return [b.getWest(), b.getSouth(), b.getEast(), b.getNorth()].map((v) => v.toFixed(6)).join(",");
}

/*
 * The images in every mounted rail, keyed by rail. A run asks for its own
 * image to be shown and the rest hidden; that is only done when some rail
 * actually holds the image asked for, so a run that names no known image
 * (water quality, which has its own Sentinel picture) leaves the map as it is
 * instead of blanking it.
 */
const RAILS = new Map();   // scope -> { images, jobs, sat, district }
function imageFor(rail, want) {
    if (!want) return null;
    const byId = want.id && rail.images.find((i) => i.id === want.id);
    if (byId) return byId;
    const jobImg = want.jobId && (rail.jobs || []).find((j) => j.id === want.jobId)?.imagery_id;
    const byJob = jobImg && rail.images.find((i) => i.id === jobImg);
    if (byJob) return byJob;
    // Runs name images from the model server's catalog and this rail lists the
    // data server's, so the ids rarely agree: match on place, platform and year.
    if (!want.kind || want.district !== rail.district || (want.kind === "satellite") !== rail.sat) return null;
    const yearOf = (i) => (`${i.name || ""} ${i.captured || ""}`.match(/(19|20)\d\d/) || [])[0] || null;
    if (want.year) {
        const same = rail.images.find((i) => yearOf(i) === want.year);
        if (same) return same;
    }
    // The drone mosaic carries no date in its name: it is the one undated image.
    return rail.sat ? null : rail.images.find((i) => !yearOf(i)) || null;
}

export default function DroneLayers({ getMap, district = "ongole", kind = "drone" }) {
    const sat = kind === "satellite";
    const dets = sat ? DETECTIONS.filter((d) => d.layer !== "road_damage") : DETECTIONS;   // no potholes at 30 cm
    const gpu = useGpuStatus();
    const [images, setImages] = useState([]);
    // Bumped when an upload finishes registering, so a new image appears here without a reload.
    const [added, setAdded] = useState(0);
    useEffect(() => {
        const h = () => setAdded((n) => n + 1);
        window.addEventListener("urbanly:imagery-added", h);
        return () => window.removeEventListener("urbanly:imagery-added", h);
    }, []);
    const [preparing, setPreparing] = useState([]);   // still being imported / compressed
    const [jobs, setJobs] = useState([]);
    const [on, setOn] = useState({});
    const [busy, setBusy] = useState(null);
    const [zoom, setZoom] = useState(0);
    const active = useRef(new Map());          // source id -> {url, minzoom}
    // Which images and categories are open in the rail. Closed by default.
    const [openKeys, setOpenKeys] = useState({});
    const isOpen = (k) => !!openKeys[k];
    const flip = (k) => setOpenKeys((p) => ({ ...p, [k]: !p[k] }));

    useEffect(() => {
        let live = true;
        (async () => {
            if (!(await probeGpu())) return;
            try {
                const [im, jb] = await Promise.all([
                    fetch(`${gpuBase()}/imagery`).then((r) => r.json()),
                    fetch(`${gpuBase()}/jobs`).then((r) => r.json()),
                ]);
                if (!live) return;
                // Uploaded images have their own list in the rail (ImageryUpload).
                const mine = im.filter((i) => !i.uploaded && districtMatches(i.district, district)
                    && (sat ? i.kind === "satellite" : i.kind !== "satellite"));
                setImages(mine.filter((i) => i.status === "ready")
                    .sort(sat ? (a, b) => String(a.captured || a.name).localeCompare(String(b.captured || b.name))   // oldest first
                              : (a, b) => (b.cog_bytes || 0) - (a.cog_bytes || 0)));   // full mosaic first
                setPreparing(mine.filter((i) => i.status === "ingesting"));
                setJobs(jb);
            } catch { /* offline */ }
        })();
        return () => { live = false; };
    }, [gpu.base, gpu.ok, district, sat, added]);

    // Latest finished job (of the given kinds) for an image that produced `layer`.
    const jobFor = (img, det) => jobs
        .filter((j) => j.imagery_id === img.id && j.status === "done" && det.task.includes(j.task) && (j.layers || {})[det.layer])
        .sort((a, b) => (b.finished || 0) - (a.finished || 0))[0];
    const runningFor = (img) => jobs.filter((j) => j.imagery_id === img.id && (j.status === "running" || j.status === "queued"));

    // Viewport reload for every active vector layer.
    const reload = useCallback(async () => {
        const map = getMap();
        if (!map) return;
        const z = map.getZoom();
        setZoom(z);
        await Promise.all([...active.current.entries()].map(async ([id, { url, minzoom }]) => {
            const src = getSourceSafe(map, id);
            if (!src) return;
            if (z < minzoom) { src.setData({ type: "FeatureCollection", features: [] }); return; }
            try {
                src.setData(await (await fetch(`${url}${url.includes("?") ? "&" : "?"}bbox=${bbox(map)}&zoom=${z.toFixed(1)}`)).json());
            } catch { /* keep last */ }
        }));
    }, [getMap]);

    useEffect(() => {
        let map = null, t, poll;
        const h = () => { clearTimeout(t); t = setTimeout(reload, 350); };
        const bind = () => { map = getMap(); if (map) { map.on("moveend", h); setZoom(map.getZoom()); } else poll = setTimeout(bind, 300); };
        bind();
        return () => { clearTimeout(t); clearTimeout(poll); map?.off("moveend", h); };
    }, [getMap, reload]);

    const clicks = useRef(new Map());        // layer id -> click handler (detached on remove)
    const remove = (map, id) => {
        const h = clicks.current.get(id);
        if (h) { for (const l of [`${id}-fill`, `${id}-line`]) map.off("click", l, h); clicks.current.delete(id); }
        for (const l of [`${id}-label`, `${id}-fill`, `${id}-line`, id]) if (hasLayer(map, l)) map.removeLayer(l);
        if (hasSource(map, id)) map.removeSource(id);
        active.current.delete(id);
    };

    const toggleImage = (img) => {
        const map = getMap();
        if (!map) return;
        const id = `srv-img-${img.id}`;
        if (on[id]) { remove(map, id); setOn((p) => ({ ...p, [id]: false })); return; }
        // 512 px tiles: a quarter as many requests for the same screen. Over a
        // tunnel the round trip dominates, so this is the difference between
        // imagery crawling in and appearing at once.
        // maxzoom is 21, not 22: a 512 px tile at z21 already carries the detail
        // of a 256 px tile at z22, which is about native for 3-4 cm imagery.
        // Leaving it at 22 asks for detail the source does not have, so the
        // deepest zoom comes back upsampled and soft.
        map.addSource(id, { type: "raster", tileSize: 512, bounds: img.bounds, maxzoom: 21,
            tiles: [`${gpuBase()}/imagery/${img.id}/tiles/{z}/{x}/{y}.webp?size=512`] });
        // imagery sits right on the basemap; every other layer stays above it
        map.addLayer({ id, type: "raster", source: id, paint: { "raster-opacity": 0, "raster-opacity-transition": { duration: 600 } } }, imageryBeforeId(map));
        requestAnimationFrame(() => map.setPaintProperty(id, "raster-opacity", 1));
        setOn((p) => ({ ...p, [id]: true }));
    };

    const toggleDet = async (img, det, job, offRoad = false) => {
        const map = getMap();
        if (!map || !job) return;
        const id = `drone-det-${img.id}-${det.layer}${offRoad ? "-off" : ""}`;
        if (on[id]) { remove(map, id); setOn((p) => ({ ...p, [id]: false })); return; }
        setBusy(id);
        const color = offRoad ? "#FEF08A" : det.color;
        map.addSource(id, { type: "geojson", data: { type: "FeatureCollection", features: [] } });
        const isDamage = det.layer === "road_damage";
        // Potholes in neon red so they carry over dark asphalt; cracks and
        // patches keep the amber road-damage colour.
        const fill = isDamage && !offRoad ? ["case", ["==", ["get", "is_pothole"], 1], NEON_RED, color] : color;
        if (!det.line) {
            map.addLayer({ id: `${id}-fill`, type: "fill", source: id,
                paint: { "fill-color": fill, "fill-opacity": offRoad ? 0.12 : isDamage ? 0.3 : det.layer === "roads" ? 0.5 : 0.4 } }, below(map));
        }
        map.addLayer({ id: `${id}-line`, type: "line", source: id,
            paint: { "line-color": fill,
                     "line-width": det.line
                         ? ["interpolate", ["linear"], ["zoom"], 13, 1.4, 17, 3, 21, 5]
                         : isDamage ? 2.4 : 1,
                     ...(isDamage && !offRoad ? { "line-blur": 0.4 } : {}),
                     ...(offRoad ? { "line-dasharray": [2, 2] } : {}) } }, below(map));
        if (isDamage) {
            // Every detection carries its class and confidence, always visible once zoomed in.
            map.addLayer({ id: `${id}-label`, type: "symbol", source: id, minzoom: 17,
                layout: { "text-field": ["concat", ["coalesce", ["get", "label"], "Damage"], " ",
                                         ["number-format", ["coalesce", ["get", "confidence"], 0], { "max-fraction-digits": 2, "min-fraction-digits": 2 }]],
                          "text-size": ["interpolate", ["linear"], ["zoom"], 17, 10, 21, 14],
                          "text-font": ["DIN Offc Pro Medium", "Arial Unicode MS Bold"],
                          "text-offset": [0, -1.2], "text-allow-overlap": true, "text-ignore-placement": true },
                paint: { "text-color": offRoad ? "#FEF08A" : "#FFFFFF", "text-halo-color": offRoad ? "#3F3F12" : "#4A0010", "text-halo-width": 1.6 } },
                below(map));
        }
        const q = isDamage ? `?on_road=${offRoad ? 0 : 1}` : "";
        active.current.set(id, { url: `${gpuBase()}/results/${job.id}/${det.layer}.geojson${q}`, minzoom: det.minzoom });
        setOn((p) => ({ ...p, [id]: true }));
        // detection click → details
        const onClick = (e) => {
            const p = e.features?.[0]?.properties || {};
            const num = (v, d = 2) => (v === undefined || v === null || v === "" ? null : Number(v).toFixed(d));
            // Show whatever the feature actually carries. The old version only
            // handled road_damage and fell back to "Area" for everything else,
            // so measured depth, volume and cost were fetched but never shown.
            const rows = [];
            if (p.label) rows.push(["Type", p.label]);
            if (p.confidence !== undefined) rows.push(["Confidence", num(p.confidence, 2)]);
            if (p.size_m !== undefined) rows.push(["Size", `${num(p.size_m, 1)} m`]);
            if (p.depth_max_m !== undefined) rows.push(["Depth (max)", `${num(p.depth_max_m * 100, 1)} cm`]);
            if (p.depth_mean_m !== undefined) rows.push(["Depth (mean)", `${num(p.depth_mean_m * 100, 1)} cm`]);
            if (p.volume_m3 !== undefined) rows.push(["Volume", `${num(p.volume_m3, 3)} m³`]);
            if (p.tonnes !== undefined) rows.push(["Material", `${num(p.tonnes, 3)} t`]);
            if (p.cost_inr !== undefined) rows.push(["Est. cost", `₹${Math.round(p.cost_inr).toLocaleString("en-IN")}`]);
            if (p.risk) rows.push(["Risk", String(p.risk).toUpperCase()]);
            if (p.pond_depth_m !== undefined) rows.push(["Ponding", `${num(p.pond_depth_m * 100, 1)} cm`]);
            if (p.max_depth_m !== undefined) rows.push(["Ponding (max)", `${num(p.max_depth_m * 100, 1)} cm`]);
            if (p.slope !== undefined) rows.push(["Cross slope", `${num(p.slope * 100, 2)} %`]);
            if (p.crosses_channel !== undefined) rows.push(["Water crosses", p.crosses_channel ? "yes" : "no"]);
            if (p.kind) rows.push(["Kind", p.kind]);
            if (p.height_max_m !== undefined) rows.push(["Height", `${num(p.height_max_m, 2)} m`]);
            if (p.vegetation_frac !== undefined) rows.push(["Vegetation", `${Math.round(p.vegetation_frac * 100)} %`]);
            if (p.area_m2 !== undefined) rows.push(["Area", `${num(p.area_m2, 2)} m²`]);
            if (p.name) rows.push(["Road", p.name]);
            if (p.RD_NAME) rows.push(["Road", p.RD_NAME]);
            if (p.LOCALITY) rows.push(["Locality", p.LOCALITY]);
            if (p.rd_type_name) rows.push(["Recorded as", p.rd_type_name]);
            if (p.CON_MAT) rows.push(["Surface", p.CON_MAT]);
            if (p.length_m !== undefined) rows.push(["Length", `${num(p.length_m, 1)} m`]);
            if (p.width_measured_m !== undefined) rows.push(["Width (measured)", `${num(p.width_measured_m, 1)} m`]);
            else if (p.width_m !== undefined) rows.push(["Width (measured)", `${num(p.width_m, 1)} m`]);
            if (p.width_recorded_m !== undefined) rows.push(["Width (on record)", `${num(p.width_recorded_m, 1)} m`]);
            if (p.width_delta_m !== undefined) rows.push(["Difference", `${p.width_delta_m > 0 ? "+" : ""}${num(p.width_delta_m, 1)} m`]);
            if (p.width_finding) rows.push(["Finding", p.width_finding]);
            if (p.segment_match) rows.push(["Record", p.segment_match]);
            if (p.fclass) rows.push(["Class", p.fclass]);
            if (!rows.length) rows.push(["—", "no attributes"]);
            new mapboxgl.Popup({ maxWidth: "260px" }).setLngLat(e.lngLat)
                .setHTML(`<div class="popup-title">${det.label}</div>${rows.map(([k, v]) => `<div class="popup-row"><span class="popup-key">${k}</span><span class="popup-value">${v ?? "—"}</span></div>`).join("")}`)
                .addTo(map);
        };
        map.on("click", `${id}-${det.line ? "line" : "fill"}`, onClick);
        clicks.current.set(id, onClick);
        await reload();
        setBusy(null);
    };

    const fly = (img) => {
        const map = getMap();
        if (map && img.bounds) map.fitBounds([[img.bounds[0], img.bounds[1]], [img.bounds[2], img.bounds[3]]], { padding: 50, duration: 1400 });
    };

    /*
     * Let the guided tour operate this rail.
     *
     * Registered under a scope per district and kind, because three copies of
     * this component are mounted at once - Ongole drone, Ongole satellite,
     * Guntur drone - and a tour that said "turn on the imagery" without
     * saying whose would toggle whichever happened to mount last.
     *
     * The tour drives these rather than clicking rail rows through the DOM:
     * the rows carry no stable identity (their labels are built from whatever
     * the GPU server returns), so a selector written against them breaks the
     * first time a clip is renamed.
     */
    const scope = `layers:${district}:${kind}`;

    // A run opened from Model runs: its image on, every other image off.
    useEffect(() => {
        RAILS.set(scope, { images, jobs, sat, district });
        const onImage = (e) => {
            const want = e.detail;
            if (![...RAILS.values()].some((r) => imageFor(r, want))) return;
            const map = getMap();
            if (!map) return;
            const target = imageFor({ images, jobs, sat, district }, want);
            for (const img of images) {
                const lit = hasLayer(map, `srv-img-${img.id}`);
                if (img === target ? !lit : lit) toggleImage(img);
            }
        };
        window.addEventListener("urbanly:show-imagery", onImage);
        return () => { window.removeEventListener("urbanly:show-imagery", onImage); RAILS.delete(scope); };
    });

    useEffect(() => {
        registerTour(scope, {
            // Turn on the orthomosaic. `which` picks a clip by number, or the
            // first image when omitted.
            showImagery: async (which) => {
                const img = which == null ? images[0]
                    : images.find((i) => clipNumber(i) === which) || images[0];
                if (!img) return false;
                if (!on[`srv-img-${img.id}`]) await toggleImage(img);
                return !!img;
            },
            flyToImagery: (which) => {
                const img = which == null ? images[0]
                    : images.find((i) => clipNumber(i) === which) || images[0];
                if (img) fly(img);
            },
            /*
             * Turn on one epoch by name and set how strongly it is drawn.
             *
             * Change detection is a claim about two dates, and a viewer who
             * is only ever shown the answer has to take the claim on trust.
             * Fading one epoch up and the other down lets them watch the
             * ground change for themselves before the overlay explains it.
             *
             * `match` is tested against the name and the capture date, so a
             * step asks for "2017" rather than an opaque image id.
             */
            showEpoch: async (match, opacity = 1) => {
                // No match given: the first image, which for a drone survey is
                // the full mosaic (its name carries no date or "drone").
                const img = !match ? images[0] : images.find((i) =>
                    `${i.name || ""} ${i.captured || ""}`.toLowerCase().includes(String(match).toLowerCase()));
                if (!img) return false;
                const key = `srv-img-${img.id}`;
                if (!on[key]) { await toggleImage(img); await new Promise((r) => setTimeout(r, 120)); }
                const map = getMap();
                if (hasLayer(map, key)) {
                    try { map.setPaintProperty(key, "raster-opacity", opacity); } catch { /* raced */ }
                }
                return true;
            },
            epochOpacity: (match, opacity) => {
                const img = !match ? images[0] : images.find((i) =>
                    `${i.name || ""} ${i.captured || ""}`.toLowerCase().includes(String(match).toLowerCase()));
                const map = getMap();
                const lid = img && `srv-img-${img.id}`;
                if (hasLayer(map, lid)) {
                    try { map.setPaintProperty(lid, "raster-opacity", opacity); } catch { /* raced */ }
                }
            },
            hideAll: () => {
                for (const img of images) {
                    if (on[`srv-img-${img.id}`]) toggleImage(img);
                }
            },
            // Turn on one detection layer by its key ("road_damage", "waterlog" …).
            showDetection: async (layer, which) => {
                const img = which == null ? images[0]
                    : images.find((i) => clipNumber(i) === which) || images[0];
                const det = dets.find((d) => d.layer === layer);
                if (!img || !det) return false;
                const job = jobFor(img, det);
                if (!job) return false;
                if (!on[`drone-det-${img.id}-${det.layer}`]) await toggleDet(img, det, job);
                return true;
            },
            // What is actually available, so a tour step can say a real number
            // instead of a number written into the script months ago.
            counts: () => {
                const img = images[0];
                if (!img) return {};
                const out = {};
                for (const det of dets) {
                    const job = jobFor(img, det);
                    if (!job) continue;
                    out[det.layer] = det.layer === "road_damage"
                        ? (job.stats?.on_road ?? job.layers?.road_damage ?? 0)
                        : (job.layers?.[det.layer] ?? 0);
                }
                return out;
            },
        });
        return () => unregisterTour(scope);
    });

    if (!gpu.base) return null;
    const name = district[0].toUpperCase() + district.slice(1);
    const what = sat ? "satellite" : "drone";
    if (!images.length) return <Empty>{preparing.length ? `${name} ${what} imagery is being prepared on the GPU server…` : `No ${name} ${what} imagery on the GPU server yet.`}</Empty>;

    return (
        <div className="px-1.5 pb-1">
            {images.map((img) => {
                const imgId = `srv-img-${img.id}`;
                const run = runningFor(img);
                const gb = (img.cog_bytes || 0) / 2 ** 30;
                return (
                    <div key={img.id} className="mb-1">
                        <div className="flex items-center">
                            <button type="button" onClick={() => flip(img.id)} title={isOpen(img.id) ? "Hide its layers" : "Show its layers"}
                                    className="ml-0.5 rounded-[5px] p-0.5 hover:bg-[var(--surface-2)]" style={{ color: "var(--text-mute)" }}
                                    aria-expanded={isOpen(img.id)}>
                                {isOpen(img.id) ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
                            </button>
                            <div className="min-w-0 flex-1">
                                <ToggleRow on={!!on[imgId]} onClick={() => toggleImage(img)} colour="#2DD4BF"
                                    label={sat ? `Satellite · ${img.captured || img.name}`
                                        : clipNumber(img) ? `Drone imagery · Clip ${String(clipNumber(img)).padStart(2, "0")}` : `Drone imagery · ${img.name}`}
                                    sub={`${(img.gsd_m * 100).toFixed(1)} cm · ${gb >= 1 ? gb.toFixed(1) + " GB" : Math.round(gb * 1024) + " MB"}`}
                                    icon={<ImageIcon size={12} style={{ color: C.imagery }} />} />
                            </div>
                            <button onClick={() => fly(img)} title="Fly to" className="mr-1 rounded-[5px] p-1 hover:bg-[var(--surface-2)]" style={{ color: "var(--text-mute)" }}>
                                <Crosshair size={12} />
                            </button>
                        </div>

                        {isOpen(img.id) && (
                        <div className="ml-3 mt-0.5 border-l pl-1.5" style={{ borderColor: "var(--line)" }}>
                            {/* Only layers that exist, or are being made, in categories that
                                open on a tap: Detections, Land use, Change. */}
                            {[["det", "Detections", dets.filter((d) => !isLandUse(d))],
                              ["lu", "Land use", dets.filter(isLandUse)]].map(([gk, title, list]) => {
                                const avail = list.filter((det) => jobFor(img, det) || run.some((j) => det.task.includes(j.task)));
                                if (!avail.length) return null;
                                return (
                                <RailGroup key={gk} title={title} count={avail.length}
                                           open={isOpen(`${img.id}:${gk}`)} onToggle={() => flip(`${img.id}:${gk}`)}>
                            {avail.map((det) => {
                                const job = jobFor(img, det);
                                const id = `drone-det-${img.id}-${det.layer}`;
                                const n = job ? (det.layer === "road_damage" ? job.stats?.on_road ?? job.layers?.road_damage : job.layers?.[det.layer]) : null;
                                const refined = job?.task === "refine";
                                const gt = job?.task === "gtgate";
                                const Icon = det.icon;
                                const pending = run.some((j) => det.task.includes(j.task));
                                if (!job && !pending) return null;
                                return (
                                    <ToggleRow key={det.layer} on={!!on[id]} disabled={!job} onClick={() => toggleDet(img, det, job)} colour={det.color}
                                        label={det.label}
                                        sub={!job ? (pending ? "processing on the GPU…" : "not run yet")
                                            : on[id] && zoom < det.minzoom ? `zoom in to see (level ${det.minzoom}+)`
                                            : `${(n ?? 0).toLocaleString()}${gt ? " · on ground-truth roads" : det.sub ? " · " + det.sub : ""}${refined ? " · refined" : ""}`}
                                        icon={busy === id ? <Spinner size={11} /> : <Icon size={12} style={{ color: det.color }} />} />
                                );
                            })}
                                </RailGroup>
                                );
                            })}
                            {!sat && (() => {
                                const det = DETECTIONS[0], job = jobFor(img, det);
                                const off = job?.stats?.filtered_off_road;
                                if (!job || !off) return null;
                                const id = `drone-det-${img.id}-${det.layer}-off`;
                                return (
                                    <ToggleRow on={!!on[id]} onClick={() => toggleDet(img, det, job, true)} colour={C.filtered_off_road}
                                        label="Filtered out (off road)" sub={`${off.toLocaleString()} ${job.task === "gtgate" ? "off ground-truth roads" : "on fields, roofs, plots"} — for checking`}
                                        icon={<ScanSearch size={12} style={{ color: C.filtered_off_road }} />} />
                                );
                            })()}
                            {(() => {
                                const det = { layer: "waterbodies_removed", label: "Removed water", color: C.waterbodies_removed, task: ["refine"], minzoom: 12 };
                                const job = jobFor(img, det);
                                if (!job) return null;
                                const id = `drone-det-${img.id}-${det.layer}`;
                                return (
                                    <ToggleRow on={!!on[id]} onClick={() => toggleDet(img, det, job)} colour={det.color}
                                        label="Removed water (not water)" sub={`${(job.layers.waterbodies_removed || 0).toLocaleString()} fields, roofs, scrub — for checking`}
                                        icon={<Droplets size={12} style={{ color: det.color }} />} />
                                );
                            })()}
                            {(jobs.some((j) => j.imagery_id === img.id && j.task === "change")) && (
                                <RailGroup title={`Change since ${jobs.find((j) => j.imagery_id === img.id && j.task === "change")?.stats?.before || "the earlier date"}`}
                                           count={CHANGES.filter((det) => jobFor(img, det)).length}
                                           open={isOpen(`${img.id}:chg`)} onToggle={() => flip(`${img.id}:chg`)}>
                                    {CHANGES.map((det) => {
                                        const job = jobFor(img, det);
                                        const id = `drone-det-${img.id}-${det.layer}`;
                                        const Icon = det.icon;
                                        const area = job?.stats?.area_m2?.[det.layer];
                                        if (!job && !run.some((j) => j.task === "change")) return null;
                                        return (
                                            <ToggleRow key={det.layer} on={!!on[id]} disabled={!job} onClick={() => toggleDet(img, det, job)} colour={det.color}
                                                label={det.label}
                                                sub={!job ? "comparing the two dates…"
                                                    : `${(job.layers?.[det.layer] || 0).toLocaleString()}${area ? ` · ${(area / 1e4).toFixed(1)} ha` : ""}`}
                                                icon={busy === id ? <Spinner size={11} /> : <Icon size={12} style={{ color: det.color }} />} />
                                        );
                                    })}
                                </RailGroup>
                            )}
                            {run.length > 0 && (
                                <div className="flex items-center gap-1.5 px-2 py-1 text-[10.5px]" style={{ color: "var(--text-dim)" }}>
                                    <Spinner size={10} /> {run.map((j) => `${j.task} ${Math.round(100 * (j.progress || 0))}%`).join(" · ")}
                                </div>
                            )}
                        </div>
                        )}
                    </div>
                );
            })}
        </div>
    );
}
