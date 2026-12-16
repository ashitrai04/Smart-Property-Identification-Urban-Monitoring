import React, { useState, useRef, useEffect } from "react";
import { useNavigate } from "react-router-dom";
import { fromBlob } from "geotiff";
import proj4 from "proj4";
import { logActivity } from "../lib/activityLog";
import { HF_MODEL_BASE, modelFetch, probeGpu } from "../lib/modelApi";
import PotholePanel from "../components/PotholePanel";
import BuildingsPanel from "../components/BuildingsPanel";
import LandCoverPanel from "../components/LandCoverPanel";
import WaterChangePanel from "../components/WaterChangePanel";
import FloorChangePanel from "../components/FloorChangePanel";
import { decodeClassMap, exportCSV, classMapToGeoJSON, exportGeoJSON, exportSHP, exportGeoTIFF } from "../utils/exporters";
import { registerTour, unregisterTour, fetchFile as tourFetchFile } from "../tour/tourBus";

// Model endpoints are paths: modelFetch() sends them to the GPU server when it is
// up and falls back to the Hugging Face Space (same API) when it is not.
const SEG_SPACE_BASE = HF_MODEL_BASE;   // static demo assets for the guided tour
const SEGMENTATION_API = "/predict";
const FUSION_API = "/predict-fusion";
const FUSION_URL_API = "/predict-fusion-url";
const CHANGE_DETECTION_API = "/change-detection";
const PRESIGN_API = "/r2/presign";
const PREDICT_URL_API = "/predict-url";
const CHANGE_URL_API = "/change-detection-url";
const R2_DELETE_API = "/r2/delete";
const MAX_FILE_SIZE = 500 * 1024 * 1024;   // 500 MB hard cap
const DIRECT_LIMIT = 4 * 1024 * 1024;      // ≤4 MB → POST directly; larger → via Cloudflare R2

// Upload a (large) file to Cloudflare R2 via a presigned PUT, return the temp object key.
// Uses XHR so we can report real upload progress (fetch can't). onProgress(loaded, total).
async function uploadToR2(file, onProgress) {
    const ct = file.type || "application/octet-stream";
    const pres = await modelFetch(`${PRESIGN_API}?filename=${encodeURIComponent(file.name)}&content_type=${encodeURIComponent(ct)}`);
    if (!pres.ok) throw new Error(`Could not get upload URL (${pres.status})`);
    const { key, put_url, content_type } = await pres.json();
    await new Promise((resolve, reject) => {
        const xhr = new XMLHttpRequest();
        xhr.open("PUT", put_url);
        xhr.setRequestHeader("Content-Type", content_type);
        xhr.upload.onprogress = (e) => { if (e.lengthComputable && onProgress) onProgress(e.loaded, e.total); };
        xhr.onload = () => (xhr.status >= 200 && xhr.status < 300)
            ? resolve()
            : reject(new Error(`Upload to storage failed (HTTP ${xhr.status})`));
        xhr.onerror = () => reject(new Error("Upload blocked — check the bucket's CORS policy (see setup)."));
        xhr.ontimeout = () => reject(new Error("Upload timed out."));
        xhr.send(file);
    });
    return key;
}

async function deleteTempKeys(keys) {
    if (!keys || !keys.length) return;
    try {
        await modelFetch(R2_DELETE_API, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ keys }) });
    } catch (_) { /* best effort */ }
}

/*
 * What Analysis offers.
 *
 * Two standing rules:
 *
 *  1. No architecture or checkpoint names anywhere a user can read them. The
 *     description says what the task is for and what comes back. Which
 *     network does the work is ours, and the name tells a reader nothing
 *     they can act on.
 *
 *  2. Nothing here runs on the retired five-class segmentation network. The
 *     two entries that did — the generic segmentation task and the older
 *     water-change one — are gone, and building and vegetation change are
 *     now differenced from the land-cover classes on one shared grid, which
 *     is what lets them agree with the land-cover map and with each other.
 */
const ANALYSIS_TYPES = [
    { id: "buildings", label: "Building Delineation", desc: "Individual building footprints as separate polygons, not one merged mask — trained on our own city survey · several images at once, nothing to configure" },
    { id: "landcover", label: "Land-Use Classification", desc: "Nine land-cover classes (building / road / tree / water / agriculture / rangeland / bareland / developed) with the area of each" },
    { id: "change", label: "Building Change", desc: "New and demolished buildings between two dates — a footprint replaced by road or hard standing is separated from one cleared to open ground" },
    /*
     * The one entry here that takes a boundary rather than a picture. It
     * compares the city's own 2017 floor counts against height measured from
     * the 2022 surface model, so there is no image to upload - only a where.
     */
    { id: "floorchange", label: "Building Floor Change (2017 → 2022)", desc: "Floors recorded in the 2017 municipal survey against height measured from the 2022 drone DSM — per ward, with the survey's land use carried through · upload a boundary, not an image" },
    { id: "vegetation", label: "Vegetation Change", desc: "Green cover gained and lost between two dates — tree, scrub and crop counted together, and green that was built over separated from green that became bare" },
    { id: "waterchange", label: "Water Change & Encroachment", desc: "Water bodies compared across two dates — built-over water separated from water that simply receded" },
    { id: "pothole", label: "Pothole Detection", desc: "Potholes and cracks on drone imagery, each with its class and confidence" },
];

/*
 * The two-image flow. Building and vegetation change now go to the
 * land-cover-based comparison rather than the old change-detection endpoint,
 * so `kind` is the path segment rather than a legacy mode name.
 */
const CD_MODE = { change: "building", vegetation: "vegetation" };
const isCdType = (t) => t in CD_MODE;

const MASK_LEGEND = [
    { label: "Buildings", color: "#EF4444" },
    { label: "Roads", color: "#EAB308" },
    { label: "Water Bodies", color: "#3B82F6" },
    { label: "Open Plots / Barren", color: "#9CA3AF" },
];

// Instance-matched change categories — keys match the backend stats labels & legend
const CHANGE_LEGEND = [
    { key: "New Construction", label: "New Construction", color: "#00DC00" },
    { key: "Demolished", label: "Demolished", color: "#EB2828" },
    { key: "New / Widened Road", label: "New / Widened Road", color: "#F5C814" },
    { key: "Vegetation Loss", label: "Vegetation Loss", color: "#FF8C00" },
    { key: "Vegetation Gain", label: "Vegetation Gain", color: "#5AC882" },
    { key: "Water Change", label: "Water Change", color: "#2878FF" },
];
// only the legend rows relevant to the selected change mode
const CD_LEGEND_KEYS = {
    change: ["New Construction", "Demolished"],
    vegetation: ["Vegetation Loss", "Vegetation Gain"],
    water: ["Water Change"],
};
const legendFor = (t) => CHANGE_LEGEND.filter(l => (CD_LEGEND_KEYS[t] || []).includes(l.key));

const ACCEPTED = ".shp,.shx,.dbf,.prj,.tif,.tiff,.geojson,.json,.zip,.jpg,.jpeg,.png,.bmp,.webp";

// ── Convert any image file to a displayable data URL ──
async function fileToPreviewUrl(file) {
    const name = file.name.toLowerCase();
    if (/\.(jpg|jpeg|png|gif|webp|bmp|svg)$/.test(name)) {
        return URL.createObjectURL(file);
    }
    if (/\.(tif|tiff)$/.test(name)) {
        // Big GeoTIFFs: skip the full-raster preview (would freeze the browser) — show placeholder
        if (file.size > 30 * 1024 * 1024) return null;
        try {
            const tiff = await fromBlob(file);
            const image = await tiff.getImage();
            const width = image.getWidth();
            const height = image.getHeight();
            const rasters = await image.readRasters();
            const canvas = document.createElement("canvas");
            canvas.width = width;
            canvas.height = height;
            const ctx = canvas.getContext("2d");
            const imgData = ctx.createImageData(width, height);
            const numBands = rasters.length;
            for (let i = 0; i < width * height; i++) {
                if (numBands >= 3) {
                    imgData.data[i * 4] = rasters[0][i];
                    imgData.data[i * 4 + 1] = rasters[1][i];
                    imgData.data[i * 4 + 2] = rasters[2][i];
                    imgData.data[i * 4 + 3] = numBands >= 4 ? rasters[3][i] : 255;
                } else {
                    const v = rasters[0][i];
                    imgData.data[i * 4] = v;
                    imgData.data[i * 4 + 1] = v;
                    imgData.data[i * 4 + 2] = v;
                    imgData.data[i * 4 + 3] = 255;
                }
            }
            ctx.putImageData(imgData, 0, 0);
            return canvas.toDataURL("image/png");
        } catch (e) {
            console.warn("TIFF decode failed:", e);
            return null;
        }
    }
    return URL.createObjectURL(file);
}

// ── EPSG code → proj4 definition (handles UTM/WGS84 + Web Mercator) ──
function epsgToProj(code) {
    code = Number(code);
    if (!code || code === 4326) return "EPSG:4326";
    if (code === 3857 || code === 900913 || code === 102100) return "EPSG:3857";
    if (code >= 32601 && code <= 32660) return `+proj=utm +zone=${code - 32600} +datum=WGS84 +units=m +no_defs`;
    if (code >= 32701 && code <= 32760) return `+proj=utm +zone=${code - 32700} +south +datum=WGS84 +units=m +no_defs`;
    return "EPSG:4326";
}

// ── Read a GeoTIFF's geographic bounds (lng/lat), reprojecting if needed ──
async function getTifWgs84Bounds(file) {
    try {
        const tiff = await fromBlob(file);
        const image = await tiff.getImage();
        const [minX, minY, maxX, maxY] = image.getBoundingBox();
        const gk = (typeof image.getGeoKeys === "function" ? image.getGeoKeys() : image.geoKeys) || {};
        const epsg = gk.ProjectedCSTypeGeoKey || gk.GeographicTypeGeoKey || 4326;
        const src = epsgToProj(epsg);
        if (!isFinite(minX) || !isFinite(minY)) return null;
        if (src !== "EPSG:4326") {
            const [w, s] = proj4(src, "EPSG:4326", [minX, minY]);
            const [e, n] = proj4(src, "EPSG:4326", [maxX, maxY]);
            return { west: w, south: s, east: e, north: n };
        }
        // already lng/lat — sanity check range
        if (Math.abs(minX) > 180 || Math.abs(minY) > 90) return null;
        return { west: minX, south: minY, east: maxX, north: maxY };
    } catch (e) {
        console.warn("GeoTIFF bounds read failed:", e);
        return null;
    }
}

// ── Convert a colored mask PNG (black background) → transparent-background PNG data URL ──
async function maskToTransparentDataUrl(b64png) {
    return new Promise((resolve) => {
        const img = new Image();
        img.onload = () => {
            const c = document.createElement("canvas");
            c.width = img.width; c.height = img.height;
            const ctx = c.getContext("2d");
            ctx.drawImage(img, 0, 0);
            const d = ctx.getImageData(0, 0, c.width, c.height);
            const p = d.data;
            for (let i = 0; i < p.length; i += 4) {
                if (p[i] < 12 && p[i + 1] < 12 && p[i + 2] < 12) p[i + 3] = 0; // black bg → transparent
                else p[i + 3] = 205;
            }
            ctx.putImageData(d, 0, 0);
            resolve(c.toDataURL("image/png"));
        };
        img.onerror = () => resolve(null);
        img.src = `data:image/png;base64,${b64png}`;
    });
}

// class-id → display colour, carried into GeoJSON/SHP properties for easy styling
const SEG_CLASS_COLORS = { 1: "#ef4444", 2: "#eab308", 3: "#3b82f6", 4: "#9ca3af" };
const CHANGE_CLASS_COLORS = { 1: "#00DC00", 2: "#EB2828", 3: "#F5C814", 4: "#FF8C00", 5: "#5AC882", 6: "#2878FF" };

// ── Export row: PNG / CSV / GeoJSON / SHP / GeoTIFF for one result ──
function ExportRow({ baseName, pngUrl, stats, classMapB64, classDefs, bounds, colors, onError }) {
    const [busy, setBusy] = useState(null);
    const run = async (kind, fn) => {
        setBusy(kind);
        try { await fn(); } catch (e) { console.error(`${kind} export failed:`, e); onError?.(`${kind.toUpperCase()} export failed: ${e.message}`); }
        setBusy(null);
    };
    const buildFC = async () => classMapToGeoJSON(await decodeClassMap(classMapB64), classDefs || {}, bounds, colors);
    const btn = "px-2.5 py-1.5 text-[10px] font-semibold rounded-md border border-[var(--border-default)] text-[var(--text-secondary)] hover:border-[var(--accent)] hover:text-[var(--accent)] transition-colors disabled:opacity-40 disabled:cursor-not-allowed";
    const vectorsOk = !!(classMapB64 && classDefs);
    return (
        <div className="mt-3 flex flex-wrap items-center gap-1.5" data-tour="export-row">
            <span className="text-[10px] text-[var(--text-muted)] font-medium mr-1">EXPORT:</span>
            {pngUrl && <a className={btn} href={pngUrl} download={`${baseName}.png`} title="Colour-coded mask image">PNG</a>}
            {stats && (
                <button className={btn} disabled={!!busy} title="Class statistics (adds real m² for geo-referenced inputs)"
                    onClick={() => run("csv", async () => {
                        const cm = vectorsOk ? await decodeClassMap(classMapB64) : null;
                        exportCSV({ stats, classMap: cm, bounds, baseName });
                    })}>
                    {busy === "csv" ? "…" : "CSV"}
                </button>
            )}
            <button className={btn} disabled={!vectorsOk || !!busy} title={vectorsOk ? "Vectorized class polygons" : "Vector data unavailable for this result"}
                onClick={() => run("geojson", async () => exportGeoJSON(await buildFC(), baseName))}>
                {busy === "geojson" ? "…" : "GeoJSON"}
            </button>
            <button className={btn} disabled={!vectorsOk || !!busy} title={vectorsOk ? "Zipped ESRI Shapefile" : "Vector data unavailable for this result"}
                onClick={() => run("shp", async () => exportSHP(await buildFC(), baseName))}>
                {busy === "shp" ? "…" : "SHP"}
            </button>
            <button className={btn} disabled={!vectorsOk || !bounds || !!busy}
                title={bounds ? "Georeferenced class raster (EPSG:4326)" : "Needs a geo-referenced GeoTIFF input"}
                onClick={() => run("geotiff", async () => exportGeoTIFF(await decodeClassMap(classMapB64), bounds, baseName))}>
                {busy === "geotiff" ? "…" : "GeoTIFF"}
            </button>
            {!bounds && <span className="text-[9px] text-[var(--text-muted)] italic">(GeoTIFF export needs a geo-referenced input; vectors export in pixel coordinates)</span>}
        </div>
    );
}

export default function Upload() {
    const navigate = useNavigate();

    // Temp R2 object keys created this session (deleted on next run + on unload)
    const tempKeysRef = useRef([]);

    // Wake the SegFormer Space on mount so the first analysis isn't blocked by
    // a Hugging Face cold start (free Spaces sleep after inactivity).
    useEffect(() => {
        try { fetch(`${SEG_SPACE_BASE}/api/health`, { cache: "no-store" }).catch(() => {}); } catch (_) {}
        probeGpu(true);
    }, []);

    // Auto-delete any temporary uploads when the page is refreshed/closed
    useEffect(() => {
        const handler = () => {
            const keys = tempKeysRef.current;
            if (keys && keys.length) {
                try { navigator.sendBeacon(HF_MODEL_BASE + R2_DELETE_API, new Blob([JSON.stringify({ keys })], { type: "application/json" })); } catch (_) {}
            }
        };
        window.addEventListener("beforeunload", handler);
        return () => window.removeEventListener("beforeunload", handler);
    }, []);
    const [files, setFiles] = useState([]);
    const [analysisType, setAnalysisType] = useState("buildings");
    // segmentation engine: "semantic" (SegFormer only) | "fusion" (SegFormer + SAM, crisp per-building)
    const [segMode, setSegMode] = useState("semantic");
    const [processing, setProcessing] = useState(false);
    const [progress, setProgress] = useState("");
    const [error, setError] = useState(null);
    const [segResults, setSegResults] = useState([]);
    const [dummyResult, setDummyResult] = useState(null);
    const abortRef = useRef(false);

    // ── Upload progress (for large files going through R2) ──
    const [uploadPct, setUploadPct] = useState(null);   // null = no active upload
    const [uploadLabel, setUploadLabel] = useState("");
    const [uploadBytes, setUploadBytes] = useState(null); // { loaded, total }
    const onUpload = (label) => (loaded, total) => {
        setUploadLabel(label);
        setUploadBytes({ loaded, total });
        setUploadPct(total ? Math.round((loaded / total) * 100) : 0);
    };
    const resetUpload = () => { setUploadPct(null); setUploadLabel(""); setUploadBytes(null); };

    // ── Change Detection state ──
    const [cdPastFile, setCdPastFile] = useState(null);
    const [cdPresentFile, setCdPresentFile] = useState(null);
    const [cdVolumeKnob, setCdVolumeKnob] = useState(11.0);
    const [cdThreshold, setCdThreshold] = useState(0.85);
    // { pastUrl, presentUrl, changeUrl, status, error? }
    const [cdResult, setCdResult] = useState(null);

    const handleDrop = (e) => {
        e.preventDefault();
        e.stopPropagation();
        setFiles(prev => [...prev, ...Array.from(e.dataTransfer.files)]);
    };

    const handleFileInput = (e) => {
        setFiles(prev => [...prev, ...Array.from(e.target.files)]);
    };

    const removeFile = (idx) => { setFiles(prev => prev.filter((_, i) => i !== idx)); };

    // ── Send one image to the segmentation API (direct for small, R2 for large) ──
    const segmentOneFile = async (file) => {
        const fusion = segMode === "fusion";
        const directApi = fusion ? FUSION_API : SEGMENTATION_API;
        const urlApi = fusion ? FUSION_URL_API : PREDICT_URL_API;
        let resp;
        if (file.size > DIRECT_LIMIT) {
            setProgress(`Uploading ${file.name}…`);
            const key = await uploadToR2(file, onUpload(`Uploading ${file.name}`));
            resetUpload();
            tempKeysRef.current.push(key);
            setProgress(`Analyzing ${file.name}… (${fusion ? "SegFormer + SAM — crisp footprints, ~1–2 min" : "SegFormer, ~10–40s"})`);
            resp = await modelFetch(urlApi, {
                method: "POST", headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ key, filename: file.name }),
            });
        } else {
            const formData = new FormData();
            formData.append("file", file);
            resp = await modelFetch(directApi, { method: "POST", body: formData });
        }
        if (!resp.ok) {
            const errText = await resp.text().catch(() => "Unknown error");
            throw new Error(`API ${resp.status}: ${errText}`);
        }
        const data = await resp.json();
        // semantic → master_map (overlay) + raw_mask (colored) + class_map (ids)
        // fusion  → master_map (instances+roads overlay) + class_map (semantic ids) + building_count + geojson
        const b64 = data.master_map_base64 || data.raw_mask_base64;
        return {
            maskUrl: `data:image/png;base64,${b64}`,
            rawMaskB64: data.raw_mask_base64 || data.master_map_base64,
            classMapB64: data.class_map_base64 || null,
            classDefs: data.class_defs || null,
            stats: data.stats || null,
            mode: data.mode || (fusion ? "fusion" : "semantic"),
            buildingCount: (typeof data.building_count === "number") ? data.building_count : null,
            buildingsGeojson: data.buildings_geojson || null,
            roadsGeojson: data.roads_geojson || null,
            workingSize: data.working_size || null,
        };
    };

    // Download fusion vectors (buildings/roads). Georeferenced to EPSG:4326 when the
    // input carried bounds (GeoTIFF); otherwise saved in image-pixel coordinates.
    const downloadFusionVectors = (r, kind) => {
        const fc = kind === "roads" ? r.roadsGeojson : r.buildingsGeojson;
        if (!fc || !fc.features?.length) { setError(`No ${kind} vectors to export.`); return; }
        let out = fc;
        if (r.bounds && r.workingSize?.width) {
            const { west, east, north, south } = r.bounds;
            const W = r.workingSize.width, H = r.workingSize.height;
            const tx = (x, y) => [+(west + (x / W) * (east - west)).toFixed(7), +(north - (y / H) * (north - south)).toFixed(7)];
            out = {
                ...fc, crs: { type: "name", properties: { name: "urn:ogc:def:crs:EPSG::4326" } },
                features: fc.features.map(f => ({ ...f, geometry: { ...f.geometry, coordinates: f.geometry.coordinates.map(ring => ring.map(([x, y]) => tx(x, y))) } })),
            };
        }
        const a = document.createElement("a");
        a.href = URL.createObjectURL(new Blob([JSON.stringify(out)], { type: "application/geo+json" }));
        a.download = `${r.inputName.replace(/\.[^.]+$/, "")}_${kind}.geojson`;
        a.click();
        setTimeout(() => URL.revokeObjectURL(a.href), 5000);
    };

    // ── Process multiple images sequentially ──
    const runSegmentation = async () => {
        const imageFiles = files.filter(f => /\.(jpg|jpeg|png|tif|tiff|webp|bmp)$/i.test(f.name));
        if (imageFiles.length === 0) {
            setError("Please upload at least one image (.jpg, .png, .tif, .webp, .bmp) for segmentation.");
            return;
        }

        const oversized = imageFiles.filter(f => f.size > MAX_FILE_SIZE);
        if (oversized.length > 0) {
            setError(`${oversized.length} file(s) exceed the 500 MB limit: ${oversized.map(f => f.name).join(", ")}`);
            return;
        }

        // Delete any temp uploads from a previous run (auto-cleanup on next upload)
        await deleteTempKeys(tempKeysRef.current);
        tempKeysRef.current = [];

        setSegResults([]);
        abortRef.current = false;

        for (let i = 0; i < imageFiles.length; i++) {
            if (abortRef.current) break;
            const file = imageFiles[i];
            setProgress(`Processing ${i + 1} of ${imageFiles.length}: ${file.name}...`);

            const isTif = /\.(tif|tiff)$/i.test(file.name);
            const inputUrl = await fileToPreviewUrl(file);
            const bounds = isTif ? await getTifWgs84Bounds(file) : null; // geo-bounds for map overlay
            setSegResults(prev => [...prev, { inputName: file.name, inputUrl, maskUrl: null, isTif, bounds, status: "processing" }]);

            try {
                const { maskUrl, rawMaskB64, classMapB64, classDefs, stats, mode, buildingCount, buildingsGeojson, roadsGeojson, workingSize } = await segmentOneFile(file);
                setSegResults(prev => prev.map((r, idx) =>
                    idx === prev.length - 1 ? { ...r, maskUrl, rawMaskB64, classMapB64, classDefs, stats, mode, buildingCount, buildingsGeojson, roadsGeojson, workingSize, status: "done" } : r
                ));
                const m = {};
                if (stats) Object.entries(stats).forEach(([k, v]) => { if (k !== "Background") m[k] = `${v.percent}%`; });
                logActivity({ type: "AI Segmentation", district: "Custom Upload", area: file.name, status: "Completed", metrics: m, meta: { sizeKB: Math.round(file.size / 1024), geotiff: isTif } });
            } catch (err) {
                setSegResults(prev => prev.map((r, idx) =>
                    idx === prev.length - 1 ? { ...r, status: "error", error: err.message } : r
                ));
                logActivity({ type: "AI Segmentation", district: "Custom Upload", area: file.name, status: "Failed", meta: { error: String(err.message).slice(0, 160) } });
            }
        }
        setProgress("");
    };

    // ── Plot a TIF's detection mask onto the Mapping page (geo-referenced overlay) ──
    const plotOnMap = async (r) => {
        if (!r.rawMaskB64 || !r.bounds) {
            setError("This image has no geo-reference (only GeoTIFFs can be plotted on the map).");
            return;
        }
        setProgress("Preparing geo-referenced overlay…");
        try {
            const overlayUrl = await maskToTransparentDataUrl(r.rawMaskB64);
            const payload = { url: overlayUrl, bounds: r.bounds, name: r.inputName, ts: Date.now() };
            localStorage.setItem("pendingMapOverlay", JSON.stringify(payload));
            setProgress("");
            navigate("/mapping");
        } catch (e) {
            setProgress("");
            setError("Could not prepare overlay: " + e.message);
        }
    };

    // ── Change Detection ──
    const runChangeDetection = async () => {
        if (!cdPastFile || !cdPresentFile) {
            setError("Please upload both a PAST and a PRESENT image for change detection.");
            return;
        }
        if (cdPastFile.size > MAX_FILE_SIZE || cdPresentFile.size > MAX_FILE_SIZE) {
            setError("Each image must be under the 500 MB limit.");
            return;
        }

        // Auto-cleanup previous temp uploads
        await deleteTempKeys(tempKeysRef.current);
        tempKeysRef.current = [];

        setProgress("Generating previews...");
        const pastUrl = await fileToPreviewUrl(cdPastFile);
        const presentUrl = await fileToPreviewUrl(cdPresentFile);
        const pastBounds = /\.(tif|tiff)$/i.test(cdPastFile.name) ? await getTifWgs84Bounds(cdPastFile) : null;

        setCdResult({ pastUrl, presentUrl, pastBounds, changeUrl: null, status: "processing" });

        const mode = CD_MODE[analysisType] || "building";
        try {
            // Our SegFormer Space segments BOTH images and diffs their masks server-side
            const big = cdPastFile.size > DIRECT_LIMIT || cdPresentFile.size > DIRECT_LIMIT;
            let resp;
            if (big) {
                setProgress("Uploading PAST image…");
                const past_key = await uploadToR2(cdPastFile, onUpload("Uploading PAST image")); tempKeysRef.current.push(past_key);
                setProgress("Uploading PRESENT image…");
                const present_key = await uploadToR2(cdPresentFile, onUpload("Uploading PRESENT image")); tempKeysRef.current.push(present_key);
                resetUpload();
                setProgress("🧠 Segmenting both images & comparing masks…");
                resp = await modelFetch(CHANGE_URL_API, {
                    method: "POST", headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ past_key, present_key, past_filename: cdPastFile.name, present_filename: cdPresentFile.name, mode }),
                });
            } else {
                setProgress("🧠 Segmenting both images & comparing masks…");
                const form = new FormData();
                form.append("past", cdPastFile);
                form.append("present", cdPresentFile);
                form.append("mode", mode);
                resp = await modelFetch(CHANGE_DETECTION_API, { method: "POST", body: form });
            }
            if (!resp.ok) {
                const errText = await resp.text().catch(() => "Unknown error");
                throw new Error(`API ${resp.status}: ${errText}`);
            }
            const data = await resp.json();
            setCdResult(prev => ({
                ...prev,
                changeUrl: `data:image/png;base64,${data.change_map_base64}`,
                pastMaskUrl: data.past_mask_base64 ? `data:image/png;base64,${data.past_mask_base64}` : null,
                presentMaskUrl: data.present_mask_base64 ? `data:image/png;base64,${data.present_mask_base64}` : null,
                changeClassB64: data.change_class_base64 || null,
                changeDefs: data.change_defs || null,
                changeColors: data.colors || null,
                mode: data.mode || "building",
                stats: data.stats || null,
                status: "done",
            }));
            const s = data.stats || {};
            logActivity({
                type: "Change Detection", district: "Custom Upload",
                area: `${cdPastFile.name} → ${cdPresentFile.name}`, status: "Completed",
                metrics: {
                    "New Buildings": s.counts?.new_construction ?? 0,
                    "Demolished": s.counts?.demolished ?? 0,
                    "New Road %": `${s["New / Widened Road"]?.percent ?? 0}%`,
                    "Veg Loss %": `${s["Vegetation Loss"]?.percent ?? 0}%`,
                },
            });
        } catch (err) {
            setCdResult(prev => ({ ...prev, status: "error", error: err.message }));
            logActivity({ type: "Change Detection", district: "Custom Upload", area: `${cdPastFile?.name} → ${cdPresentFile?.name}`, status: "Failed", meta: { error: String(err.message).slice(0, 160) } });
        }
        setProgress("");
    };

    // ── Dummy analysis ──
    const runDummyAnalysis = async () => {
        setProgress("Running analysis pipeline...");
        await new Promise(r => setTimeout(r, 3000));
        setDummyResult({
            status: "success",
            summary: "Analysis complete. 2,847 features detected across the uploaded boundary.",
            details: {
                "Total Features": "2,847", "Buildings Detected": "1,923",
                "Open Plots": "524", "Water Bodies": "12",
                "Road Segments": "388", "Processing Time": "4.2s",
                "Model": "Unified Cartographer (HF)", "Confidence": "94.3%",
            },
        });
        setProgress("");
    };

    const handleSubmit = async () => {
        if (analysisType === "pothole") {
            setError("Pothole detection is under active development — coming soon.");
            return;
        }
        if (isCdType(analysisType)) {
            if (!cdPastFile || !cdPresentFile) {
                setError("Please upload both a PAST and a PRESENT image.");
                return;
            }
        } else if (files.length === 0) {
            return;
        }
        setProcessing(true);
        setError(null);
        setDummyResult(null);

        if (analysisType === "segment") {
            await runSegmentation();
        } else if (isCdType(analysisType)) {
            await runChangeDetection();
        }
        resetUpload();
        setProcessing(false);
    };

    const clearResults = () => {
        segResults.forEach(r => { if (r.inputUrl) URL.revokeObjectURL(r.inputUrl); if (r.maskUrl) URL.revokeObjectURL(r.maskUrl); });
        setSegResults([]);
        setDummyResult(null);
        setCdResult(null);
        setCdPastFile(null);
        setCdPresentFile(null);
        setError(null);
        resetUpload();
    };

    // Expose Upload controls to the guided tour (re-register each render for fresh closures)
    useEffect(() => {
        registerTour("upload", {
            setAnalysisType: (t) => { setAnalysisType(t); clearResults(); },
            addSegFile: async (url, name) => { const f = await tourFetchFile(url, name, "image/tiff"); setFiles([f]); },
            run: () => handleSubmit(),
            setChangeFiles: async (u1, n1, u2, n2) => {
                const a = await tourFetchFile(u1, n1, "image/tiff");
                const b = await tourFetchFile(u2, n2, "image/tiff");
                setCdPastFile(a); setCdPresentFile(b);
            },
            // ── Guided-tour only: show PRE-COMPUTED results instantly (no model run) ──
            // Two segmentation demos, each carrying its real WGS84 bounds so the
            // "Plot on Map" overlay works exactly like a live GeoTIFF upload.
            showCachedSeg: async () => {
                setAnalysisType("segment"); setSegMode("fusion"); setFiles([]);
                const items = [
                    { json: "segmentation1.json", input: "seg1_input.png", name: "guntur_drone_medium.tif",
                      bounds: { west: 80.4357774, south: 16.3065225, east: 80.4390445, north: 16.3096951 } },
                    { json: "segmentation2.json", input: "seg2_input.png", name: "guntur_drone_large.tif",
                      bounds: { west: 80.4332061, south: 16.3055212, east: 80.4378734, north: 16.3100536 } },
                ];
                setSegResults(items.map(it => ({ inputName: it.name, inputUrl: `${SEG_SPACE_BASE}/demo/${it.input}`, isTif: true, bounds: it.bounds, status: "processing" })));
                try {
                    const results = await Promise.all(items.map(async (it) => {
                        const d = await (await fetch(`${SEG_SPACE_BASE}/demo/${it.json}`)).json();
                        return {
                            inputName: it.name, inputUrl: `${SEG_SPACE_BASE}/demo/${it.input}`,
                            maskUrl: `data:image/png;base64,${d.master_map_base64}`,
                            rawMaskB64: d.master_map_base64, classMapB64: d.class_map_base64 || null,
                            classDefs: d.class_defs || null, stats: d.stats || null, mode: "fusion",
                            buildingCount: (typeof d.building_count === "number") ? d.building_count : null,
                            buildingsGeojson: d.buildings_geojson || null, roadsGeojson: d.roads_geojson || null,
                            workingSize: d.working_size || null, isTif: true, bounds: it.bounds, status: "done",
                        };
                    }));
                    setSegResults(results);
                } catch (e) { setSegResults(prev => prev.map(r => ({ ...r, status: "error", error: "demo unavailable" }))); }
            },
            _showCachedCd: async (type, json, past, present) => {
                setAnalysisType(type);
                const pastUrl = `${SEG_SPACE_BASE}/demo/${past}`;
                const presentUrl = `${SEG_SPACE_BASE}/demo/${present}`;
                setCdResult({ pastUrl, presentUrl, changeUrl: null, status: "processing" });
                try {
                    const d = await (await fetch(`${SEG_SPACE_BASE}/demo/${json}`)).json();
                    setCdResult({
                        pastUrl, presentUrl,
                        changeUrl: `data:image/png;base64,${d.change_map_base64}`,
                        changeClassB64: d.change_class_base64 || null, changeDefs: d.change_defs || null,
                        changeColors: d.colors || null, mode: d.mode || "building",
                        stats: d.stats || null, status: "done",
                    });
                } catch (e) { setCdResult(prev => ({ ...prev, status: "error", error: "demo unavailable" })); }
            },
        });
    });
    useEffect(() => () => unregisterTour("upload"), []);

    const completedCount = segResults.filter(r => r.status === "done").length;
    const totalImages = files.filter(f => /\.(jpg|jpeg|png|tif|tiff)$/i.test(f.name)).length;

    // ── Check if submit button should be enabled ──
    // These three run inside their own panel, which has its own Run button and
    // its own file list. The page-level submit would have nothing to submit.
    // Every task now runs inside its own panel, each with its own Run button
    // and its own file list, so the page-level submit has nothing to submit.
    const canSubmit = false;

    return (
        <div className="space-y-4">
            <div className="page-head">
                <div>
                    <div className="page-eyebrow">Analysis</div>
                    <h1 className="page-title">Upload &amp; analysis</h1>
                    <p className="page-sub">Run our models on your own satellite or drone imagery.</p>
                </div>
                <div className="flex items-center gap-1.5">
                    <span className="mono rounded-[4px] border border-[var(--line)] bg-[var(--surface-2)] px-1.5 py-[2px] text-[10px] text-[var(--text-dim)]">GeoTIFF · JPG · PNG</span>
                    <span className="mono rounded-[4px] border border-[var(--line)] bg-[var(--surface-2)] px-1.5 py-[2px] text-[10px] text-[var(--text-dim)]">≤ 500 MB</span>
                </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
                {/* Upload zone + results */}
                <div className="lg:col-span-2 space-y-4">

                    {/* ── CHANGE DETECTION (building/vegetation/water): Dual Upload ── */}
                    {analysisType === "pothole" ? (
                        <PotholePanel />
                    ) : analysisType === "buildings" ? (
                        <BuildingsPanel />
                    ) : analysisType === "landcover" ? (
                        <LandCoverPanel />
                    ) : analysisType === "floorchange" ? (
                        <FloorChangePanel />
                    ) : analysisType === "waterchange" ? (
                        <WaterChangePanel />
                    ) : analysisType === "change" ? (
                        <WaterChangePanel
                            api="/classchange/building"
                            title="Building change"
                            subject="buildings"
                            logLabel="Building change — 2 epochs compared"
                            sub="New and demolished buildings between two dates. A footprint replaced by road or hard standing is separated from one cleared to open ground."
                        />
                    ) : analysisType === "vegetation" ? (
                        <WaterChangePanel
                            api="/classchange/vegetation"
                            title="Vegetation change"
                            subject="green cover"
                            logLabel="Vegetation change — 2 epochs compared"
                            sub="Green cover gained and lost between two dates. Tree, scrub and crop are counted together, so a field turning to scrub is not reported as a loss."
                        />
                    ) : isCdType(analysisType) ? (
                        <div className="space-y-4" data-tour="cd-uploads">
                            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                                {/* Past image upload */}
                                <div
                                    onDrop={e => { e.preventDefault(); e.stopPropagation(); const f = e.dataTransfer.files[0]; if (f) setCdPastFile(f); }}
                                    onDragOver={e => { e.preventDefault(); e.stopPropagation(); }}
                                    onClick={() => document.getElementById("cd-past-input").click()}
                                    className={`bg-[var(--surface)] border-2 border-dashed rounded-lg p-6 text-center cursor-pointer transition-colors ${cdPastFile ? "border-[var(--ok)] bg-[var(--ok-dim)]" : "border-[var(--border-default)] hover:border-[var(--accent)] hover:bg-[var(--accent-dim)]"}`}
                                >
                                    <div className="text-3xl mb-2">🕒</div>
                                    <p className="text-xs font-medium text-[var(--text-primary)]">PAST Image</p>
                                    <p className="text-[10px] text-[var(--text-muted)] mt-1">Upload the older satellite image</p>
                                    {cdPastFile ? (
                                        <div className="mt-2 flex items-center justify-center gap-1">
                                            <span className="text-[10px] text-[var(--ok)] font-medium truncate max-w-[140px]">✓ {cdPastFile.name}</span>
                                            <button onClick={e => { e.stopPropagation(); setCdPastFile(null); }} className="text-red-400 hover:text-[var(--critical)] text-xs ml-1">✕</button>
                                        </div>
                                    ) : (
                                        <p className="text-[10px] text-[var(--text-muted)] mt-2">Click or drag & drop</p>
                                    )}
                                    <input id="cd-past-input" type="file" accept=".jpg,.jpeg,.png,.tif,.tiff,.webp,.bmp"
                                        onChange={e => { if (e.target.files[0]) setCdPastFile(e.target.files[0]); }} className="hidden" />
                                </div>

                                {/* Present image upload */}
                                <div
                                    onDrop={e => { e.preventDefault(); e.stopPropagation(); const f = e.dataTransfer.files[0]; if (f) setCdPresentFile(f); }}
                                    onDragOver={e => { e.preventDefault(); e.stopPropagation(); }}
                                    onClick={() => document.getElementById("cd-present-input").click()}
                                    className={`bg-[var(--surface)] border-2 border-dashed rounded-lg p-6 text-center cursor-pointer transition-colors ${cdPresentFile ? "border-[var(--ok)] bg-[var(--ok-dim)]" : "border-[var(--border-default)] hover:border-[var(--accent)] hover:bg-[var(--accent-dim)]"}`}
                                >
                                    <div className="text-3xl mb-2">📍</div>
                                    <p className="text-xs font-medium text-[var(--text-primary)]">PRESENT Image</p>
                                    <p className="text-[10px] text-[var(--text-muted)] mt-1">Upload the recent satellite image</p>
                                    {cdPresentFile ? (
                                        <div className="mt-2 flex items-center justify-center gap-1">
                                            <span className="text-[10px] text-[var(--ok)] font-medium truncate max-w-[140px]">✓ {cdPresentFile.name}</span>
                                            <button onClick={e => { e.stopPropagation(); setCdPresentFile(null); }} className="text-red-400 hover:text-[var(--critical)] text-xs ml-1">✕</button>
                                        </div>
                                    ) : (
                                        <p className="text-[10px] text-[var(--text-muted)] mt-2">Click or drag & drop</p>
                                    )}
                                    <input id="cd-present-input" type="file" accept=".jpg,.jpeg,.png,.tif,.tiff,.webp,.bmp"
                                        onChange={e => { if (e.target.files[0]) setCdPresentFile(e.target.files[0]); }} className="hidden" />
                                </div>
                            </div>

                            {/* Sensitivity controls */}
                            <div className="bg-[var(--surface)] rounded-[8px] border border-[var(--border-default)] p-4 shadow-sm">
                                <p className="text-xs font-semibold text-[var(--text-primary)] mb-3">Detection Sensitivity</p>
                                <div className="grid grid-cols-2 gap-4">
                                    <div>
                                        <label className="text-[10px] text-[var(--text-muted)] font-medium block mb-1">
                                            Volume Knob: <span className="text-[var(--text-primary)]">{cdVolumeKnob.toFixed(1)}</span>
                                        </label>
                                        <input type="range" min="1" max="20" step="0.5" value={cdVolumeKnob}
                                            onChange={e => setCdVolumeKnob(parseFloat(e.target.value))}
                                            className="w-full h-1.5 bg-[var(--bg-tertiary)] rounded-lg appearance-none cursor-pointer accent-[var(--accent)]" />
                                        <p className="text-[9px] text-[var(--text-muted)] mt-0.5">Higher = more sensitive to small changes</p>
                                    </div>
                                    <div>
                                        <label className="text-[10px] text-[var(--text-muted)] font-medium block mb-1">
                                            Threshold: <span className="text-[var(--text-primary)]">{cdThreshold.toFixed(2)}</span>
                                        </label>
                                        <input type="range" min="0.5" max="1.0" step="0.01" value={cdThreshold}
                                            onChange={e => setCdThreshold(parseFloat(e.target.value))}
                                            className="w-full h-1.5 bg-[var(--bg-tertiary)] rounded-lg appearance-none cursor-pointer accent-[var(--accent)]" />
                                        <p className="text-[9px] text-[var(--text-muted)] mt-0.5">Lower = detects more subtle changes</p>
                                    </div>
                                </div>
                            </div>
                        </div>
                    ) : (
                        /* ── Standard file upload (Segmentation, Boundary, Mask) ── */
                        <div
                            data-tour="upload-zone"
                            onDrop={handleDrop}
                            onDragOver={e => { e.preventDefault(); e.stopPropagation(); }}
                            className="bg-[var(--surface)] border-2 border-dashed border-[var(--border-default)] rounded-lg p-8 text-center hover:border-[var(--accent)] hover:bg-[var(--accent-dim)] transition-colors cursor-pointer"
                            onClick={() => document.getElementById("file-input").click()}
                        >
                            <div className="text-4xl mb-3">📁</div>
                            <p className="text-sm font-medium text-[var(--text-primary)]">Drag & drop files here</p>
                            <p className="text-xs text-[var(--text-muted)] mt-1">or click to browse • multiple files supported</p>
                            <p className="text-[10px] text-[var(--text-muted)] mt-2">Accepts: .jpg, .png, .tif, .tiff, .shp, .shx, .dbf, .prj, .geojson, .zip</p>
                            {analysisType === "segment" && (
                                <p className="text-[10px] text-[var(--accent)] mt-1 font-medium">🧠 Upload multiple satellite tiles — processed sequentially (up to 500 MB each; large files stream via temporary cloud storage)</p>
                            )}
                            <input id="file-input" type="file" multiple accept={ACCEPTED} onChange={handleFileInput} className="hidden" />
                        </div>
                    )}

                    {/* Segmentation engine toggle: SegFormer only vs SegFormer + SAM */}
                    {analysisType === "segment" && (
                        <div className="bg-[var(--surface)] rounded-[8px] border border-[var(--border-default)] p-3 shadow-sm" data-tour="seg-mode">
                            <p className="text-[11px] font-semibold text-[var(--text-primary)] mb-2">Segmentation engine</p>
                            <div className="grid grid-cols-2 gap-2">
                                {[
                                    { id: "semantic", title: "SegFormer", desc: "Labeled buildings / roads / water · fast (~10–40s)" },
                                    { id: "fusion", title: "SegFormer + SAM", desc: "Crisp per-building footprints + roads · slower (~1–2 min)" },
                                ].map(m => (
                                    <button key={m.id} type="button" onClick={() => setSegMode(m.id)}
                                        className={`text-left p-2.5 rounded-lg border transition-colors ${segMode === m.id ? "border-[var(--accent)] bg-[var(--accent-dim)]/40" : "border-[var(--border-default)] hover:border-[var(--accent)]/50"}`}>
                                        <p className="text-xs font-bold text-[var(--text-primary)]">{m.title}</p>
                                        <p className="text-[10px] text-[var(--text-muted)] mt-0.5 leading-snug">{m.desc}</p>
                                    </button>
                                ))}
                            </div>
                        </div>
                    )}

                    {/* File list (for non-change detection) */}
                    {!isCdType(analysisType) && analysisType !== "pothole" && analysisType !== "buildings" && analysisType !== "landcover" && files.length > 0 && (
                        <div className="bg-[var(--surface)] rounded-[8px] border border-[var(--border-default)] p-4 shadow-sm">
                            <div className="flex items-center justify-between mb-3">
                                <h3 className="text-sm font-semibold text-[var(--text-primary)]">Selected Files ({files.length})</h3>
                                <button onClick={() => setFiles([])} className="text-[10px] text-red-400 hover:text-[var(--critical)]">Clear All</button>
                            </div>
                            <div className="space-y-2 max-h-40 overflow-y-auto">
                                {files.map((f, i) => (
                                    <div key={i} className="flex items-center justify-between bg-[var(--bg-tertiary)] rounded-lg px-3 py-2">
                                        <div className="flex items-center gap-2 min-w-0">
                                            <span className="text-sm">{/\.(jpg|jpeg|png)$/i.test(f.name) ? "🖼️" : "📄"}</span>
                                            <span className="text-xs font-medium text-[var(--text-primary)] truncate">{f.name}</span>
                                            <span className="text-[10px] text-[var(--text-muted)]">{(f.size / 1024).toFixed(1)} KB</span>
                                            {f.size > MAX_FILE_SIZE && <span className="text-[10px] text-red-500 font-medium">⚠ Too large</span>}
                                        </div>
                                        <button onClick={() => removeFile(i)} className="text-red-400 hover:text-[var(--critical)] text-xs">✕</button>
                                    </div>
                                ))}
                            </div>
                        </div>
                    )}

                    {/* Upload progress (large files via R2) */}
                    {uploadPct !== null && (
                        <div className="bg-[var(--surface)] rounded-[8px] border border-[var(--accent)]/30 p-4 shadow-sm">
                            <div className="flex items-center justify-between mb-2">
                                <span className="text-xs font-medium text-[var(--text-primary)] flex items-center gap-2">
                                    <span className="w-3 h-3 border-2 border-[var(--accent)]/30 border-t-[var(--accent)] rounded-full animate-spin" />
                                    {uploadLabel || "Uploading…"}
                                </span>
                                <span className="text-xs font-bold text-[var(--accent)]">{uploadPct}%</span>
                            </div>
                            <div className="w-full h-2 bg-[var(--bg-tertiary)] rounded-full overflow-hidden">
                                <div className="h-full bg-[var(--accent)] transition-all duration-150" style={{ width: `${uploadPct}%` }} />
                            </div>
                            {uploadBytes && (
                                <p className="text-[10px] text-[var(--text-muted)] mt-1.5">
                                    {(uploadBytes.loaded / 1048576).toFixed(1)} / {(uploadBytes.total / 1048576).toFixed(1)} MB uploaded to temporary cloud storage…
                                </p>
                            )}
                        </div>
                    )}

                    {/* Error */}
                    {error && (
                        <div className="bg-[var(--critical-dim)] border border-[var(--critical)]/40 rounded-lg p-4 shadow-sm">
                            <div className="flex items-center gap-2 mb-1">
                                <span className="text-lg">❌</span>
                                <h3 className="text-sm font-semibold text-red-400">Error</h3>
                            </div>
                            <p className="text-xs text-red-300">{error}</p>
                        </div>
                    )}

                    {/* Dummy result for non-segment/non-change */}
                    {dummyResult && (
                        <div className="bg-[var(--surface)] rounded-[8px] border border-[var(--ok)]/40 p-4 shadow-sm">
                            <div className="flex items-center gap-2 mb-3">
                                <span className="text-lg">✅</span>
                                <h3 className="text-sm font-semibold text-[var(--ok)]">Analysis Complete</h3>
                            </div>
                            <p className="text-xs text-[var(--text-muted)] mb-3">{dummyResult.summary}</p>
                            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
                                {Object.entries(dummyResult.details).map(([k, v]) => (
                                    <div key={k} className="bg-[var(--bg-tertiary)] rounded-lg p-2">
                                        <p className="text-[10px] text-[var(--text-muted)]">{k}</p>
                                        <p className="text-sm font-bold text-[var(--text-primary)]">{v}</p>
                                    </div>
                                ))}
                            </div>
                        </div>
                    )}

                    {/* ── Change Detection Results ── */}
                    {cdResult && (
                        <div className="space-y-4">
                            <div className="flex items-center justify-between">
                                <div className="flex items-center gap-2">
                                    <h3 className="text-sm font-semibold text-[var(--text-primary)]">🔍 Change Detection Results</h3>
                                    {cdResult.status === "processing" && (
                                        <span className="text-[10px] bg-[var(--alert-dim)] text-[var(--alert)] px-2 py-0.5 rounded-full animate-pulse">Processing...</span>
                                    )}
                                    {cdResult.status === "done" && (
                                        <span className="text-[10px] bg-[var(--ok-dim)] text-[var(--ok)] px-2 py-0.5 rounded-full">✓ Complete</span>
                                    )}
                                    {cdResult.status === "error" && (
                                        <span className="text-[10px] bg-[var(--critical-dim)] text-[var(--critical)] px-2 py-0.5 rounded-full">✕ Failed</span>
                                    )}
                                </div>
                                <button onClick={clearResults} className="text-[10px] text-[var(--text-muted)] hover:text-red-500">Clear Results</button>
                            </div>

                            {/* Color legend (per selected change mode) */}
                            <div className="bg-[var(--surface)] rounded-[8px] border border-[var(--border-default)] p-3 shadow-sm">
                                <p className="text-[10px] text-[var(--text-muted)] font-medium mb-2">{(ANALYSIS_TYPES.find(a => a.id === analysisType)?.label || "CHANGE").toUpperCase()} LEGEND</p>
                                <div className="flex flex-wrap gap-3">
                                    {legendFor(analysisType).map(l => (
                                        <div key={l.label} className="flex items-center gap-1.5">
                                            <span className="w-3 h-3 rounded-sm shrink-0" style={{
                                                background: l.border ? "transparent" : l.color,
                                                border: l.border ? "2px solid #9CA3AF" : `1px solid ${l.color}80`,
                                            }} />
                                            <span className="text-xs text-[var(--text-secondary)]">{l.label}</span>
                                        </div>
                                    ))}
                                </div>
                            </div>

                            {/* Three-column display: Past | Present | Change Map */}
                            <div className="bg-[var(--surface)] rounded-[8px] border border-[var(--border-default)] p-4 shadow-sm">
                                <div className="grid grid-cols-3 gap-3">
                                    {/* Past */}
                                    <div>
                                        <p className="text-[10px] text-[var(--text-muted)] mb-1 font-medium">🕒 PAST Image</p>
                                        {cdResult.pastUrl ? (
                                            <img src={cdResult.pastUrl} alt="Past satellite" className="rounded-lg border border-[var(--border-default)] w-full object-contain max-h-[350px] bg-[var(--bg-secondary)]" />
                                        ) : (
                                            <div className="rounded-lg border border-[var(--border-default)] w-full h-[200px] bg-[var(--bg-tertiary)] flex items-center justify-center">
                                                <span className="text-xs text-[var(--text-muted)]">No preview</span>
                                            </div>
                                        )}
                                    </div>
                                    {/* Present */}
                                    <div>
                                        <p className="text-[10px] text-[var(--text-muted)] mb-1 font-medium">📍 PRESENT Image</p>
                                        {cdResult.presentUrl ? (
                                            <img src={cdResult.presentUrl} alt="Present satellite" className="rounded-lg border border-[var(--border-default)] w-full object-contain max-h-[350px] bg-[var(--bg-secondary)]" />
                                        ) : (
                                            <div className="rounded-lg border border-[var(--border-default)] w-full h-[200px] bg-[var(--bg-tertiary)] flex items-center justify-center">
                                                <span className="text-xs text-[var(--text-muted)]">No preview</span>
                                            </div>
                                        )}
                                    </div>
                                    {/* Change Map Output */}
                                    <div>
                                        <p className="text-[10px] text-[var(--text-muted)] mb-1 font-medium">🔥 CHANGE MAP — AI Output</p>
                                        {cdResult.status === "processing" && (
                                            <div className="rounded-lg border border-[var(--border-default)] w-full h-[200px] bg-[var(--bg-tertiary)] flex flex-col items-center justify-center gap-2">
                                                <div className="w-6 h-6 border-2 border-[var(--accent)]/30 border-t-[var(--accent)] rounded-full animate-spin" />
                                                <span className="text-xs text-[var(--text-muted)]">Detecting changes...</span>
                                            </div>
                                        )}
                                        {cdResult.status === "done" && cdResult.changeUrl && (
                                            <img src={cdResult.changeUrl} alt="Change detection output" className="rounded-lg border border-[var(--accent)]/20 w-full object-contain max-h-[350px] bg-[var(--bg-secondary)]" />
                                        )}
                                        {cdResult.status === "error" && (
                                            <div className="rounded-lg border border-[var(--critical)]/40 w-full h-[200px] bg-[var(--critical-dim)] flex flex-col items-center justify-center gap-1">
                                                <span className="text-2xl">⚠️</span>
                                                <span className="text-xs text-red-500">{cdResult.error || "Failed"}</span>
                                            </div>
                                        )}
                                    </div>
                                </div>

                                {/* Download button */}
                                {cdResult.status === "done" && cdResult.changeUrl && (
                                    <div className="mt-3 flex justify-end">
                                        <a href={cdResult.changeUrl} download="ai_change_detection_output.png"
                                            className="text-xs text-[var(--accent)] hover:brightness-125 font-medium flex items-center gap-1">
                                            📥 Download Change Map
                                        </a>
                                    </div>
                                )}

                                {/* Multi-format export */}
                                {cdResult.status === "done" && (
                                    <ExportRow
                                        baseName="change_detection"
                                        pngUrl={cdResult.changeUrl}
                                        stats={cdResult.stats ? Object.fromEntries(Object.entries(cdResult.stats).filter(([k]) => k !== "counts")) : null}
                                        classMapB64={cdResult.changeClassB64} classDefs={cdResult.changeDefs}
                                        bounds={cdResult.pastBounds} colors={CHANGE_CLASS_COLORS} onError={setError}
                                    />
                                )}

                                {/* Change statistics */}
                                {cdResult.status === "done" && cdResult.stats && (
                                    <div className="mt-4 border-t border-[var(--border-default)] pt-3">
                                        {cdResult.stats.counts && (
                                            <div className="flex flex-wrap gap-2 mb-3 text-[11px]">
                                                <span className="bg-[#00DC00]/15 text-[#0a8a0a] font-semibold px-2.5 py-1 rounded-full">🏗️ {cdResult.stats.counts.new_construction} new buildings</span>
                                                <span className="bg-[#EB2828]/15 text-[#c02020] font-semibold px-2.5 py-1 rounded-full">🚧 {cdResult.stats.counts.demolished} demolished</span>
                                            </div>
                                        )}
                                        <p className="text-[10px] text-[var(--text-muted)] font-medium mb-2">CHANGE SUMMARY (% of area)</p>
                                        <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
                                            {legendFor(analysisType).map(l => (
                                                <div key={l.key} className="bg-[var(--bg-tertiary)] rounded-lg p-2">
                                                    <div className="flex items-center gap-1.5 mb-0.5">
                                                        <span className="w-2.5 h-2.5 rounded-sm shrink-0" style={{ background: l.color }} />
                                                        <p className="text-[10px] text-[var(--text-muted)] truncate">{l.label}</p>
                                                    </div>
                                                    <p className="text-sm font-bold text-[var(--text-primary)]">
                                                        {cdResult.stats[l.key]?.percent ?? 0}%
                                                    </p>
                                                </div>
                                            ))}
                                        </div>
                                        <p className="text-[10px] text-[var(--text-muted)] mt-2">Buildings matched as whole footprints (instance-level) — not pixel differencing.</p>
                                    </div>
                                )}
                            </div>
                        </div>
                    )}

                    {/* ── Segmentation Results ── */}
                    {segResults.length > 0 && (
                        <div className="space-y-4">
                            <div className="flex items-center justify-between">
                                <div className="flex items-center gap-2">
                                    <h3 className="text-sm font-semibold text-[var(--text-primary)]">🧠 Segmentation Results</h3>
                                    <span className="mono text-[10px] bg-[var(--accent-dim)] text-[var(--accent)] border border-[var(--accent)]/40 px-1.5 py-[2px] rounded-[4px]">
                                        {completedCount}/{totalImages} done
                                    </span>
                                </div>
                                <button onClick={clearResults} className="text-[10px] text-[var(--text-muted)] hover:text-red-500">Clear Results</button>
                            </div>

                            {/* Color legend */}
                            <div className="bg-[var(--surface)] rounded-[8px] border border-[var(--border-default)] p-3 shadow-sm">
                                <p className="text-[10px] text-[var(--text-muted)] font-medium mb-2">MASK COLOR LEGEND</p>
                                <div className="flex flex-wrap gap-3">
                                    {MASK_LEGEND.map(l => (
                                        <div key={l.label} className="flex items-center gap-1.5">
                                            <span className="w-3 h-3 rounded-sm shrink-0 border border-black/10" style={{ background: l.color }} />
                                            <span className="text-xs text-[var(--text-secondary)]">{l.label}</span>
                                        </div>
                                    ))}
                                </div>
                            </div>

                            {/* Each result: side-by-side input + mask */}
                            {segResults.map((r, idx) => (
                                <div key={idx} className="bg-[var(--surface)] rounded-[8px] border border-[var(--border-default)] p-4 shadow-sm">
                                    <div className="flex items-center justify-between mb-3">
                                        <div className="flex items-center gap-2">
                                            <span className="text-xs font-medium text-[var(--text-primary)]">📸 {r.inputName}</span>
                                            {r.status === "processing" && (
                                                <span className="text-[10px] bg-[var(--alert-dim)] text-[var(--alert)] px-2 py-0.5 rounded-full animate-pulse">Processing...</span>
                                            )}
                                            {r.status === "done" && (
                                                <span className="text-[10px] bg-[var(--ok-dim)] text-[var(--ok)] px-2 py-0.5 rounded-full">✓ Done</span>
                                            )}
                                            {r.status === "error" && (
                                                <span className="text-[10px] bg-[var(--critical-dim)] text-[var(--critical)] px-2 py-0.5 rounded-full">✕ Failed</span>
                                            )}
                                        </div>
                                        {r.maskUrl && (
                                            <a href={r.maskUrl} download={`mask_${r.inputName.replace(/\.[^.]+$/, "")}.png`} className="text-[10px] text-[var(--accent)] hover:brightness-125 font-medium">
                                                📥 Download
                                            </a>
                                        )}
                                    </div>

                                    <div className="grid grid-cols-2 gap-3">
                                        <div>
                                            <p className="text-[10px] text-[var(--text-muted)] mb-1 font-medium">INPUT — Satellite Image</p>
                                            {r.inputUrl ? (
                                                <img src={r.inputUrl} alt={`Input: ${r.inputName}`} className="rounded-lg border border-[var(--border-default)] w-full object-contain max-h-[350px] bg-[var(--bg-secondary)]" />
                                            ) : (
                                                <div className="rounded-lg border border-[var(--border-default)] w-full h-[200px] bg-[var(--bg-tertiary)] flex flex-col items-center justify-center gap-1">
                                                    <span className="text-3xl">🖼️</span>
                                                    <span className="text-xs text-[var(--text-muted)] font-medium">{r.inputName}</span>
                                                    <span className="text-[10px] text-[var(--text-muted)]">Preview not available for this format</span>
                                                </div>
                                            )}
                                        </div>
                                        {/* Output */}
                                        <div>
                                            <p className="text-[10px] text-[var(--text-muted)] mb-1 font-medium">OUTPUT — {r.mode === "fusion" ? "Per-building instances + roads (SegFormer + SAM)" : "AI Segmentation Mask"}</p>
                                            {r.status === "processing" && (
                                                <div className="rounded-lg border border-[var(--border-default)] w-full h-[200px] bg-[var(--bg-tertiary)] flex flex-col items-center justify-center gap-2">
                                                    <div className="w-6 h-6 border-2 border-[var(--accent)]/30 border-t-[var(--accent)] rounded-full animate-spin" />
                                                    <span className="text-xs text-[var(--text-muted)]">Segmenting...</span>
                                                </div>
                                            )}
                                            {r.status === "done" && r.maskUrl && (
                                                <img src={r.maskUrl} alt={`Mask: ${r.inputName}`} className="rounded-lg border border-[var(--accent)]/20 w-full object-contain max-h-[350px] bg-[var(--bg-secondary)]" />
                                            )}
                                            {r.status === "error" && (
                                                <div className="rounded-lg border border-[var(--critical)]/40 w-full h-[200px] bg-[var(--critical-dim)] flex flex-col items-center justify-center gap-1">
                                                    <span className="text-2xl">⚠️</span>
                                                    <span className="text-xs text-red-500">{r.error || "Failed"}</span>
                                                </div>
                                            )}
                                        </div>
                                    </div>

                                    {/* Building count (fusion mode) */}
                                    {r.status === "done" && r.mode === "fusion" && typeof r.buildingCount === "number" && (
                                        <div className="mt-3 flex items-center gap-2 text-[11px]">
                                            <span className="bg-[var(--accent-dim)]/50 text-[var(--accent)] font-semibold px-2.5 py-1 rounded-full">🏢 {r.buildingCount.toLocaleString()} buildings detected</span>
                                            <span className="text-[var(--text-muted)]">individually separated with SAM-refined edges</span>
                                        </div>
                                    )}

                                    {/* Class distribution stats (skip the building_count integer) */}
                                    {r.status === "done" && r.stats && (
                                        <div className="mt-3 grid grid-cols-2 sm:grid-cols-4 gap-2">
                                            {Object.entries(r.stats).filter(([k, v]) => k !== "Background" && v && typeof v.percent === "number").map(([k, v]) => (
                                                <div key={k} className="bg-[var(--bg-tertiary)] rounded-lg p-2">
                                                    <p className="text-[10px] text-[var(--text-muted)] truncate">{k}</p>
                                                    <p className="text-sm font-bold text-[var(--text-primary)]">{v.percent}%</p>
                                                </div>
                                            ))}
                                        </div>
                                    )}

                                    {/* Fusion vector exports (per-building footprints + roads) */}
                                    {r.status === "done" && r.mode === "fusion" && r.buildingsGeojson?.features?.length > 0 && (
                                        <div className="mt-3 flex flex-wrap gap-2">
                                            <button onClick={() => downloadFusionVectors(r, "buildings")}
                                                className="text-[10px] font-medium px-2.5 py-1.5 rounded-lg border border-[var(--accent)]/40 text-[var(--accent)] hover:bg-[var(--accent-dim)]/40">
                                                📥 Building footprints (GeoJSON)
                                            </button>
                                            {r.roadsGeojson?.features?.length > 0 && (
                                                <button onClick={() => downloadFusionVectors(r, "roads")}
                                                    className="text-[10px] font-medium px-2.5 py-1.5 rounded-lg border border-[var(--border-default)] text-[var(--text-secondary)] hover:border-[var(--accent)]/40">
                                                    📥 Roads (GeoJSON)
                                                </button>
                                            )}
                                            {!r.bounds && <span className="text-[10px] text-[var(--text-muted)] self-center">· pixel coords (upload GeoTIFF for georeferenced output)</span>}
                                        </div>
                                    )}

                                    {/* Multi-format export */}
                                    {r.status === "done" && (
                                        <ExportRow
                                            baseName={r.inputName.replace(/\.[^.]+$/, "") + "_segmentation"}
                                            pngUrl={r.maskUrl} stats={r.stats}
                                            classMapB64={r.classMapB64} classDefs={r.classDefs}
                                            bounds={r.bounds} colors={SEG_CLASS_COLORS} onError={setError}
                                        />
                                    )}

                                    {/* Plot on Map (GeoTIFF only) */}
                                    {r.status === "done" && r.isTif && (
                                        r.bounds ? (
                                            <button
                                                onClick={() => plotOnMap(r)}
                                                data-tour="plot-overlay"
                                                className="mt-3 w-full py-2 rounded-lg text-xs font-semibold bg-[var(--accent)] text-[#04201C] hover:brightness-110 transition-colors flex items-center justify-center gap-2"
                                            >
                                                🗺️ Plot Detection Overlay on Map
                                            </button>
                                        ) : (
                                            <p className="mt-3 text-[10px] text-[var(--text-muted)] italic">
                                                This GeoTIFF has no embedded geo-reference, so it can't be placed on the map.
                                            </p>
                                        )
                                    )}
                                </div>
                            ))}
                        </div>
                    )}
                </div>

                {/* Sidebar */}
                <div className="space-y-3 lg:sticky lg:top-0 lg:self-start">
                    <div className="bg-[var(--surface)] rounded-[8px] border border-[var(--border-default)] p-5 shadow-sm">
                        <h3 className="panel-title mb-3">Analysis type</h3>
                        <div className="space-y-1.5">
                            {ANALYSIS_TYPES.map(at => (
                                <label
                                    key={at.id}
                                    data-tour={`atype-${at.id}`}
                                    className={`relative block overflow-hidden rounded-[6px] border px-3 py-2.5 cursor-pointer transition-colors ${analysisType === at.id ? "border-[var(--accent)] bg-[var(--accent-dim)] shadow-[inset_2px_0_0_var(--accent)]" : "border-[var(--border-default)] hover:bg-[var(--surface-2)]"}`}
                                >
                                    <input type="radio" name="analysis" value={at.id} checked={analysisType === at.id}
                                        onChange={() => { setAnalysisType(at.id); clearResults(); }} className="sr-only" />
                                    <p className="text-[13px] font-medium text-[var(--text-primary)] flex items-center gap-2">
                                        {at.label}
                                        {at.dev && <span className="text-[9px] font-semibold px-1.5 py-0.5 rounded-full bg-[var(--alert-dim)] text-[var(--alert)]">DEV</span>}
                                    </p>
                                    <p className="text-xs text-[var(--text-muted)] mt-1">{at.desc}</p>
                                </label>
                            ))}
                        </div>
                    </div>

                    {analysisType !== "pothole" && analysisType !== "landcover" && analysisType !== "waterchange" && <button
                        onClick={handleSubmit}
                        data-tour="run-btn"
                        disabled={!canSubmit}
                        className={`w-full py-2.5 rounded-[6px] text-[13px] font-semibold transition-[filter,background] ${canSubmit ? "bg-[var(--accent)] text-[#04201C] hover:brightness-110" : "bg-[var(--surface-2)] border border-[var(--line)] text-[var(--text-muted)] cursor-not-allowed"} ${processing ? "animate-pulse" : ""}`}
                    >
                        {processing
                            ? progress || "Processing..."
                            : analysisType === "segment"
                                ? `🧠 Run AI Segmentation${totalImages > 1 ? ` (${totalImages} images)` : ""}`
                                : analysisType === "pothole"
                                    ? "Detect road damage"
                                    : isCdType(analysisType)
                                        ? `🔍 Run ${ANALYSIS_TYPES.find(a => a.id === analysisType)?.label || "Change Detection"}`
                                        : "Run Analysis"
                        }
                    </button>}

                    {processing && (analysisType === "segment" || isCdType(analysisType)) && (
                        <button onClick={() => { abortRef.current = true; }} className="w-full py-2 rounded-[6px] text-xs font-medium text-[var(--critical)] border border-[var(--critical)]/40 hover:bg-[var(--critical-dim)] transition-colors">
                            ✕ Stop Processing
                        </button>
                    )}

                    {analysisType === "segment" ? (
                        <div className="bg-[var(--bg-card)] border border-[var(--accent)]/30 rounded-lg p-4 space-y-3">
                            <p className="text-xs text-[var(--accent)] font-medium">🧠 AI Segmentation</p>
                            <p className="text-xs text-[var(--text-muted)] leading-relaxed">
                                Each image is processed one at a time. Up to 500 MB per file (large files upload to temporary cloud storage and auto-delete on refresh or next run).
                            </p>
                            <div className="border-t border-[var(--border-default)] pt-3">
                                <p className="text-xs text-[var(--text-secondary)] font-medium mb-2">Color Legend:</p>
                                <div className="space-y-1.5">
                                {MASK_LEGEND.map(l => (
                                    <div key={l.label} className="flex items-center gap-2.5">
                                        <span className="w-3 h-3 rounded-sm shrink-0" style={{ background: l.color }} />
                                        <span className="text-xs text-[var(--text-muted)]">{l.label}</span>
                                    </div>
                                ))}
                                </div>
                            </div>
                        </div>
                    ) : isCdType(analysisType) ? (
                        <div className="bg-[var(--bg-card)] border border-orange-500/30 rounded-lg p-4 space-y-3">
                            <p className="text-xs text-orange-400 font-medium">🔍 {ANALYSIS_TYPES.find(a => a.id === analysisType)?.label}</p>
                            <p className="text-xs text-[var(--text-muted)] leading-relaxed">
                                Upload two images of the same area from different dates (PAST + PRESENT). Both are classified on one shared grid and differenced, so what replaced the thing that went is part of the answer.
                            </p>
                        </div>
                    ) : analysisType === "landcover" ? (
                        <div className="bg-[var(--surface)] border border-[var(--line)] rounded-[8px] p-4 space-y-2.5">
                            <p className="panel-title">Land-use classification</p>
                            <p className="text-xs text-[var(--text-muted)] leading-relaxed">
                                Our land-use model classifies every pixel into nine classes over
                                four of its encoder layers. It labels every pixel as one of nine land-cover classes,
                                so you get the land-use breakdown of a whole frame rather than one class of object.
                            </p>
                            <p className="text-[11px] text-[var(--text-muted)] leading-relaxed">
                                Scored at <strong className="text-[var(--text-secondary)]">building IoU 0.77</strong> against
                                2,146 hand-drawn polygons over 1 km² of Ongole. Upload a GeoTIFF and the areas come back
                                in hectares; a plain JPG or PNG carries no ground resolution, so the server asks for one
                                rather than guessing.
                            </p>
                            <p className="text-[11px] text-[var(--text-muted)] leading-relaxed">
                                To run it over a drawn area of the city instead of an upload, use
                                <strong className="text-[var(--text-secondary)]"> Land cover (9 class)</strong> on the Mapping page.
                            </p>
                        </div>
                    ) : analysisType === "floorchange" ? (
                        <div className="bg-[var(--surface)] border border-[var(--line)] rounded-[8px] p-4 space-y-2.5">
                            <p className="panel-title">Building floor change</p>
                            <p className="text-xs text-[var(--text-muted)] leading-relaxed">
                                The only task on this page that takes a boundary instead of an image. It
                                reads no imagery: the two floor records this city has are the
                                <strong className="text-[var(--text-secondary)]"> 2017 municipal survey</strong>, where a
                                surveyor counted storeys door to door, and the
                                <strong className="text-[var(--text-secondary)]"> 2022 drone DSM</strong>, where height is
                                measured off the surface model and divided into storeys.
                            </p>
                            <p className="text-[11px] text-[var(--text-muted)] leading-relaxed">
                                Those two do not agree even where nothing was built. Measured across the
                                whole survey, the height rule reproduces the surveyed count for
                                <strong className="text-[var(--text-secondary)]"> 54%</strong> of buildings, and the
                                errors run one way — a flat roof with a parapet, a water tank or a stair
                                head all read as extra height. So a building is flagged only where its 2022
                                height is an <strong className="text-[var(--text-secondary)]">outlier for its own
                                recorded floor class</strong>, not where it simply differs by one.
                            </p>
                            <p className="text-[11px] text-[var(--text-muted)] leading-relaxed">
                                Read the <strong className="text-[var(--text-secondary)]">ward table</strong>. The bar is
                                calibrated so about 15% of any class clears it, so a ward at 15% is
                                unremarkable and one at 30% is worth a visit — several hundred buildings
                                average out the error that a single pin cannot.
                            </p>
                            <p className="text-[11px] text-[var(--text-muted)] leading-relaxed">
                                Each building also carries its surveyed land use, ward, locality and whether
                                it falls inside a mapped industrial zone, so the flags can be read by use as
                                well as by place. To see the same run drawn on the map, use
                                <strong className="text-[var(--text-secondary)]"> Building floor change</strong> on the
                                Mapping page.
                            </p>
                        </div>
                    ) : analysisType === "waterchange" ? (
                        <div className="bg-[var(--surface)] border border-[var(--line)] rounded-[8px] p-4 space-y-2.5">
                            <p className="panel-title">Water change &amp; encroachment</p>
                            <p className="text-xs text-[var(--text-muted)] leading-relaxed">
                                The same land-use model, run on both dates and differenced. It needs no
                                second set of weights, and it improves whenever land cover does.
                            </p>
                            <p className="text-[11px] text-[var(--text-muted)] leading-relaxed">
                                What it adds over a gain/loss mask is <strong className="text-[var(--text-secondary)]">what replaced the water</strong>.
                                Water that became building, road or developed ground is reported as
                                <strong className="text-[var(--text-secondary)]"> encroachment</strong>; water that became bare soil
                                or vegetation is <strong className="text-[var(--text-secondary)]">recession</strong> — a level drop,
                                often seasonal. The same square metres, but a very different finding.
                            </p>
                            <p className="text-[11px] text-[var(--text-muted)] leading-relaxed">
                                Both uploads must cover the same ground; they are resampled onto one grid at the
                                coarser of the two resolutions before anything is compared. Upload GeoTIFFs — a plain
                                JPG or PNG carries no ground resolution, so areas cannot be computed.
                            </p>
                            <p className="text-[11px] text-[var(--text-muted)] leading-relaxed">
                                To run it over a drawn area against the imagery already on the server (2017 satellite,
                                2022 drone, 2026 satellite), use
                                <strong className="text-[var(--text-secondary)]"> Water change</strong> on the Mapping page.
                            </p>
                        </div>
                    ) : analysisType === "pothole" ? (
                        <div className="bg-[var(--surface)] border border-[var(--line)] rounded-[8px] p-4 space-y-2.5">
                            <p className="panel-title">Pothole detection</p>
                            <p className="text-xs text-[var(--text-muted)] leading-relaxed">
                                Our road-damage detector finds potholes and cracks on drone imagery and draws them on the image.
                                <strong className="text-[var(--text-secondary)]"> Auto</strong> picks a confidence per image; <strong className="text-[var(--text-secondary)]">Manual</strong> lets you set the threshold.
                            </p>
                            <p className="text-[11px] text-[var(--text-muted)] leading-relaxed">
                                Best on top-down drone shots of the road surface. The model runs on a Hugging Face Space, so the first image after a quiet spell can take a minute.
                            </p>
                        </div>
                    ) : (
                        <div className="bg-[var(--bg-card)] border border-yellow-500/30 rounded-lg p-4">
                            <p className="text-xs text-yellow-400 font-medium">⚡ Backend Pipeline</p>
                            <p className="text-xs text-[var(--text-muted)] mt-1.5 leading-relaxed">
                                Analysis runs on our inference server, with a cloud fallback.
                            </p>
                        </div>
                    )}
                </div>
            </div>
        </div>
    );
}
