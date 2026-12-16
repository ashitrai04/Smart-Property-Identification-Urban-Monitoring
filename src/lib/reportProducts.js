/*
 * The data that travels with the report.
 *
 * A reviewer who is told "274 new buildings" and handed only a PDF cannot do
 * anything with it except believe it. The point of attaching the exports is
 * that the finding opens in their own GIS and can be disagreed with — so the
 * mail carries the result as vectors and, where the model produced one, as a
 * raster too.
 *
 * Which formats appear depends on what the run actually produced. A land-cover
 * run has no vectors worth sending and a building run has no raster; offering
 * an empty file of either would be worse than offering neither.
 *
 * Everything is fetched from the GPU server here, in the browser, rather than
 * server-side: that server sits behind a tunnel whose address changes on every
 * restart and which the Vercel function has no route to. The browser already
 * knows how to reach it, because it has been talking to it all along.
 */
import { gpuBase } from "./modelApi";

/** Rough ceiling per file. Anything larger is skipped rather than stalling a send. */
const MAX_FETCH_BYTES = 24 * 1024 * 1024;

const blobToBase64 = (blob) =>
    new Promise((resolve, reject) => {
        const fr = new FileReader();
        fr.onload = () => resolve(String(fr.result).split(",")[1] || "");
        fr.onerror = () => reject(new Error("could not read blob"));
        fr.readAsDataURL(blob);
    });

/** Fetch one artefact off the job, tolerantly: a missing format is not an error. */
async function grab(url, { timeout = 45_000 } = {}) {
    const ctl = new AbortController();
    const t = setTimeout(() => ctl.abort(), timeout);
    try {
        const r = await fetch(url, { signal: ctl.signal });
        if (!r.ok) return null;
        const blob = await r.blob();
        if (!blob.size || blob.size > MAX_FETCH_BYTES) return null;
        return blob;
    } catch {
        return null;
    } finally {
        clearTimeout(t);
    }
}

/** Features as a GeoJSON FeatureCollection string, properties cleaned of internals. */
function featuresToGeoJSON(feats) {
    const out = {
        type: "FeatureCollection",
        features: feats.map((f) => {
            const p = { ...(f.properties || {}) };
            // Drawing state is not survey data; it would only confuse a GIS.
            for (const k of Object.keys(p)) if (k.startsWith("_") || k === "colour" || k === "floorBin") delete p[k];
            return { type: "Feature", geometry: f.geometry, properties: p };
        }),
    };
    return JSON.stringify(out);
}

/** A flat attribute table, for whoever opens it in a spreadsheet to cost the work. */
function featuresToCSV(feats) {
    if (!feats.length) return null;
    const keys = [...new Set(feats.flatMap((f) => Object.keys(f.properties || {})))]
        .filter((k) => !k.startsWith("_") && k !== "colour" && k !== "floorBin");
    if (!keys.length) return null;
    const cell = (v) => {
        if (v == null) return "";
        const s = String(v);
        return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
    };
    const lines = [["id", ...keys].join(",")];
    feats.forEach((f, i) => lines.push([i + 1, ...keys.map((k) => cell(f.properties?.[k]))].join(",")));
    return lines.join("\n");
}

/**
 * Gather everything the email should carry.
 *
 * @param {object} o
 * @param {Blob}   o.reportBlob   the PDF
 * @param {string} o.reportName
 * @param {Array}  o.feats        features on the map
 * @param {object} o.job          finished job, for the server-side artefacts
 * @param {boolean} o.isRaster    whether this model produced a class raster
 * @param {string} o.baseName     stem for the file names
 * @param {(s:string)=>void} [o.onStep]  progress text for the UI
 * @returns {Promise<Array<{name,kind,label,contentType,base64,bytes}>>}
 */
export async function collectProducts({
    reportBlob, reportName, feats = [], job = null, isRaster = false,
    baseName = "result", onStep = () => {},
}) {
    const out = [];
    const push = async (blob, { name, kind, label, contentType }) => {
        if (!blob || !blob.size) return;
        out.push({
            name, kind, label, contentType,
            base64: await blobToBase64(blob),
            bytes: blob.size,
        });
    };

    onStep("Packing the report…");
    await push(reportBlob, {
        name: reportName, kind: "report", label: "Run report (2 pages)",
        contentType: "application/pdf",
    });

    /* ── vectors ── */
    if (feats.length) {
        onStep("Writing GeoJSON…");
        await push(new Blob([featuresToGeoJSON(feats)], { type: "application/geo+json" }), {
            name: `${baseName}.geojson`, kind: "vector", label: "Vector result — GeoJSON (EPSG:4326)",
            contentType: "application/geo+json",
        });

        const csv = featuresToCSV(feats);
        if (csv) {
            onStep("Writing attribute table…");
            await push(new Blob([csv], { type: "text/csv" }), {
                name: `${baseName}_attributes.csv`, kind: "table", label: "Attribute table — CSV",
                contentType: "text/csv",
            });
        }

        // Shapefile is what most departmental GIS installs still expect, and
        // shp-write is already bundled for the Analysis page's exports.
        try {
            onStep("Writing Shapefile…");
            const { default: shpwrite } = await import("@mapbox/shp-write");
            const zip = await shpwrite.zip(JSON.parse(featuresToGeoJSON(feats)), { outputType: "blob" });
            await push(zip, {
                name: `${baseName}_shapefile.zip`, kind: "vector", label: "Vector result — ESRI Shapefile",
                contentType: "application/zip",
            });
        } catch {
            // Shapefile cannot represent mixed geometry types; when it refuses,
            // GeoJSON and GeoPackage already cover the same ground.
        }
    }

    /* ── whatever the server itself holds for this job ── */
    if (job?.id) {
        const base = gpuBase();
        if (base) {
            onStep("Fetching GeoPackage from the server…");
            const gpkg = await grab(`${base}/results/${job.id}/download`);
            await push(gpkg, {
                name: `${baseName}.gpkg`, kind: "vector", label: "Vector result — GeoPackage",
                contentType: "application/geopackage+sqlite3",
            });

            if (isRaster) {
                onStep("Fetching classified raster…");
                const tif = await grab(`${base}/results/${job.id}/classes.tif`);
                await push(tif, {
                    name: `${baseName}_classes.tif`, kind: "raster",
                    label: "Classified raster — GeoTIFF",
                    contentType: "image/tiff",
                });
            }
        }
    }

    return out;
}
