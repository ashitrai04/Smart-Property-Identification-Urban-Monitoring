import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import mapboxgl from "mapbox-gl";
import { Download, Play, Ruler, Square, Trash2 } from "lucide-react";
import { Button, Pill } from "./ui";
import {
    beginGpuWork,
    gpuBase,
    gpuOnlyFetch,
    offlineMessage,
    probeGpu,
    useGpuStatus,
} from "../lib/modelApi";
import {
    floorBin, heightEpochFor, heightFetch, heightsAvailable, lastHeightProbe,
    measureFeatures,
    summarise,
} from "../lib/heights";
import { logActivity } from "../lib/activityLog";
import {
    deleteRun, listRuns, publishRun, pushRun, refreshRunning, rememberRun, syncRuns, takeRunForMap, unpublishRun, whenLabel,
} from "../lib/recentRuns";
import { toKml } from "../lib/kml";
import { takeFromMap } from "../lib/mapHandoff";
import RunQuery from "./RunQuery";
import { runLabel, runWhen } from "./RunsRail";
import { registerTour, unregisterTour } from "../tour/tourBus";
import { getSourceSafe, hasLayer, hasSource } from "../lib/mapSafe";
import SendReportPanel from "./SendReportPanel";
import Scene3DLayer from "./Scene3DLayer";
import { LAYER_COLOUR as C } from "../lib/layerPalette";
import { featurePopupHTML, featureTitle } from "../lib/sopAttributes";

/*
 * Run a model over the polygon drawn on the map, and watch it work.
 *
 * The Analysis page answers "what is in this image I am uploading". This
 * answers "what is in this piece of ground", which is the question a survey
 * actually asks — and it needs no upload, because the orthomosaic is already
 * on the server.
 *
 * Nothing here is a fake progress animation. The server appends each window's
 * buildings to a live feed as that window finishes, and this polls it and
 * draws what has arrived, so a building appearing on the map means a building
 * was genuinely just found. Each one lands as the detector drew it and then
 * settles into its regularized outline a beat later — the two stages the
 * pipeline really has, paced so the change is visible rather than instant.
 */
const SRC = "area-model-src";
const FILL = "area-model-fill";
const LINE = "area-model-line";
const LABEL = "area-model-label";
const CENTRE = "area-model-centreline";
// The result layers a query filters.
const QUERY_LAYERS = ["area-model-fill", "area-model-line", "area-model-label", "area-model-centreline"];
// Land cover is a raster result, not a vector one: nine classes over every
// pixel of the AOI. Drawing it as polygons would be millions of them, so it
// comes back as map tiles cut from the job's classes.tif, already coloured by
// the server from the same palette the legend is built from.
const LC_SRC = "area-landcover-src";
const LC_LAYER = "area-landcover-raster";
/*
 * The preview layer: what a run has found so far, while it is still running.
 *
 * Building delineation has always filled the map window by window, because
 * each of its windows produces finished footprints. Nothing else does. Road
 * extraction and land cover accumulate class probabilities over the whole
 * area and take one argmax at the end, exactly so that no seam appears where
 * two windows meet; open plot finds the same plot on two overlapping tiles
 * and keeps one; a change run cannot judge anything until both dates have
 * been read. For those the server now streams a provisional sketch of each
 * window, and it lands here.
 *
 * Its own source, and never `featsRef`. A preview is drawn and nothing else:
 * it is not counted, not measured, not exported, and it is removed the moment
 * the real result arrives. Keeping it in a separate collection is what makes
 * that guarantee structural rather than a rule someone has to remember - the
 * count, the statistics and the download read `featsRef`, which a preview
 * never enters.
 */
const PREV_SRC = "area-model-preview-src";
const PREV_FILL = "area-model-preview-fill";
const PREV_LINE = "area-model-preview-line";
// For a preview whose layer is not in the palette - an epoch of a change run,
// say, where the footprints are neither a class nor a verdict yet.
const PREVIEW_COLOUR = "#E2E8F0";
// A ceiling, so a long run over broken ground cannot grow the preview without
// limit. The oldest sketches go first; they are the ones furthest from where
// the job is working now.
const MAX_PREVIEW = 20000;
/*
 * How long the machine may stay silent about a running job before the panel
 * stops claiming to be following it.
 *
 * Sixty seconds against a 1.2 s tick, so it takes a long run of consecutive
 * failures rather than one slow round trip - the quick tunnel answers in
 * 1.4-3.0 s idle and up to 11 s while the map is pulling tiles, and a single
 * timeout means "loaded", not "gone". Unchanged progress is explicitly NOT
 * what is measured: a change run spends well over a minute inside one
 * window, and there is nothing wrong with it.
 */
const STALL_MS = 60_000;
// How strongly a class raster is drawn over the imagery. A class map IS the
// answer rather than an annotation on top of one, so it starts strong - but
// at 0.8 the ground underneath disappears, and the first thing anyone asks of
// a classification is whether it agrees with what is actually there. 0.75
// keeps the imagery legible through it while the colours still read.
const LC_MIN_OPACITY = 0.75;

/*
 * Height written on each roof.
 *
 * Only from this zoom: a 10 m building is about 30 px across at z16, which is
 * narrower than the text, so labelling below here produces a field of numbers
 * sitting on nothing legible. Mapbox drops labels that would collide rather
 * than drawing them on top of each other, so in dense fabric the ones that
 * survive are readable instead of all of them being a smear.
 */
const LABEL_MINZOOM = 16.5;

/*
 * How hard to work, mirroring the QGIS plugin's own presets.
 *
 * "Best" runs the model at four resolutions and keeps only what two of them
 * agree on. It finds a little more, and it costs about four times as much:
 * measured on one AOI, 98.3s against 28.1s for a single pass, for 18
 * buildings against 16.
 *
 * Fast is the default here, deliberately. Every job on this machine queues
 * behind every other one - a 6 GB card cannot run two multi-scale passes - so
 * a slow default does not just make your own run slow, it blocks the next
 * person's. Reach for Best on a small area you care about.
 */
/*
 * Land-use classes keep the same colours as the sidebar legend, so a result
 * drawn here reads the same as the layers already on the map. A second palette
 * for the same four classes would be worse than an imperfect shared one.
 */
/*
 * A server's refusal, in words.
 *
 * `r.json()` on a 500 whose body is the plain text "Internal Server Error"
 * throws `Unexpected token 'I'`, and that is what the operator used to be
 * shown: a parser complaining, rather than the fact that a machine rejected
 * the job and which machine it was. Read the body once, as text, and treat
 * JSON as the lucky case.
 */
async function serverRefusal(r, what) {
    let body = "";
    try { body = (await r.text()).trim(); } catch { /* nothing readable */ }
    let detail = "";
    try { detail = JSON.parse(body)?.detail || ""; } catch { /* not JSON */ }
    // A short plain-text body is worth showing; an HTML error page is not.
    if (!detail && body && body.length <= 200 && !body.startsWith("<")) detail = body;
    const tail = detail ? ` - ${detail}` : "";
    if (r.status >= 500) {
        return `The machine running the models could not ${what} `
             + `(HTTP ${r.status}${tail}). Pick a different machine from the AI `
             + `menu at the top, or check that machine's log.`;
    }
    return `Could not ${what} (HTTP ${r.status}${tail}).`;
}

const LAYER_COLOURS = {
    /*
     * Taken from the shared palette so a result drawn here matches the layer
     * rail exactly. This table used to hold its own values, and roads were
     * cyan here while the same roads were pale slate in the rail - two
     * colours for one thing, on one screen.
     */
    buildings: C.buildings,
    // 3D city model: what its detectors stream in while the run finds them.
    trees: "#4f8a3c",
    vehicles: "#5b7fa8",
    green_cover: "#6aa84f",
    open_plots: "#c9a56a",
    roads: C.roads,
    road_centrelines: C.road_centrelines,
    water: C.waterbodies,
    waterbodies: C.waterbodies,
    waterlog: C.waterlog,
    encroachment: C.encroachment,
    road_damage: C.road_damage,
    pothole_depth: C.pothole_depth,
    open: C.openareas,
    openareas: C.openareas,
    /*
     * Floor-change verdicts. These are a result class, not a thing on the
     * ground, so they take the four hues the land-use palette above leaves
     * free rather than borrowing one and meaning something else by it.
     *
     * Rose and violet are the two findings worth walking out to; green says
     * the 2022 height agrees with what the survey recorded; grey says the
     * record or the measurement is missing, which is not a finding at all.
     * Rose against green is the one pairing deuteranopia flattens, so they
     * are also far apart in lightness (L 55 against 78) - distinguishable
     * without hue, and the panel prints the count beside each swatch anyway.
     */
    "vertical-growth": "#F43F5E",
    "possible-removal": "#A855F7",
    consistent: "#4ADE80",
    unassessed: "#94A3B8",
    // Building change add-on: a building the 2022 drone run found and neither
    // satellite date did, so no change was assessed for it. Grey, like every
    // "not a finding" class.
    not_assessed: "#94A3B8",
};

/*
 * What a result layer is called in the legend, where the layer's own name is
 * a key rather than English. Only the names that need it appear here; anything
 * missing falls back to the name the server sent, which is right for
 * "buildings" and "roads" and wrong for "vertical-growth".
 *
 * The one-line note matters more than usual for the floor-change classes: a
 * swatch tells you which polygons are which, but not that "consistent" means
 * the 2022 measurement agreed with the record rather than that the building
 * was unchanged - and those are different claims.
 */
const LAYER_LABELS = {
    "vertical-growth": "Vertical growth",
    "possible-removal": "Possible removal",
    consistent: "Consistent",
    unassessed: "Unassessed",
    not_assessed: "Not assessed (seen on the 2022 drone survey only)",
    road_centrelines: "Road centrelines",
};

const LAYER_NOTES = {
    "vertical-growth": "above its 2017 class",
    "possible-removal": "far below, or not found",
    consistent: "agrees with the record",
    unassessed: "not enough to judge",
};

/*
 * How the road model's output is drawn.
 *
 * The model returns a probability per pixel. Left alone that thresholds into
 * a blobby mask with sawtooth edges, and every one of the three older modes
 * below works on that mask - they smooth whatever shape the model drew,
 * including the places where it drew a field.
 *
 * Neat is different in kind and is the default. It is the road package's own
 * third stage (render_roads.py): the network is noded, cleaned and cut into
 * roads at their junctions, each road is given one measured width, and the
 * surface is rebuilt by buffering those centrelines - flat ends, with each
 * junction filled by the straight-sided polygon spanned by the roads meeting
 * there. Nothing is drawn that is not a road's width either side of a
 * measured centreline, which is what removes the wedges and blobs the mask
 * modes produce.
 *
 * On the older modes, scored against the labels the model was tested on,
 * smooth gave up almost nothing against the raw mask (F1 0.786 against 0.790)
 * and corridor measured 0.783. All four return centrelines.
 */
const ROAD_REG = [
    { id: "neat", label: "Version 1 — neat, drawn from the measured network",
      note: "one width per road, flat ends, straight-sided junctions" },
    { id: "neat_junctions", label: "Version 2 — neat + junction clean-up",
      note: "main roads drawn straight through junctions, side roads run on to meet them" },
    { id: "smooth", label: "Smooth — follow the road edge",
      note: "regularizes the mask; keeps true width at junctions and laybys" },
    { id: "corridor", label: "Corridor — centreline + width",
      note: "most uniform shapes; slightly less faithful where width varies" },
    { id: "none", label: "Raw — no regularization",
      note: "the mask as the model drew it, stair-steps and all" },
];

// "neat_junctions" is the neat render plus the road package's junction step,
// which the server runs only when asked (junctions: true).
const roadParams = (id) => ({
    reg_mode: id === "neat_junctions" ? "neat" : id,
    regularize: id !== "none",
    junctions: id === "neat_junctions",
});

const QUALITY = [
    { id: "fast", label: "Fast — single pass",
      note: "about 4x quicker; a few less buildings",
      scales: [0.125], votes: 1 },
    { id: "best", label: "Best — four resolutions, agreement filter",
      note: "finds slightly more, takes about 4x as long",
      scales: [0.08, 0.10, 0.125, 0.15], votes: 2 },
];

/*
 * How building outlines are drawn. "standard" sends nothing and leaves the
 * server's default: the detector alone on drone imagery (since 22 Dec), the
 * pairing on satellite. "v3" asks for the pairing on drone too - a segmenter
 * draws each roof and the detector decides which are buildings - the path
 * drone runs used from 19 to 22 Dec. No model names: the platform does not
 * show them.
 */
// The choices depend on the imagery the run will read: drone and satellite
// each have their own default and their own alternative. "standard" always
// sends nothing, so the server's default for that imagery is unchanged.
const METHODS_BY_KIND = {
    drone: [
        { id: "standard", label: "Standard — single detector",
          note: "the default for drone imagery" },
        { id: "v3", label: "Version 3 — paired segmenter",
          note: "separates touching roofs better; slower" },
        { id: "v4", label: "Version 4 — trained on this city",
          note: "fine-tuned on Ongole drone imagery: finds more buildings (recall 0.82 against 0.72), rejects trees, and never draws two outlines over each other. Measured on 3,594 buildings the model had never seen. Slower than Standard." },
    ],
    satellite: [
        { id: "standard", label: "Standard — paired segmenter",
          note: "the default for satellite imagery" },
        { id: "v2", label: "v2 — seamless single detector",
          note: "one blended map per area, no segmenter: far fewer false buildings and closer outlines, measured on hand-drawn 2017 and 2026 labels" },
    ],
};
// [west, south, east, north] of the drawn area, and whether an image's
// footprint meets it. A box test is enough to catch the real mistake: an
// image left selected from an earlier run, kilometres from the new area.
const aoiBox = (features) => {
    const xs = [], ys = [];
    const walk = (c) => {
        if (typeof c?.[0] === "number") { xs.push(c[0]); ys.push(c[1]); return; }
        for (const x of c || []) walk(x);
    };
    for (const f of features || []) walk(f?.geometry?.coordinates);
    return xs.length ? [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)] : null;
};
const imageMeets = (im, features) => {
    const a = aoiBox(features), b = im?.bounds;
    if (!a || !Array.isArray(b) || b.length !== 4) return true;
    return a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3];
};
// The 3D city model finds its buildings with the same delineation, so it
// takes the same method choice. Its default is Version 3 on drone imagery;
// "standard" there asks for the single detector explicitly.
const methodParams = (task, method) =>
    (task === "scene3d"
        ? (method === "v2" ? { sat_detector: "v2" }
            : method === "v4" ? { drone_detector: "v4" }
                : method === "v3" ? { hisup_only: false } : { hisup_only: true })
        : task !== "hisup" ? {}
            : method === "v3" ? { hisup_only: false }
                : method === "v4" ? { drone_detector: "v4" }
                    : method === "v2" ? { sat_detector: "v2" } : {});
const methodSuffix = (task, method) =>
    (task !== "hisup" && task !== "scene3d" ? ""
        : method === "v3" ? " (version 3)"
            : method === "v4" ? " (version 4)"
                : method === "v2" ? " (v2)" : "");

// How long a building shows its raw outline before the regularized one
// replaces it. Long enough to see the shape snap square, short enough that a
// busy window does not look stalled.
const SETTLE_MS = 700;

// A colour per building rather than per class: the point of this model is that
// these are separate buildings, and adjacent houses sharing a wall are only
// obviously separate when they are different colours. Hue is spread by the
// golden angle so neighbours drawn one after another never come out alike.
let hueCursor = Math.random() * 360;
/*
 * Road change in two colours: road gained and road lost.
 *
 * Each verdict - new, extended, widened, removed - and its centreline used
 * to take the next colour off the rotating ring, so a single street came out
 * as a rainbow of 25 m pieces and the colour said nothing. What a reader asks
 * of a road change map is whether there is more road or less, so that is
 * what the colour says; the verdict itself is in each piece's attributes.
 */
const ROAD_GAIN = "#22C55E";
const ROAD_LOSS = "#EF4444";
function roadChangeColour(layer) {
    if (!/road/.test(layer)) return null;
    if (/(demolish|removed|lost|gone|closed)/.test(layer)) return ROAD_LOSS;
    if (/(new|extend|widen|added)/.test(layer)) return ROAD_GAIN;
    return null;
}

function nextColour() {
    hueCursor = (hueCursor + 137.508) % 360;
    return `hsl(${hueCursor.toFixed(0)}, 70%, 58%)`;
}

/*
 * Storey count is a magnitude, not an identity, so it gets a single-hue
 * sequential ramp running light -> dark: taller reads darker, and the order is
 * legible without reading the legend. The multi-hue blue/green/amber/red map
 * the DSM suite shipped is the classic rainbow mistake — it encodes "more" as
 * a hue change, which carries no inherent order and breaks under colour
 * blindness.
 *
 * Six steps of the app's own signal hue (5 degrees of hue spread), checked for
 * monotone lightness, >= 0.06 adjacent lightness gaps, and contrast against
 * the dark surface. Adjacent steps in any sequential ramp are close by
 * construction, so colour alone never has to carry the exact value: the legend
 * is always drawn and clicking a building gives the number.
 */
/*
 * What gets written on the roof: the height, and the storey count under it.
 *
 * Two short lines rather than one long one, because a roof is roughly square
 * and a single "6.1 m · G+1" is wide enough to overflow a small house and be
 * dropped by collision detection — so the buildings that most need the label
 * would be the ones that lose it.
 */
function heightLabel(p) {
    if (p?.height_m == null) return undefined;
    const f = p.floors == null ? null : (p.floors === 1 ? "G" : `G+${p.floors - 1}`);
    // On a surface that reports storeys, the metre figure is not the headline.
    // The 2017 nDSM takes twelve values, all multiples of 3.4 m, so "10.2 m"
    // is a storey count wearing a decimal point; and the 2026 nDSM has no
    // ground model to check its metres against. Both are read as floors, so
    // the roof says the floors. Which surface answered is in the popup.
    if (p.height_report_as === "floors") {
        const st = p.storeys ?? p.floors;
        // One line, not two: "3 fl" above "G+2" is the same fact twice, and a
        // single short line is what survives collision detection on a small
        // roof. G+N is the form the rest of the platform already uses.
        if (st != null) return st === 1 ? "G" : `G+${st - 1}`;
    }
    const h = `${Number(p.height_m).toFixed(1)} m`;
    return f ? `${h}\n${f}` : h;
}

/*
 * Heights are a drone product.
 *
 * The DSM and DTM are the Ongole 2022 drone survey: one flight, one epoch,
 * covering the flight's own footprint. Satellite imagery is 2017 and 2026 and
 * covers more ground, so measuring a satellite footprint against that surface
 * gives the wrong epoch where the flight reached and nothing where it did
 * not. The server mirrors this rule per job; the same test is spelled out
 * here so the first windows of a run are not measured before the first
 * status comes back. Kept as one function because the server's own rule is
 * also "kind starts with sat" (buildings.variant_for).
 */
const isSatellite = (kind) => String(kind || "").trim().toLowerCase().startsWith("sat");
/*
 * Shown only when the server says no elevation survey matches the chosen
 * imagery, and only if it gives no reason of its own.
 *
 * It used to be a rule rather than a fallback: the panel decided locally that
 * satellite imagery could never be measured, because at the time one survey
 * existed - the 2022 drone flight - and measuring a 2017 or 2026 satellite
 * footprint against it would have returned a height from the wrong decade,
 * and nothing at all outside the flight. The host now serves a 2017 and a
 * 2026 satellite nDSM as well, so the rule was refusing heights the data
 * supports. Which survey fits which picture is now one question asked of the
 * server (/height/epoch-for), not two rules drifting apart.
 */
const NO_MATCHING_SURFACE =
    "no elevation survey on this host matches the date and sensor of the "
    + "chosen imagery";

const FLOOR_COLOURS = ["#CCFBF1", "#7FE8DA", "#2DD4BF", "#14B8A6", "#0D9488", "#0B6B63"];
const UNMEASURED = "#64748B";          // --text-mute: present, but no height
const FLOOR_LABELS = ["1 (G)", "2 (G+1)", "3 (G+2)", "4 (G+3)", "5 (G+4)", "6+"];

const FLOOR_PAINT = [
    "match", ["get", "floorBin"],
    1, FLOOR_COLOURS[0], 2, FLOOR_COLOURS[1], 3, FLOOR_COLOURS[2],
    4, FLOOR_COLOURS[3], 5, FLOOR_COLOURS[4], 6, FLOOR_COLOURS[5],
    UNMEASURED,
];

function fmt(s) {
    if (s == null) return "—";
    if (s < 60) return `${Math.round(s)}s`;
    return `${Math.floor(s / 60)}m ${String(Math.round(s % 60)).padStart(2, "0")}s`;
}

const ring = (coords) => ({ type: "Polygon", coordinates: [coords] });

/* How a surface's heights are to be reported, from /height/epoch-for. Shared by
   a live run and a replay, so the two label a roof the same way. */
function heightReportOf(he) {
    if (!he?.epoch) return null;
    return {
        height_report_as: he.report_as || "metres",
        ...(he.quantised_step_m != null ? { height_step_m: he.quantised_step_m } : {}),
        height_basis: he.quantised_step_m != null
            ? `synthesised from a storey count at ${he.quantised_step_m} m per floor, so it is a floor count and not a measurement`
            : he.kind === "ndsm"
                ? "a genuinely measured surface, normalised to height above ground - so the metre figure is real, but there is no separate ground model to check it against"
                : "measured against the surveyed ground model",
    };
}

/*
 * The department's own field names, in the order DATAMODEL.xlsx issues them,
 * followed by the road layer's. An export puts these first so the file opens
 * with the columns an evaluator is looking for on the left, in the order they
 * appear on the spec sheet, instead of wherever JSON key order left them.
 *
 * Kept in step with gpu-server/app/datamodel.py by hand, because the webapp
 * cannot import it. Order only - an unlisted field is still exported.
 */
const DEPT_FIELD_ORDER = [
    // Buildings
    "ZONE_ID", "SUB_ZON_ID", "BLD_ID", "PCL_ID", "LU_CODE", "LUSE_DET",
    "WARD_ID", "WARD_NO", "ROAD_ID", "ROAD_CODE", "ROAD_NAME", "LOCALITY",
    "LOC_CODE", "BUILD_NAME", "OLD_H_NO", "TFLOR", "REMARKS", "ULB_CODE",
    "TIME_ST",
    // Road network (ROAD_CODE, LOCALITY, LOC_CODE, REMARKS, ULB_CODE and
    // TIME_ST are shared with the buildings model and are already above)
    "RD_ID", "WRD_ID", "RD_NAME", "RD_TYPE", "RD_LEN", "MTD_BY", "CON_MAT",
    "CW_WD", "ROW_WD", "FPAT_STAT", "MDN_STAT",
];

/*
 * Keys this panel adds for drawing and nothing else. They describe the
 * overlay, not the feature, so they are stripped on the way out - `colour` in
 * a handover file reads as an attribute of the building.
 */
const RENDER_KEYS = new Set(["colour", "stage", "t", "id", "floorBin",
                             "hlabel", "_reg"]);

/** One feature's attributes, ordered for a reader, render keys removed. */
function exportProps(p, i) {
    const out = { feature_id: i + 1 };
    if (p.layer) out.layer = p.layer;
    for (const k of DEPT_FIELD_ORDER) {
        if (p[k] !== undefined && p[k] !== null) out[k] = p[k];
    }
    for (const [k, v] of Object.entries(p)) {
        if (RENDER_KEYS.has(k) || k in out) continue;
        out[k] = v;
    }
    return out;
}

/*
 * Save a blob to the user's downloads.
 *
 * The anchor goes into the document and the object URL is revoked on a timer.
 * Both matter: Firefox ignores a click on a detached anchor, and revoking the
 * URL in the same tick as the click cancels the download that click started.
 * The old inline version did neither, which is the other half of why the
 * export button appeared to do nothing.
 */
function download(blob, filename) {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = filename;
    a.style.display = "none";
    document.body.appendChild(a);
    a.click();
    setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 5000);
}

/**
 * What to call the class key above a finished raster result.
 *
 * Taken from the task the server named rather than from a ternary here: with
 * four raster models the old `=== "waterchange" ? ... : "Land cover"` labelled
 * both building and vegetation change as "Land cover". The "(2 epochs)" suffix
 * belongs on the model picker, where it tells you what to supply; over a
 * result it is just noise.
 */
function legendTitle(tasks, id) {
    const label = tasks.find((t) => t.id === id)?.label;
    if (!label) return id === "landcover" ? "Land cover" : "Result";
    return label.replace(/\s*\(2 epochs\)\s*$/, "");
}

/*
 * The area-level height-change finding, for the two-epoch building pass.
 *
 * Until this existed the whole block was computed and then thrown away: the
 * server put it in the job stats and nothing in the webapp or the report ever
 * read it, so a run that refused to measure looked identical to a run that
 * measured and found nothing. Both showed no height rows and said nothing.
 *
 * The counts are deliberately NOT shown on their own. "70 buildings grew" is
 * not a finding without the spread of the pair that produced it - a run whose
 * unchanged buildings scatter by 3 m supports a far weaker claim than one that
 * scatters by 0.3 m, and the difference is invisible in the headline. So the
 * calibration line sits directly under the counts, not behind a disclosure.
 */
// How the two dates of a change run were lined up. Quiet when it went well;
// a warning when the images disagree too much to call anything new or gone.
function RegistrationNote({ reg }) {
    if (!reg || !reg.state) return null;
    const warn = reg.state === "poor" || reg.state === "unmeasured";
    const bits = [];
    if (reg.state === "good") {
        bits.push("Dates aligned automatically");
        if (reg.residual_m != null) bits.push(`leftover ${reg.residual_m} m`);
        if (reg.twins_merged) bits.push(`${reg.twins_merged} shifted buildings kept as unchanged`);
    }
    return (
        <p className="text-[10px]"
           style={{ color: warn ? "var(--warn, #F59E0B)" : "var(--text-mute)" }}>
            {warn ? reg.note : bits.join(" · ")}
        </p>
    );
}

function HeightChangeBlock({ hc }) {
    if (!hc || hc.state === "off") return null;

    // Anything that is not a measured result is a reason, and the reason is
    // the useful thing: "the drone surface is 3 m" tells you what to do next,
    // an empty panel does not.
    if (hc.state !== "ok") {
        return (
            <p className="text-[10px]" style={{ color: "var(--text-dim)" }}>
                <Ruler size={10} className="mr-1 inline" />
                No height change: {hc.detail || hc.state}
            </p>
        );
    }

    const v = hc.verdicts || {};
    const cal = hc.calibration || {};
    const grew = v["vertical-growth"] || 0;
    const shrank = v["vertical-reduction"] || 0;
    // Shorter on the later date with the walls still standing: shown, but
    // not as a finding - a blurred surface reads tall roofs short.
    const shrankUnc = v["reduction-unconfirmed"] || 0;
    const same = v["height-consistent"] || 0;
    const empty = v["earlier-surface-empty"] || 0;

    return (
        <div className="space-y-1 border-t pt-2" style={{ borderColor: "var(--line)" }}>
            <div className="flex items-center justify-between text-[11px]">
                <span style={{ color: "var(--text-primary)" }}>
                    <Ruler size={10} className="mr-1 inline" />
                    Height change
                </span>
                {hc.growth_rate_pct != null && (
                    <span className="mono" style={{ color: "var(--text-primary)" }}>
                        {hc.growth_rate_pct}% grew
                    </span>
                )}
            </div>

            <div className="text-[10px]" style={{ color: "var(--text-dim)" }}>
                <span className="mono">{grew}</span> taller
                {" · "}<span className="mono">{same}</span> unchanged
                {shrank > 0 && <>{" · "}<span className="mono">{shrank}</span> shorter</>}
                {shrankUnc > 0 && <>{" · "}<span className="mono">{shrankUnc}</span> read shorter (unconfirmed)</>}
                {" "}of <span className="mono">{hc.assessed ?? 0}</span> assessed
            </div>

            {(hc.median_growth_m != null || hc.floors_added_est) && (
                <div className="text-[10px]" style={{ color: "var(--text-dim)" }}>
                    {hc.median_growth_m != null && (
                        <>median growth <span className="mono">
                            {hc.median_growth_m > 0 ? "+" : ""}{hc.median_growth_m}</span> m</>
                    )}
                    {hc.floors_added_est ? (
                        <>{hc.median_growth_m != null ? " · " : ""}
                        about <span className="mono">{hc.floors_added_est}</span> floors added</>
                    ) : null}
                </div>
            )}

            {empty > 0 && (
                <div className="text-[10px]" style={{ color: "var(--text-dim)" }}>
                    <span className="mono">{empty}</span> had no earlier surface to compare
                </div>
            )}

            {/* The number that says how much the counts above are worth. */}
            {cal.state && (
                <p className="text-[10px]" style={{ color: "var(--text-mute)" }}>
                    {cal.state === "calibrated" ? (
                        <>Offset <span className="mono">
                            {cal.offset_m > 0 ? "+" : ""}{cal.offset_m}</span> m removed,
                        spread <span className="mono">{cal.spread_m ?? "?"}</span> m,
                        flagged past <span className="mono">{cal.bar_m}</span> m,
                        from <span className="mono">{cal.n_persistent}</span> unchanged buildings.</>
                    ) : cal.state === "degenerate" ? (
                        /* Not "uncalibrated" - the run had plenty of unchanged
                           buildings. They all tied, which is a different
                           problem and a worse one, because it looks like
                           agreement. */
                        <>No noise floor: {cal.note}</>
                    ) : (
                        <>Uncalibrated: {cal.note}</>
                    )}
                </p>
            )}

            {hc.quantised_epochs && (
                <p className="text-[10px]" style={{ color: "var(--warn, #F59E0B)" }}>
                    Floor counts differenced, not heights — {Object.entries(hc.quantised_epochs)
                        .map(([k, m]) => `${k} only takes values ${m} m apart`).join("; ")}.
                </p>
            )}
        </div>
    );
}

export default function AreaModelPanel({ map, aoiFeatures }) {
    const [tasks, setTasks] = useState([]);
    const [task, setTask] = useState("hisup");
    // The model whose result is on the map - a replay can differ from the picker.
    const [shownTask, setShownTask] = useState(null);
    // Both road checkpoints take the same parameters and show the same
    // controls, so ask "is this a road task" once rather than naming the
    // versions in every branch - that is how a v3 ends up with no controls.
    const isRoad = task === "roadnet" || task === "roadnet_v2";
    const isLand = task === "landcover";
    // Which tasks compare two dates is the server's answer, not ours: every
    // one of them declares needs:["imagery_id","imagery_id_b"] in AREA_TASKS.
    // Asking the task list means a change model added later gets its second
    // epoch picker for free. Naming one task here is what left building and
    // vegetation change with no way to pick a second date at all, while the
    // server refused every run they could submit.
    const isTwoEpoch = (tasks.find((t) => t.id === task)?.needs || [])
        .includes("imagery_id_b");
    /*
     * A task that declares `epochs` compares floor RECORDS rather than
     * pictures, so it gets its own pair of pickers instead of the imagery
     * one - running it on a raster would be meaningless.
     *
     * This used to render the list read-only, captioned "these are the only
     * two floor records that exist". That was true of a host holding one
     * elevation survey. It now serves three, and the server builds this list
     * from the ones it is actually serving (`epochs_from: "height"`), so the
     * pair is a real choice: 2017 survey against any surface, or any surface
     * against any other.
     */
    /*
     * A task that needs a satellite DATE rather than a stored epoch.
     *
     * Water quality reads Sentinel-2, which passes over every few days, so
     * the choice is one of a handful of real dates and not a calendar. The
     * list is fetched from the server for the drawn area; offering a free
     * calendar would let an operator pick a day with no pass, and get an
     * empty raster with nothing on screen to explain it.
     */
    const wantsDate = (tasks.find((t) => t.id === task)?.picks || [])
        .includes("date");
    const taskAvailable = tasks.find((t) => t.id === task)?.available !== false;
    const taskWhyNot = tasks.find((t) => t.id === task)?.unavailable_why || "";
    const taskEpochs = tasks.find((t) => t.id === task)?.epochs || null;
    const wantsEpochPick = (tasks.find((t) => t.id === task)?.picks || [])
        .includes("epoch_a");
    const fixedEpochs = taskEpochs && !wantsEpochPick ? taskEpochs : null;
    // Only an elevation survey can supply the LATER number: the municipal
    // survey is a single 2017 record, so it can only ever be the earlier one.
    // Memoized because the default-picking effect below depends on it: a
    // fresh array every render would re-run that effect on every render.
    const epochsB = useMemo(
        () => (taskEpochs || []).filter((e) => e.id !== "survey_2017"),
        // eslint-disable-next-line react-hooks/exhaustive-deps
        [(taskEpochs || []).map((e) => e.id).join(",")]);
    // These draw their result as a class raster rather than vectors.
    //
    // The server says which, in `kind`. It used to be read as "land cover, or
    // anything comparing two dates", which held only while every change
    // product happened to publish a raster. Road change compares two dates
    // and publishes centrelines, so that rule would have drawn nothing at all
    // for it and reported no error - the same way land cover once drew
    // nothing because the default ran the other way.
    //
    // The fallback keeps the old rule for a server too old to report kind.
    const taskKind = tasks.find((t) => t.id === task)?.kind || "";
    const isRasterTask = taskKind ? taskKind === "raster" : (isLand || isTwoEpoch);
    const [lcLegend, setLcLegend] = useState(null);   // rows, with this run's shares
    // Which task actually produced the rows above. The heading has to come
    // from this and not from the select, or switching the model re-labels a
    // finished result as something it is not — land-cover shares appearing
    // under a "Water change" heading, which is worse than showing nothing.
    const [lcTask, setLcTask] = useState(null);
    // Whether a class/change raster is on the map. Kept apart from the legend
    // on purpose: the overlay can be drawn and readable while its key is
    // still in flight or has failed, and losing the opacity slider in that
    // case leaves an overlay that cannot be turned down to see underneath.
    const [lcShown, setLcShown] = useState(false);
    const [imagery, setImagery] = useState([]);      // rasters the server can run on
    const [imageryId, setImageryId] = useState("");  // "" = let the server pick
    const [imageryIdB, setImageryIdB] = useState(""); // two-epoch tasks: the later epoch
    const [imageryAdded, setImageryAdded] = useState(0);
    // Which kind of imagery the run will read: the chosen image, or on Auto
    // the finest one over the drawn area - the server's own rule.
    const runKind = useMemo(() => {
        const im = imageryId ? imagery.find((x) => x.id === imageryId)
            : [...imagery].filter((x) => imageMeets(x, aoiFeatures))
                .sort((a, b) => (a.gsd_m ?? 9e9) - (b.gsd_m ?? 9e9))[0];
        return String(im?.kind || "drone").toLowerCase().startsWith("sat") ? "satellite" : "drone";
    }, [imageryId, imagery, aoiFeatures]);
    const METHODS = METHODS_BY_KIND[runKind];
    // A new area that the selected image does not cover goes back to Auto,
    // rather than keeping a choice made for somewhere else.
    useEffect(() => {
        if (!imageryId) return;
        const im = imagery.find((x) => x.id === imageryId);
        if (im && !imageMeets(im, aoiFeatures)) setImageryId("");
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [aoiFeatures]);
    // Floor change: which two floor records to compare. Defaulted to the
    // original pair in an effect below, once the task list says which
    // elevation surveys this host actually serves.
    const [epochA, setEpochA] = useState("survey_2017");
    const [epochB, setEpochB] = useState("");

    /*
     * Default the later record to the drone flight, which is the surface
     * this model's thresholds were calibrated against - so opening the panel
     * and pressing Run reproduces the model exactly as it was before the
     * pick existed. Falls back to the most recent surface the host serves if
     * the drone one is not among them.
     */
    useEffect(() => {
        if (!epochsB.length) return;
        if (epochsB.some((e) => e.id === epochB)) return;
        const drone = epochsB.find((e) => e.platform === "drone");
        const latest = epochsB.reduce((a, b) =>
            (Number(b.year) || 0) > (Number(a.year) || 0) ? b : a);
        setEpochB((drone || latest).id);
    }, [epochsB, epochB]);

    // `scales` are TARGET ground sample distances in metres, not multipliers,
    // so a preset tuned for the 3 cm drone ortho asks the model to work at
    // 0.08-0.15 m. On a raster coarser than that it is an upsample, which
    // invents no detail and blurs the edges the model keys on. Measured on one
    // AOI, back when a single drone checkpoint read everything: 30 buildings
    // on the 0.03 m drone ortho, 0 on the 0.28 m satellite, same preset and
    // same card - and it reported "nothing was found in that area", which
    // reads as a broken model rather than the wrong input.
    //
    // Satellite imagery no longer goes down that path: it has its own
    // checkpoint, run at its own 0.30 m, so the warning is suppressed for it
    // in coarseForHisup below. This is now only about a coarse DRONE raster.
    // Auto ("") picks the finest raster, so it is never the coarse case.
    const [job, setJob] = useState(null);
    const [count, setCount] = useState(0);
    const [done, setDone] = useState(false);
    // The last dozen finished runs, so one click puts a result back on the
    // map. Seeded from localStorage on mount; a run that scrolled away was
    // otherwise unreachable even though the server still held it.
    const [recent, setRecent] = useState(() => listRuns());
    const [replaying, setReplaying] = useState(null);
    const [opacity, setOpacity] = useState(0.55);
    const [err, setErr] = useState("");
    const [handoff, setHandoff] = useState(null);
    const [heights, setHeights] = useState(null);     // running roll-up, or null
    const [heightNote, setHeightNote] = useState(""); // why there are no heights
    const [byFloors, setByFloors] = useState(false);  // colour by storeys, not identity
    // A run reopened from Recent runs or the rail is drawn in its own colours;
    // storey colouring waits for the tick box. A live run still switches to it
    // once its heights arrive.
    const replayedRef = useRef(false);
    // Recent runs filters.
    const [rq, setRq] = useState({ text: "", model: "", when: "", status: "" });
    const runCat = (r) => runLabel(r).split(" · ")[0];
    const recentModels = useMemo(() => [...new Set(recent.map(runCat))].sort(), [recent]);   // eslint-disable-line react-hooks/exhaustive-deps
    const recentShown = useMemo(() => recent.filter((r) => {
        const st = r.status || (r.count != null ? "done" : "running");
        if (rq.model && runCat(r) !== rq.model) return false;
        if (rq.status && st !== rq.status) return false;
        if (rq.when && !runWhen(r).toLowerCase().includes(rq.when.toLowerCase())) return false;
        if (rq.text) {
            const hay = `${runLabel(r)} ${r.taskLabel || ""} ${r.imageryName || ""} ${r.jobId} ${st}`.toLowerCase();
            if (!rq.text.toLowerCase().split(/\s+/).every((w) => hay.includes(w))) return false;
        }
        return true;
    }), [recent, rq]);   // eslint-disable-line react-hooks/exhaustive-deps
    const [labels, setLabels] = useState(true);       // height written on each roof
    const [quality, setQuality] = useState("fast");
    const [method, setMethod] = useState("standard");
    // A method belongs to one kind of imagery: switching from drone to
    // satellite (or back) returns to that kind's default.
    useEffect(() => {
        if (!METHODS.some((m) => m.id === method)) setMethod("standard");
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [runKind]);
    // The 3D city model opens on Version 3 for drone imagery: the paired
    // segmenter separates the touching roofs its models are fitted to.
    useEffect(() => {
        if (task === "scene3d") setMethod(runKind === "drone" ? "v3" : "standard");
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [task, runKind]);
    const [roadReg, setRoadReg] = useState("neat");

    // See the note by imageryId. Bound to the preset's own coarsest target so
    // it stays true if the presets are ever retuned, rather than a second
    // threshold that could drift away from the one that decides the run.
    const coarseForHisup = useMemo(() => {
        if (task !== "hisup" || !imageryId) return null;
        const im = imagery.find((x) => x.id === imageryId);
        const gsd = Number(im?.gsd_m);
        if (!gsd) return null;
        /*
         * Not for satellite imagery any more.
         *
         * This warning compares the picked raster against the QUALITY
         * preset's scales, and its whole claim — "0.30 m would be upsampled
         * 2.4x, which blurs roof edges and usually finds nothing" — was true
         * when one checkpoint, fine-tuned on the 3 cm drone ortho, read
         * every image. It is not true now. A satellite raster is read by the
         * satellite checkpoint, which the server runs at its own native
         * 0.30 m and whose scales override whatever the preset sends
         * (buildings.VARIANTS, jobs._run_hisup). Nothing is upsampled, and
         * the run does not find nothing: measured on the same 0.1 km² AOI,
         * 32 buildings on the 2017 scene and 85 on 2026.
         *
         * Leaving it up told the operator the result they were about to get
         * was worthless, directly above a result that is not.
         */
        if (isSatellite(im?.kind)) return null;
        const scales = (QUALITY.find((x) => x.id === quality) || QUALITY[0]).scales;
        const coarsest = Math.max(...scales);
        if (gsd <= coarsest) return null;
        const finest = Math.min(...scales);
        return { gsd: gsd.toFixed(2), finest, coarsest,
                 factor: (gsd / finest).toFixed(1), trained: "0.03" };
    }, [task, imageryId, imagery, quality]);
    const [saving, setSaving] = useState(false);
    const [submitting, setSubmitting] = useState(false);

    const heightOkRef = useRef(false);
    /*
     * Whether this run's footprints may be measured at all.
     *
     * Separate from heightOkRef, which only says whether the DSM machine is
     * answering. The DSM and DTM are the Ongole 2022 DRONE survey — one
     * flight, one epoch, the flight's own footprint — so a 2017 or 2026
     * satellite footprint measured against it gets a height from the wrong
     * epoch inside the flight and nothing outside it. It reads as measured,
     * which is worse than blank. The server settles it per job (it knows its
     * imagery even when we let it choose) and the poll adopts that answer;
     * this is seeded from the picked imagery so the first windows, which
     * arrive before the first status, are not measured either.
     */
    const heightsApplyRef = useRef(true);
    // Which elevation survey this run measures against; see the run
    // handler. null means the server's own default, which is only safe
    // when the server also chose the imagery.
    const heightEpochRef = useRef(null);
    // How the chosen surface reports itself: "floors" or "metres", plus the
    // step and basis that explain it. Resolved once per run beside the epoch
    // and stamped onto every measured footprint, so the popup and the roof
    // label read the server's rule rather than each guessing from the year.
    const heightReportRef = useRef(null);
    // Same value as the ref, for the summary line to render from. The ref is
    // read inside callbacks that must not re-render; this is read in JSX.
    const [heightReport, setHeightReport] = useState(null);
    const measuringRef = useRef(0);                   // batches still in flight

    const featsRef = useRef([]);          // every feature drawn so far
    // Provisional sketches from the running job. Deliberately apart from
    // `featsRef`: see PREV_SRC above.
    const prevRef = useRef([]);
    // Which batch of previews is on screen. A change run reads the earlier
    // date, then the later one, then takes a second look at the earlier - the
    // same ground three times. Without this the three would pile up and the
    // map would show every building three times over, which is exactly the
    // misreading a preview must not create.
    const prevGroupRef = useRef(null);
    const pollRef = useRef(null);
    const submitRef = useRef(false);   // true between click and job id

    // The task the RUNNING job was started with, frozen at start rather than
    // following the select. The dropdown stays live while a job runs, so a
    // poll tick that read the current value would finish one model's job by
    // drawing another model's result.
    const taskRef = useRef(task);
    // The drawn area, reachable from the polling callback. Stored with each
    // finished run so replaying one puts the same outline back on the map,
    // not just its features floating with no context.
    const aoiRef = useRef(null);
    // Which tasks produce a class raster instead of vectors, as the server
    // declares it. A poll tick cannot read `tasks` without going stale, and a
    // hardcoded list here is what left the two new change models fetching an
    // empty feature collection and reporting a finished job with nothing on
    // the map, so keep the server's answer in a ref instead.
    const rasterIdsRef = useRef(new Set(["landcover", "waterchange"]));
    useEffect(() => {
        const ids = tasks.filter((t) => t.kind === "raster").map((t) => t.id);
        if (ids.length) rasterIdsRef.current = new Set(ids);
    }, [tasks]);
    // Mirrored into a ref because the poll tick that finishes a job runs
    // outside the render that knows this, and that is where a two-epoch
    // result decides whether an empty class raster should fall back to its
    // own polygons.
    const isTwoEpochRef = useRef(false);
    useEffect(() => { isTwoEpochRef.current = isTwoEpoch; }, [isTwoEpoch]);

    // The Sentinel-2 passes over the drawn area, newest first.
    const [dates, setDates] = useState(null);     // null = not asked yet
    const [date, setDate] = useState("");
    const [datesWhy, setDatesWhy] = useState("");
    useEffect(() => {
        // The prop is undefined before the map has handed one over, which
        // is the state this panel mounts in.
        const feats = Array.isArray(aoiFeatures) ? aoiFeatures : [];
        // Kept for the run record, so replaying a result can restore the
        // outline it was run inside.
        aoiRef.current = feats.length
            ? { type: "FeatureCollection", features: feats.map(
                  (f) => ({ type: "Feature", properties: {}, geometry: f.geometry })) }
            : null;
        if (!wantsDate || !feats.length) { setDates(null); return; }
        let dead = false;
        // The drawn area's own bounding box, in lon/lat, which is all the
        // catalogue search needs - a Sentinel pass either covers the box or
        // it does not, and sending the polygon would not change the answer.
        let x0 = 180, y0 = 90, x1 = -180, y1 = -90;
        for (const f of feats) {
            const rings = f.geometry.type === "MultiPolygon"
                ? f.geometry.coordinates.flat() : f.geometry.coordinates;
            for (const ring of rings) for (const [x, y] of ring) {
                if (x < x0) x0 = x; if (x > x1) x1 = x;
                if (y < y0) y0 = y; if (y > y1) y1 = y;
            }
        }
        if (!(x1 > x0 && y1 > y0)) return;
        const b = [x0.toFixed(5), y0.toFixed(5), x1.toFixed(5), y1.toFixed(5)];
        setDates(null); setDatesWhy("");
        (async () => {
            try {
                const r = await gpuOnlyFetch(
                    `/area/sentinel-dates?bbox=${b.join(",")}`);
                if (!r.ok) throw new Error(`the server answered ${r.status}`);
                const d = await r.json();
                if (dead) return;
                setDates(d.dates || []);
                setDatesWhy(d.why || "");
                // Default to the clearest recent pass rather than the newest:
                // the newest is as likely as not to be under cloud, and a
                // cloudy pass grades almost nothing.
                if (!date && (d.dates || []).length) {
                    const best = [...d.dates].sort(
                        (a, c) => (a.cloud ?? 100) - (c.cloud ?? 100))[0];
                    setDate(best.date);
                }
            } catch (e) {
                if (!dead) { setDates([]); setDatesWhy(String(e.message || e)); }
            }
        })();
        return () => { dead = true; };
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [wantsDate, task,
        // The box, not the array: a redraw that moves the area should
        // refetch, a re-render that does not should never.
        JSON.stringify((aoiFeatures || []).map((f) => f.geometry.coordinates))]);
    // Bumped on every run. A poll tick that belongs to an older run checks this
    // and stops, so stale results can never land in a newer run's layer.
    const runRef = useRef(0);
    const settleRef = useRef(null);
    const sinceRef = useRef(0);
    const inFlightRef = useRef(false);    // a poll is out; do not start another
    const lostRef = useRef(0);            // consecutive 404s for this job row
    const heardRef = useRef(0);           // when the machine last answered
    const gpu = useGpuStatus();

    // The shared Recent runs list: fetched when this page is (re)pointed at a
    // serving host and every 20 s after, so a run queued in another tab or on
    // another device shows up here - and any run still marked running is
    // checked, so its count is filled in whichever tab notices it finished.
    useEffect(() => {
        if (!gpu.ok) return undefined;
        let live = true;
        const tick = async () => {
            const rows = await refreshRunning(gpuBase(), await syncRuns(gpuBase()));
            if (live) setRecent(rows);
        };
        tick();
        const t = setInterval(tick, 20000);
        return () => { live = false; clearInterval(t); };
    }, [gpu.ok, gpu.base]);

    const hasAoi = Array.isArray(aoiFeatures) && aoiFeatures.length > 0;
    const running = job && (job.status === "queued" || job.status === "running");
    /*
     * Why the Run button cannot be pressed, in words, or "" when it can.
     *
     * Every disabled state used to be silent: the button simply greyed out
     * and the operator was left to work out which of four conditions it was.
     * The worst case was the machine going quiet, because the message that
     * explains it was only shown after a failed attempt - and no attempt is
     * possible while the button is disabled, so the explanation could never
     * be reached at all.
     *
     * The server being down is deliberately NOT in here: that case keeps the
     * button live, because pressing it is how the panel re-probes every
     * machine. See `start`.
     */
    const blocked = !hasAoi
        ? "Draw an area above first - the model runs inside it."
        : isTwoEpoch && (!imageryId || !imageryIdB)
            ? "This model compares two dates - pick both above."
            : !taskAvailable
                ? (taskWhyNot || "This model is not available on the machine serving right now.")
                : wantsDate && !date
                    ? (dates === null
                        ? "Looking for satellite passes over this area…"
                        : dates.length
                            ? "Pick a satellite date above."
                            : (datesWhy
                                || "No Sentinel-2 pass was found over this area in the last six months."))
                    : "";

    /* The drawn area as one geometry — the same union `start` submits to the
       server, so the block a report is addressed to is the block the model
       actually ran in. */
    const aoiGeometry = useMemo(() => {
        if (!Array.isArray(aoiFeatures) || !aoiFeatures.length) return null;
        if (aoiFeatures.length === 1) return aoiFeatures[0].geometry;
        return { type: "MultiPolygon", coordinates: aoiFeatures.map((f) => f.geometry.coordinates) };
    }, [aoiFeatures]);

    /*
     * While a job is in flight, tell the model API not to write the server
     * off over a slow reply. The tunnel is slowest exactly here - this job's
     * polling and its result tiles are what is loading it - and declaring it
     * offline would stop the polling this panel depends on.
     */
    useEffect(() => {
        if (!running) return undefined;
        return beginGpuWork();
    }, [running]);

    useEffect(() => {
        let gone = false;
        gpuOnlyFetch("/area/tasks")
            .then((r) => (r.ok ? r.json() : null))
            .then((d) => { if (!gone && d?.tasks?.length) setTasks(d.tasks); })
            .catch(() => { /* offline; the panel already says so */ });
        // Which raster to run on. Optional: an older server has no
        // /area/imagery, and the job still runs with the server's own choice.
        gpuOnlyFetch("/area/imagery")
            .then((r) => (r.ok ? r.json() : null))
            .then((d) => {
                if (gone || !d?.imagery?.length) return;
                // One row per id, first wins. A catalogue is keyed by id, so
                // a repeated id is a fault on the serving machine - but the
                // operator should not be reading "Ongole drone survey" three
                // times while someone works that out, and picking the second
                // copy must not mean something different from the first.
                const seen = new Set();
                setImagery(d.imagery.filter((im) => {
                    const k = im?.id;
                    if (!k || seen.has(k)) return false;
                    seen.add(k);
                    return true;
                }));
            })
            .catch(() => { /* leave the Auto entry alone */ });
        return () => { gone = true; };
    }, [gpu.ok, imageryAdded]);
    // An upload that has just been registered joins the imagery list.
    useEffect(() => {
        const h = () => setImageryAdded((n) => n + 1);
        window.addEventListener("urbanly:imagery-added", h);
        return () => window.removeEventListener("urbanly:imagery-added", h);
    }, []);

    // ── the layer ───────────────────────────────────────────────
    const push = useCallback(() => {
        if (!map) return;
        const data = { type: "FeatureCollection", features: featsRef.current };
        const src = getSourceSafe(map, SRC);
        if (src) { src.setData(data); return; }
        map.addSource(SRC, { type: "geojson", data });
        map.addLayer({
            id: FILL, type: "fill", source: SRC,
            // Polygons only. A mapbox FILL layer draws a LineString too - it
            // tessellates the vertices as if they were a ring - so a road
            // centreline came out as a filled wedge joining its two ends, in
            // the centrelines' own colour, over ground with no road on it.
            // It came and went with the zoom because a GeoJSON source
            // re-tiles and simplifies per zoom level, which made it look
            // like a drawing glitch rather than a layer drawing the wrong
            // geometry. The line layer below already guards the mirror image
            // of this, and the preview fill guards it too; this one was
            // missed.
            filter: ["==", ["geometry-type"], "Polygon"],
            paint: {
                "fill-color": byFloors ? FLOOR_PAINT : ["get", "colour"],
                "fill-opacity": opacity,
            },
        });
        map.addLayer({
            id: LINE, type: "line", source: SRC,
            // Outlines only. A mapbox line layer happily draws LineStrings as
            // well, so without this the road centrelines would be painted
            // twice - once solid here and once dashed below.
            filter: ["==", ["geometry-type"], "Polygon"],
            paint: {
                "line-color": byFloors ? FLOOR_PAINT : ["get", "colour"],
                // A building still showing the detector's outline is drawn
                // thicker, so the eye is drawn to what just happened.
                "line-width": ["case", ["==", ["get", "stage"], "raw"], 2.6, 1.2],
                "line-opacity": Math.min(1, opacity + 0.35),
            },
        });
        // Road centrelines are LineStrings in the same collection. They need
        // their own layer: the fill layer ignores them entirely, and in the
        // outline layer above they would be indistinguishable from a
        // carriageway edge, which is the one thing they must not look like.
        map.addLayer({
            id: CENTRE, type: "line", source: SRC,
            filter: ["==", ["geometry-type"], "LineString"],
            layout: { "line-cap": "round", "line-join": "round" },
            paint: {
                "line-color": LAYER_COLOURS.road_centrelines,
                "line-width": ["interpolate", ["linear"], ["zoom"], 14, 1.2, 18, 2.4],
                "line-dasharray": [2, 2],
                "line-opacity": Math.min(1, opacity + 0.35),
            },
        });
        map.addLayer({
            id: LABEL, type: "symbol", source: SRC,
            minzoom: LABEL_MINZOOM,
            // Only buildings that actually have a height. `hlabel` is built in
            // JS rather than with a number-formatting expression, which Mapbox
            // has no clean way to do to one decimal place.
            filter: ["has", "hlabel"],
            layout: {
                "text-field": ["get", "hlabel"],
                "text-size": 11,
                "text-font": ["DIN Offc Pro Medium", "Arial Unicode MS Bold"],
                "text-allow-overlap": false,
                "text-ignore-placement": false,
                // Centred on the roof, and never spilling outside it.
                "symbol-placement": "point",
                "text-max-width": 6,
                "visibility": labels ? "visible" : "none",
            },
            paint: {
                // White on a dark halo: the fills underneath run from pale to
                // deep teal, and imagery under that, so neither a light nor a
                // dark text colour alone stays readable across the ramp.
                "text-color": "#FFFFFF",
                "text-halo-color": "rgba(11,18,32,0.85)",
                "text-halo-width": 1.4,
            },
        });
    }, [map, opacity, byFloors, labels]);

    /*
     * These three run on every change to opacity, colouring or labels - which
     * includes before a run has added any layer at all.
     *
     * getLayer() is the guard rather than try/catch, because mapbox-gl does not
     * throw here: setPaintProperty on a missing layer is reported through the
     * map's own error event, so a catch block never sees it and the console
     * fills with "layer does not exist" on every render.
     */
    const hasLayers = useCallback(
        () => !!map && !!hasLayer(map, FILL) && !!hasLayer(map, LINE), [map]);

    useEffect(() => {
        if (!hasLayers()) return;
        map.setPaintProperty(FILL, "fill-opacity", opacity);
        map.setPaintProperty(LINE, "line-opacity", Math.min(1, opacity + 0.35));
        if (hasLayer(map, CENTRE)) {
            map.setPaintProperty(CENTRE, "line-opacity", Math.min(1, opacity + 0.35));
        }
    }, [map, opacity, hasLayers]);

    // The preview follows the same slider, kept below the result so the two
    // never read as one layer. Its own effect because it exists at times the
    // result layers do not - which is the whole point of it.
    useEffect(() => {
        if (!map || !hasLayer(map, PREV_FILL)) return;
        map.setPaintProperty(PREV_FILL, "fill-opacity", opacity * 0.45);
        if (hasLayer(map, PREV_LINE)) {
            map.setPaintProperty(PREV_LINE, "line-opacity",
                                 Math.min(1, opacity * 0.6 + 0.25));
        }
    }, [map, opacity]);

    // Switching between "a colour per building" and "colour by storeys" repaints
    // the existing layer rather than rebuilding it, so the map does not flicker.
    useEffect(() => {
        if (!hasLayers()) return;
        const paint = byFloors ? FLOOR_PAINT : ["get", "colour"];
        map.setPaintProperty(FILL, "fill-color", paint);
        map.setPaintProperty(LINE, "line-color", paint);
    }, [map, byFloors, hasLayers]);

    useEffect(() => {
        if (!map || !hasLayer(map, LABEL)) return;
        map.setLayoutProperty(LABEL, "visibility", labels ? "visible" : "none");
    }, [map, labels]);

    /*
     * Click a building for its exact numbers. A sequential ramp puts adjacent
     * storey classes close together by design, so this — not the colour — is
     * where a reader gets the value. `quality` is shown whenever it is not
     * "good", because a height nobody flagged and a height the server does not
     * trust must not look alike on the map.
     */
    useEffect(() => {
        // Bound whenever there is anything worth reading on a click: a
        // measured height, or the municipal record the feature carries. The
        // second is new — a building that is in the ULB's books should say so
        // when you click it, not only in the download.
        if (!map || !(heights?.measured || job?.id)) return;
        /*
         * One table for every model, from the shared SOP module.
         *
         * This used to be two hand-written popups - a building one and a road
         * one - with a row per field the buildings and roads tasks happened
         * to emit. Everything else the platform detects (land cover, open
         * plots, water and vegetation change, road damage, segmentation)
         * landed in the same layer and got the building popup with most of
         * its rows blank, so an operator clicking a vacant plot was shown
         * "Height - not measured" and nothing that placed it.
         *
         * src/lib/sopAttributes.js renders section 6's sixteen attributes in
         * the SOP's own order, then the run's own findings, then the
         * attributes this run did not produce and why. See that file for why
         * the unanswered rows are listed rather than dropped.
         */
        const onClick = (e) => {
            const p = e.features?.[0]?.properties;
            if (!p) return;
            new mapboxgl.Popup({ maxWidth: "320px", className: "sop-popup" })
                .setLngLat(e.lngLat)
                .setHTML(featurePopupHTML(p, { title: featureTitle(p) }))
                .addTo(map);
        };
        const enter = () => { map.getCanvas().style.cursor = "pointer"; };
        const leave = () => { map.getCanvas().style.cursor = ""; };
        // Centrelines are in their own layer, and they are where the width
        // comparison lives - so they must be clickable too, not only the
        // corridor polygon under them.
        for (const id of [FILL, CENTRE]) {
            map.on("click", id, onClick);
            map.on("mouseenter", id, enter);
            map.on("mouseleave", id, leave);
        }
        return () => {
            for (const id of [FILL, CENTRE]) {
                map.off("click", id, onClick);
                map.off("mouseenter", id, enter);
                map.off("mouseleave", id, leave);
            }
            try { leave(); } catch { /* map already gone */ }
        };
    }, [map, heights, job]);

    /*
     * Draw the provisional sketches.
     *
     * Added as their own source and layers, below the result layers - which
     * are created later, when the result exists - so a finished polygon is
     * never hidden under the sketch it replaces.
     *
     * Dashed and faint on purpose. The operator has to be able to tell at a
     * glance that this is the model still working and not its answer: a
     * provisional outline drawn like a finished one is worse than drawing
     * nothing, because it invites someone to read a number off it.
     */
    const pushPreview = useCallback(() => {
        if (!map) return;
        const data = { type: "FeatureCollection", features: prevRef.current };
        const src = getSourceSafe(map, PREV_SRC);
        if (src) { src.setData(data); return; }
        map.addSource(PREV_SRC, { type: "geojson", data });
        map.addLayer({
            id: PREV_FILL, type: "fill", source: PREV_SRC,
            filter: ["!=", ["geometry-type"], "LineString"],
            paint: {
                "fill-color": ["get", "colour"],
                "fill-opacity": opacity * 0.45,
            },
        });
        map.addLayer({
            id: PREV_LINE, type: "line", source: PREV_SRC,
            layout: { "line-cap": "round", "line-join": "round" },
            paint: {
                "line-color": ["get", "colour"],
                "line-width": 1.1,
                "line-dasharray": [2, 2],
                "line-opacity": Math.min(1, opacity * 0.6 + 0.25),
            },
        });
    }, [map, opacity]);

    const clearPreview = useCallback(() => {
        prevRef.current = [];
        prevGroupRef.current = null;
        if (!map) return;
        for (const id of [PREV_LINE, PREV_FILL]) {
            try { hasLayer(map, id) && map.removeLayer(id); } catch { /* gone */ }
        }
        try { hasSource(map, PREV_SRC) && map.removeSource(PREV_SRC); } catch { /* gone */ }
    }, [map]);

    const clearLayer = useCallback(() => {
        prevRef.current = [];
        prevGroupRef.current = null;
        if (!map) return;
        for (const id of [LABEL, CENTRE, FILL, LINE, PREV_LINE, PREV_FILL]) { try { hasLayer(map, id) && map.removeLayer(id); } catch { /* gone */ } }
        try { hasSource(map, PREV_SRC) && map.removeSource(PREV_SRC); } catch { /* gone */ }
        try { hasSource(map, SRC) && map.removeSource(SRC); } catch { /* gone */ }
        try { hasLayer(map, LC_LAYER) && map.removeLayer(LC_LAYER); } catch { /* gone */ }
        try { hasSource(map, LC_SRC) && map.removeSource(LC_SRC); } catch { /* gone */ }
        featsRef.current = [];
        setLcLegend(null);
        setLcShown(false);
        setLcTask(null);
    }, [map]);

    /*
     * A finished result belongs to the model that produced it. Switching the
     * select therefore throws it away rather than leaving it on the map: the
     * download links point at the old job, and the shares answer a question
     * the operator has just stopped asking. Skipped on first render, where
     * there is nothing to clear.
     */
    const lastTask = useRef(task);
    useEffect(() => {
        if (lastTask.current === task) return;
        lastTask.current = task;
        clearLayer();
        setDone(false); setJob(null); setCount(0);
        setErr(""); setHeights(null); setHeightNote("");
    }, [task, clearLayer]);

    /*
     * Draw a finished land-cover job as map tiles, and fetch its key.
     *
     * The tiles are cut from the job's own classes.tif, so what is drawn is
     * the saved result rather than anything re-derived here, and the colours
     * come from the server's palette. The legend is fetched for the same
     * reason: a key written in this file is a second copy of the palette that
     * can drift out of step with the pixels under it.
     */
    /*
     * This job's key, straight from the server's own palette.
     *
     * Shared by the raster overlay and by the vector change layers, which are
     * coloured from the very same rows - a key written here would be a second
     * copy of the palette, free to drift out of step with the pixels and the
     * polygons under it.
     */
    const loadLegend = useCallback(async (id) => {
        try {
            const r = await gpuOnlyFetch(`/results/${id}/legend`);
            if (!r.ok) return null;
            const d = await r.json();
            // Land cover reports a SHARE of the area; water change reports
            // an AREA, because "12% of the drawn box is encroachment" is
            // not the sentence anyone wants. Filtering on percent alone
            // discarded every water-change row, which took the key and the
            // opacity slider with it and left a map of unexplained colour.
            // The background class is the one the server draws fully
            // transparent - "no water", "no building", "no green". Test
            // the alpha rather than the name: naming them meant each new
            // change model added a row for ground where nothing happened.
            const rows = (d.classes || [])
                .filter((c) => c.name !== "unknown" && c.alpha !== 0)
                .filter((c) => (c.percent ?? 0) > 0.05 || (c.area_m2 ?? 0) > 0)
                .sort((a, b) => (b.percent ?? b.area_m2 ?? 0) - (a.percent ?? a.area_m2 ?? 0));
            setLcLegend(rows);
            return rows;
        } catch { /* the result is drawn; only the key is missing */ }
        return null;
    }, []);

    const showLandcover = useCallback(async (id) => {
        if (!map) return;
        const base = gpuBase();
        if (!base) { setErr("The GPU server address is not known, so the class tiles cannot be loaded."); return; }
        try { hasLayer(map, LC_LAYER) && map.removeLayer(LC_LAYER); } catch { /* gone */ }
        try { hasSource(map, LC_SRC) && map.removeSource(LC_SRC); } catch { /* gone */ }
        map.addSource(LC_SRC, {
            type: "raster",
            tiles: [`${base}/results/${id}/classes/{z}/{x}/{y}.png`],
            tileSize: 256,
        });
        setLcShown(true);
        setLcTask(taskRef.current);
        // Drawing the overlay is the heaviest moment for the tunnel: Mapbox
        // opens many tile connections at once. Hold the guard across it so a
        // health probe caught in that burst cannot blacklist the server.
        const release = beginGpuWork();
        setTimeout(release, 25_000);
        map.addLayer({
            id: LC_LAYER, type: "raster", source: LC_SRC,
            // No fade: a class map is data, and cross-fading one zoom level
            // into the next makes boundary pixels look like a third class.
            paint: { "raster-opacity": Math.max(opacity, LC_MIN_OPACITY),
                     "raster-fade-duration": 0, "raster-resampling": "nearest" },
        });
        // A land-cover overlay is the answer itself, not an annotation on top
        // of one, so it starts strong enough to read as colour. The vector
        // overlays can sit at 55 % because what matters there is the outline.
        setOpacity((v) => Math.max(v, LC_MIN_OPACITY));
        await loadLegend(id);
    }, [map, opacity, loadLegend]);

    // The opacity slider drives the raster the same way it drives the fills.
    useEffect(() => {
        if (!map) return;
        try {
            if (hasLayer(map, LC_LAYER)) map.setPaintProperty(LC_LAYER, "raster-opacity", opacity);
        } catch { /* the layer went away between the check and the set */ }
    }, [map, opacity, lcLegend]);

    // Swap settled buildings from the detector's outline to the regularized
    // one. Driven by a timer rather than by arrival so the change is visible
    // even when a whole window lands at once.
    useEffect(() => {
        settleRef.current = setInterval(() => {
            const now = Date.now();
            let changed = false;
            for (const f of featsRef.current) {
                if (f.properties.stage === "raw" && now - f.properties.t > SETTLE_MS) {
                    f.geometry = ring(f.properties._reg);
                    f.properties.stage = "reg";
                    changed = true;
                }
            }
            if (changed) push();
        }, 250);
        return () => clearInterval(settleRef.current);
    }, [push]);

    useEffect(() => () => {
        clearLayer();
        if (pollRef.current) clearInterval(pollRef.current);
    }, [clearLayer]);

    /*
     * Heights, measured alongside detection rather than after it.
     *
     * Each window the detector finishes is handed straight to the DSM laptop
     * while the next window is still being detected, so the two machines work
     * at the same time and a building arrives already knowing how tall it is.
     * Batches are fired without being awaited: a slow or absent height server
     * must never hold up the detection feed.
     *
     * The regularized ring is measured, not the raw one — it is the outline
     * the pipeline settled on, and the raw one tends to include a strip of
     * wall and shadow that drags a roof down.
     */
    const recount = useCallback(() => {
        const s = summarise(featsRef.current.map((f) =>
            f.properties.quality || f.properties.height_m != null ? f.properties : null));
        setHeights(s.measured || Object.keys(s.quality).length ? s : null);
        if (s.measured && !replayedRef.current) setByFloors(true);
    }, []);

    const measureBatch = useCallback(async (feats) => {
        if (!heightsApplyRef.current || !heightOkRef.current || !feats.length) return;
        measuringRef.current += 1;
        try {
            const props = await measureFeatures(
                feats.map((f) => ({ geometry: ring(f.properties._reg || f.geometry.coordinates[0]) })),
                { epoch: heightEpochRef.current });
            if (!props) {
                // measureFeatures records why on the shared probe.
                const p = lastHeightProbe();
                if (!p.ok) { heightOkRef.current = false; setHeightNote(p.reason); }
                return;
            }
            props.forEach((p, i) => {
                if (!p) return;
                Object.assign(feats[i].properties, p);
                if (heightReportRef.current) {
                    Object.assign(feats[i].properties, heightReportRef.current);
                }
                feats[i].properties.floorBin = floorBin(p.floors);
                const lbl = heightLabel(feats[i].properties);
                // `has` is the layer's filter, so an absent key means no label —
                // setting it to undefined would still count as present.
                if (lbl) feats[i].properties.hlabel = lbl;
            });
            push();
            recount();
        } catch { /* the run continues without heights for this batch */ } finally {
            measuringRef.current -= 1;
        }
    }, [push, recount]);

    // ── a result handed over from Analysis ──────────────────────
    useEffect(() => {
        if (!map) return;
        const d = takeFromMap();
        if (!d) return;
        setHandoff(d);
        featsRef.current = (d.geojson.features || []).map((f, i) => ({
            type: "Feature",
            geometry: f.geometry,
            properties: {
                ...f.properties, colour: nextColour(), stage: "reg", t: 0, id: i,
                floorBin: floorBin(f.properties?.floors),
                hlabel: heightLabel(f.properties),
            },
        }));
        setCount(featsRef.current.length);
        setDone(true);
        push();
        // Analysis may already have measured these. If not — an older result,
        // or the laptop was off then — measure them now.
        if (featsRef.current.some((f) => f.properties.height_m != null)) {
            recount();
        } else {
            // A handoff is an uploaded picture, not one of the registered
            // rasters, so there is no imagery kind to judge by and the
            // drone-only rule cannot be applied. Cleared explicitly so a
            // satellite area run earlier in the session does not leave this
            // path silently refusing to measure. The presentation rule goes
            // with it: an uploaded picture names no epoch, so the default
            // surface answers and its own metres are what to show.
            heightsApplyRef.current = true;
            heightReportRef.current = null;
            setHeightReport(null);
            heightsAvailable().then((hp) => {
                heightOkRef.current = hp.ok;
                if (hp.ok) measureBatch(featsRef.current);
                else setHeightNote(hp.reason);
            });
        }
        try {
            const xs = [], ys = [];
            for (const f of featsRef.current) for (const [x, y] of f.geometry.coordinates[0]) { xs.push(x); ys.push(y); }
            if (xs.length) map.fitBounds([[Math.min(...xs), Math.min(...ys)], [Math.max(...xs), Math.max(...ys)]],
                                         { padding: 60, duration: 800 });
        } catch { /* a bad ring should not stop the overlay showing */ }
        // takeFromMap consumes the handoff, so a re-run is a no-op early return.
    }, [map, push, measureBatch, recount]);


    /*
     * Load a finished job's saved result.
     *
     * Only HiSup fills the live feed - it streams each window's footprints as
     * they are found. Segmentation and fusion write their layers at the end
     * and stream nothing, so a panel that renders only the feed showed an
     * empty map for a job that had in fact succeeded. Measured: segment and
     * fusion produced 0 live items against 319 and 499 saved features.
     */
    const loadResult = useCallback(async (id, colours = null) => {
        try {
            const r = await gpuOnlyFetch(`/area/${id}/result.geojson`);
            if (!r.ok) return 0;
            const d = await r.json();
            featsRef.current = (d.features || []).map((f, i) => {
                const layer = String(f.properties?.layer || "").toLowerCase();
                // The server measured these buildings while it ran and saved
                // the height with them - sometimes as text ("5.17"), and as
                // `storeys` rather than the `floors` a live run carries. Read
                // as numbers, so the replay colours by storey like the run.
                const pr = { ...f.properties };
                for (const k of ["height_m", "mean_height_m", "storeys", "floors"]) {
                    const v = pr[k];
                    if (typeof v === "string" && v.trim() !== "" && Number.isFinite(Number(v))) pr[k] = Number(v);
                }
                if (pr.floors == null && pr.height_m != null && Number.isFinite(pr.storeys)) pr.floors = pr.storeys;
                return {
                    type: "Feature",
                    geometry: f.geometry,
                    properties: {
                        ...pr,
                        // `colours` is the server's own key for this job, when
                        // the caller has it. A change class has no entry in
                        // the shared palette - it is a verdict, not a thing on
                        // the ground - so without it each polygon took the next
                        // colour off the ring and the map disagreed with its
                        // own legend.
                        // Detected buildings each get their own colour, as a
                        // live run draws them: adjoining houses that share a
                        // wall only read as separate buildings when they are
                        // drawn differently. One pink for all of them merged a
                        // terrace into a single shape on screen.
                        colour: layer === "buildings" ? nextColour()
                            : roadChangeColour(layer) || colours?.[layer]
                            || LAYER_COLOURS[layer] || nextColour(),
                        stage: "reg", t: 0, id: i,
                        // A saved result that already carries storey counts
                        // colours by floors straight away, as a live run does.
                        floorBin: floorBin(pr.floors),
                        ...(heightLabel(pr) ? { hlabel: heightLabel(pr) } : {}),
                    },
                };
            });
            // A road change result gets a two-row key saying what the two
            // colours mean, with how many pieces of each.
            const up = featsRef.current.filter((f) => f.properties.colour === ROAD_GAIN).length;
            const down = featsRef.current.filter((f) => f.properties.colour === ROAD_LOSS).length;
            if (up || down) {
                setLcLegend([
                    { name: "road_gain", color: ROAD_GAIN, label: `Road added - new, extended or widened (${up})`,
                      note: "more road than on the earlier date" },
                    { name: "road_loss", color: ROAD_LOSS, label: `Road removed (${down})`,
                      note: "road on the earlier date that is gone" },
                ]);
            }
            setCount(featsRef.current.length);
            push();
            return featsRef.current.length;
        } catch { /* the job still finished; this only costs the overlay */ }
        return 0;
    }, [push]);



    /*
     * A change result that is vectors rather than a class raster.
     *
     * The delineation method - the default for building change - differences
     * two finished footprint layers, so what it writes is polygons and a
     * GeoPackage, and no classes.tif. The panel used to add the class tile
     * layer for every two-epoch model regardless: every tile request came
     * back 404, and the operator was left with a legend reporting real
     * hectares over an empty map. Measured on job_9c8118e75f - nine new
     * buildings, five redeveloped plots, and nothing drawn.
     *
     * The legend is still the server's, and it now also supplies the fill
     * colours, so a polygon on the map and its row in the key cannot
     * disagree. The polygons carry the full change record - both heights,
     * both storey counts, the match score, the SOP fields - which is the
     * other reason to prefer them: a raster answers no questions on click.
     */
    const showChangeVectors = useCallback(async (id) => {
        // The key above these polygons is this run's, not the select's: without
        // this a replayed vegetation change was titled "Building delineation".
        setLcTask(taskRef.current);
        const rows = await loadLegend(id);
        const colours = {};
        for (const c of rows || []) if (c.name && c.color) colours[c.name] = c.color;
        const n = await loadResult(id, colours);
        // A layer drawn on the map but absent from the server's key (an
        // add-on written after the run) still gets a row, so no colour on
        // the map goes unexplained.
        const known = new Set((rows || []).map((c) => c.name));
        const extra = {};
        for (const f of featsRef.current) {
            const l = f.properties?.layer;
            if (!l || known.has(l)) continue;
            const e = extra[l] || (extra[l] = { name: l, label: LAYER_LABELS[l] || l,
                color: LAYER_COLOURS[l] || f.properties?.colour, area_m2: 0, n: 0 });
            e.area_m2 += Number(f.properties?.area_m2) || 0;
            e.n += 1;
        }
        const add = Object.values(extra).map((e) => ({ ...e, label: `${e.label} · ${e.n.toLocaleString()}`,
            area_ha: e.area_m2 / 1e4 }));
        // A class in the server's key that has no polygons here is not on the
        // map - "Green in both years", "Water in both years": the change
        // result holds the changes, not what stayed the same. Its row says so,
        // with a hollow swatch, instead of showing a colour nowhere on screen.
        const drawn = new Set(featsRef.current.map((f) => f.properties?.layer).filter(Boolean));
        setLcLegend((cur) => [...(cur || []).map((c) => (drawn.size && !drawn.has(c.name)
            ? { ...c, notDrawn: true } : c)), ...add]);
        return n;
    }, [loadLegend, loadResult]);

    /*
     * Put a finished run back on the map.
     *
     * Re-fetches rather than replaying a stored copy. The result on the node
     * is the authority: a cached copy here would drift the moment anything
     * about the job changed, and would also mean carrying every run's
     * geometry in localStorage, which a few thousand footprints would
     * overflow on its own.
     *
     * The AOI outline goes back too. Features floating with no boundary do
     * not read as "this run, over this area" - which is the whole point of
     * being able to call one back.
     */
    /*
     * Heights for a replayed building run, the way the live run had them.
     *
     * A live delineation hands each window to the DSM machine as it arrives,
     * so its buildings are coloured by storey count. The saved result is the
     * detector's output alone - the heights were measured in the browser and
     * never written back - so a replay drew every roof in the plain building
     * colour. This measures the replayed footprints against the same surface
     * the live run would have used (the imagery's own epoch), in batches, and
     * stops if another run or replay takes the panel.
     */
    const restoreHeights = useCallback(async (run, token) => {
        const feats = featsRef.current;
        replayedRef.current = true;
        setLabels(false);                // no storey written on each roof until asked for
        if (!feats.length) return;
        setHeights(null); setByFloors(false); setHeightNote("");
        if (feats.some((f) => Number.isFinite(f.properties?.height_m))) {
            recount();
            return;
        }
        if (run.task !== "hisup") return;
        // The server measures heights itself while it runs. If it tried and
        // got nothing usable (no surface for that imagery, say), the live
        // run had no heights either - measuring again here could only use a
        // different surface, which is worse than none.
        const tried = feats.find((f) => f.properties?.measurement_quality);
        if (tried) {
            setHeightNote(`No height for these buildings (${tried.properties.measurement_quality.replace(/_/g, " ")}).`);
            return;
        }
        heightEpochRef.current = null;
        heightReportRef.current = null;
        setHeightReport(null);
        const verdict = run._heights;          // the job's own: which surface, or none
        if (verdict && verdict.apply === false) {
            heightsApplyRef.current = false;
            setHeightNote(verdict.why || NO_MATCHING_SURFACE);
            return;
        }
        if (verdict?.epoch) {
            heightEpochRef.current = verdict.epoch;
        } else if (!run.imageryId) {
            // Neither the job nor the record says which imagery it was:
            // measuring against the default surface could be the wrong year.
            setHeightNote("This run does not say which imagery it used, so its heights cannot be matched to a surface.");
            return;
        } else {
            const he = await heightEpochFor(run.imageryId);
            if (!he.epoch) {
                heightsApplyRef.current = false;
                setHeightNote(he.reason || NO_MATCHING_SURFACE);
                return;
            }
            heightEpochRef.current = he.epoch;
            heightReportRef.current = heightReportOf(he);
            setHeightReport(heightReportRef.current);
        }
        heightsApplyRef.current = true;
        const hp = await heightsAvailable(true);
        heightOkRef.current = hp.ok;
        if (!hp.ok) { setHeightNote(hp.reason); return; }
        const polys = feats.filter((f) => f.geometry?.type === "Polygon");
        for (let i = 0; i < polys.length; i += 2000) {
            if (runRef.current !== token || !heightOkRef.current) return;
            await measureBatch(polys.slice(i, i + 2000));
        }
    }, [recount, measureBatch]);

    const replayRun = useCallback(async (run) => {
        if (!run?.jobId) return;
        setReplaying(run.jobId);
        runRef.current += 1;
        const token = runRef.current;
        try {
            clearLayer();
            clearPreview();
            featsRef.current = [];
            setCount(0);
            setLcLegend(null);
            /*
             * Drawn the way a live run is drawn when it finishes, so a replay
             * is the same map: the same class raster or change key, and the
             * same attribute table on click. The click handler is bound to
             * the current job, and a replay used to set none - so clicking a
             * replayed building showed nothing at all.
             */
            const id = run.jobId;
            const t = run.task || "";
            setShownTask(t);
            const two = (tasks.find((x) => x.id === t)?.needs || []).includes("imagery_id_b");
            taskRef.current = t;
            isTwoEpochRef.current = two;
            let st = null;
            let jobState = null;
            try {
                const r = await gpuOnlyFetch(`/area/${id}`);
                if (r.ok) { jobState = await r.json(); st = jobState.stats || {}; }
            } catch { /* answered below */ }
            // A run that failed or is still going has no result to draw yet:
            // say which, rather than that the result has gone missing.
            // A 3D city model still being built is followed live: its own
            // panel polls the run and adds each model to the map as it is made.
            if (jobState && t === "scene3d"
                && (jobState.status === "queued" || jobState.status === "running")) {
                setJob({ id, task: "scene3d", status: jobState.status, replay: true });
                return;
            }
            if (jobState && jobState.status !== "done") {
                setErr(jobState.status === "queued" || jobState.status === "running"
                    ? `That run is still going (${Math.round(jobState.percent || 0)}%${jobState.message ? ` - ${jobState.message}` : ""}). It will appear here when it finishes.`
                    : `That run ${jobState.status === "cancelled" ? "was cancelled" : "failed"}: ${jobState.message || "no reason given"}`);
                return;
            }
            let n = 0;
            if (st) {
                setJob({ id, status: "done", percent: 100, replay: true });
                if (rasterIdsRef.current.has(t)) {
                    const hasRaster = st.class_raster
                        ?? (st.method ? st.method !== "vector" : !two);
                    if (hasRaster) {
                        await showLandcover(id);
                        n = 1;
                        if (two && !featsRef.current.length) n = await showChangeVectors(id) || 1;
                    } else {
                        n = await showChangeVectors(id);
                    }
                } else {
                    n = await loadResult(id);
                }
            }
            if (!n) {
                // The job is gone, or this browser is pointed at a different
                // node than the one that ran it. Say which, because "nothing
                // happened" is the least useful thing a click can do.
                const where = run.server && run.server !== gpuBase()
                    ? `It ran on ${run.server}, and this page is talking to ${gpuBase()}.`
                    : "The server may have been restarted since.";
                setErr(`That run's result is no longer on the server. ${where}`);
                return;
            }
            setErr("");
            setDone(true);
            // Not awaited: the footprints are on the map now, and the
            // storey colours arrive batch by batch, as in a live run.
            if (!rasterIdsRef.current.has(t)) restoreHeights({ ...run, _heights: jobState?.heights }, token);
            if (run.aoi?.features?.length && map) {
                try {
                    const xs = [], ys = [];
                    for (const f of run.aoi.features) {
                        const rings = f.geometry?.coordinates || [];
                        for (const ring of rings) for (const [x, y] of ring) { xs.push(x); ys.push(y); }
                    }
                    if (xs.length) {
                        map.fitBounds([[Math.min(...xs), Math.min(...ys)],
                                       [Math.max(...xs), Math.max(...ys)]],
                                      { padding: 60, duration: 600 });
                    }
                } catch { /* a failed zoom is not worth losing the result over */ }
            }
        } finally {
            setReplaying(null);
        }
    }, [loadResult, clearPreview, clearLayer, showLandcover, showChangeVectors, tasks, map, restoreHeights]);

    // A run opened from Data logs ("Show on map"): replayed once the map and
    // the model list are ready, so the replay knows which results are rasters.
    useEffect(() => {
        if (!map || !tasks.length) return;
        const run = takeRunForMap();
        if (run) replayRun(run);
    }, [map, tasks, replayRun]);

    // The left rail's "Model runs" list shows or hides a run on this map, and
    // is told which run is on it, so its rows tick on and off with the map.
    useEffect(() => {
        const show = (e) => { if (map && tasks.length && e.detail) replayRun(e.detail); };
        const hide = () => {
            runRef.current += 1;
            clearLayer(); clearPreview();
            setDone(false); setJob(null); setCount(0); setShownTask(null); setErr("");
        };
        window.addEventListener("urbanly:show-run", show);
        window.addEventListener("urbanly:hide-run", hide);
        return () => {
            window.removeEventListener("urbanly:show-run", show);
            window.removeEventListener("urbanly:hide-run", hide);
        };
    }, [map, tasks, replayRun, clearLayer, clearPreview]);
    useEffect(() => {
        window.dispatchEvent(new CustomEvent("urbanly:run-shown", { detail: job?.id || null }));
    }, [job?.id]);

    /*
     * Replay a run that was done once and saved, for the guided tour.
     *
     * Seven models over one block is a quarter of an hour of GPU time, which
     * is not a demonstration, it is a wait. So each was run for real against
     * the Ongole drone survey, and what it returned is replayed here through
     * exactly the same drawing, legend and export code a live run uses - the
     * panel cannot tell the difference, and neither can the map.
     *
     * This is a replay of a real result, not a mock-up: the vectors are the
     * model's own output and the class rasters are served from that job's
     * saved tiles. Nothing here invents a number.
     */
    const replaySaved = useCallback(async (which) => {
        try {
            const idx = await (await fetch("/tour/platform/index.json")).json();
            const run = idx?.runs?.[which];
            if (!run || run.status !== "done") return null;

            clearLayer();
            setErr(""); setDone(true);
            setJob({ id: run.job, status: "done", percent: 100, saved: true });
            taskRef.current = which;

            const isRaster = rasterIdsRef.current.has(which);
            if (run.features && !isRaster) {
                const d = await (await fetch(`/tour/platform/${which}.geojson`)).json();
                featsRef.current = (d.features || []).map((f, i) => {
                    const layer = String(f.properties?.layer || "").toLowerCase();
                    return {
                        type: "Feature", geometry: f.geometry,
                        properties: { ...f.properties, colour: LAYER_COLOURS[layer] || nextColour(),
                                      stage: "reg", t: 0, id: i,
                                      // The saved footprints were measured against the
                                      // DSM once and carry their storey count, so the
                                      // height beat colours by floors without needing
                                      // the elevation machine to be switched on.
                                      floorBin: floorBin(f.properties?.floors) },
                    };
                });
                setCount(featsRef.current.length);
                push();
                if (featsRef.current.some((f) => Number.isFinite(f.properties?.height_m))) {
                    setHeights(summarise(featsRef.current.map((f) => f.properties)));
                }
            }
            if (isRaster) await showLandcover(run.job);
            return run;
        } catch {
            return null;   // the tour carries on; only this overlay is missing
        }
    }, [clearLayer, push, showLandcover]);

    // ── running ─────────────────────────────────────────────────
    /*
     * Stop following a run and give the button back.
     *
     * The panel decides whether a run is in progress from `job.status`, and
     * while that says queued or running the Run button is replaced by the
     * progress bar. So every path that stops polling has to move the status
     * off those two values, or the panel is stranded showing a bar nothing
     * updates - which is indistinguishable, from the operator's side, from
     * the button having broken.
     *
     * Whatever the run did finish is kept. A delineation that was followed
     * for twenty windows has twenty windows of real footprints, and they are
     * still worth having.
     */
    const stop = useCallback(() => {
        if (pollRef.current) { clearInterval(pollRef.current); pollRef.current = null; }
        setJob((j) => (j ? { ...j, status: "stopped" } : j));
        if (featsRef.current.length) setDone(true);
    }, []);

    const poll = useCallback((id) => {
        if (pollRef.current) clearInterval(pollRef.current);
        const mine = runRef.current;
        inFlightRef.current = false;
        lostRef.current = 0;
        heardRef.current = Date.now();
        pollRef.current = setInterval(async () => {
            if (runRef.current !== mine) return;   // a newer run owns the layer
            /*
             * One request at a time.
             *
             * setInterval does not wait for an async callback, and this tick
             * is 1.2 s while a round trip through the Cloudflare tunnel runs
             * 3-11 s under load. Without this guard a slow tunnel stacks up
             * eight or ten concurrent polls, every one of them sending the
             * same stale `since` cursor because none has returned to advance
             * it — so each gets the same buildings back and pushes them
             * again. Measured on a 225 s run: the server emitted 180
             * buildings and the panel drew 5,826, every footprint about 32
             * times over. The count, the export and the area statistics were
             * all wrong by that factor, and silently so, because nothing
             * errors — it is simply the same building drawn on top of itself.
             *
             * Skipping a tick costs nothing: the cursor means the next poll
             * collects whatever accumulated meanwhile.
             */
            if (inFlightRef.current) return;
            /*
             * Has the machine said anything about this run lately?
             *
             * Not "has the progress changed" - it legitimately does not. A
             * change run reads one window for a minute or more, and a bar
             * that has not moved is normal. What is never normal is the
             * machine not answering a status request at all, which is what
             * this measures: time since the last successful reply, failed
             * ticks included. Past the limit the panel says so and hands the
             * button back rather than pretending to still be following
             * something.
             */
            if (heardRef.current && Date.now() - heardRef.current > STALL_MS) {
                const secs = Math.round((Date.now() - heardRef.current) / 1000);
                setErr(`No word from the machine running this for ${secs}s.`
                     + " It may still be working - press Run to look again, or"
                     + " pick another machine from the AI menu at the top.");
                stop();
                return;
            }
            inFlightRef.current = true;
            try {
                const [liveRes, statRes] = await Promise.all([
                    gpuOnlyFetch(`/area/${id}/live?since=${sinceRef.current}`),
                    gpuOnlyFetch(`/area/${id}`),
                ]);
                // The job row, kept for the end of this tick. The live feed
                // carries `status` but no `stats`, and what a finished job
                // wrote is only in the row - reading it off the feed is how
                // the class tile layer came to be added to a run that wrote
                // no raster.
                let row = null;
                if (statRes.ok) {
                    const js = await statRes.json();
                    row = js;
                    setJob(js);
                    // The job's own verdict on whether its imagery may be
                    // measured. This is the one that counts: the server knows
                    // which raster it chose, which the panel does not when the
                    // picker was left blank.
                    if (typeof js?.heights?.apply === "boolean"
                        && js.heights.apply !== heightsApplyRef.current) {
                        heightsApplyRef.current = js.heights.apply;
                        if (!js.heights.apply) {
                            heightOkRef.current = false;
                            setHeightNote(js.heights.why || NO_MATCHING_SURFACE);
                        }
                    }
                    lostRef.current = 0;
                    heardRef.current = Date.now();
                } else if (statRes.status === 404) {
                    /*
                     * The machine we are talking to has never heard of this
                     * job. That means the address moved after the run began -
                     * the run itself is very likely still going on the machine
                     * that accepted it. Freezing the address while work is in
                     * flight should stop this happening at all; this is here
                     * so that if it ever does, the panel says so instead of
                     * leaving the progress bar parked at whatever percent it
                     * last saw, which reads as the run having quit.
                     *
                     * Three ticks, not one: a machine that restarts mid-job
                     * requeues the row, and one 404 during that window is not
                     * a lost run.
                     */
                    lostRef.current += 1;
                    if (lostRef.current >= 3) {
                        clearInterval(pollRef.current); pollRef.current = null;
                        setErr("Lost track of this run: the machine now serving"
                             + " has no record of it. It may still be running on"
                             + " the machine that started it - pick that machine"
                             + " from the AI menu at the top to follow it again.");
                        // And give the button back. Stopping the poll without
                        // this left the panel showing a progress bar that
                        // nothing was updating, with no way back to Run short
                        // of reloading the page or switching model.
                        stop();
                        return;
                    }
                }
                /*
                 * The feed failing does not mean the job is still running.
                 *
                 * Completion used to be read only off the live feed, so a
                 * tick where /live errored returned here - even when the job
                 * row fetched alongside it already said `done`. The bar then
                 * sat at its last percent for good, with no button, and the
                 * only way out was a reload. The row is the authority on
                 * whether a job has finished; the feed only carries what it
                 * found.
                 */
                let d = null;
                if (liveRes.ok) {
                    d = await liveRes.json();
                    sinceRef.current = d.next;
                } else if (!row || !["done", "failed", "cancelled"]
                                    .includes(row.status)) {
                    return;
                }
                d = d || { status: row.status, items: [] };

                if (d.items?.length) {
                    const added = [];
                    let sketched = false;
                    for (const it of d.items) {
                        /*
                         * A provisional sketch of a window, not a result.
                         *
                         * It goes to its own collection and stops here: no
                         * count, no height measurement, no export. The only
                         * thing it does is appear on the map, which is the
                         * one thing it is for.
                         */
                        if (it.kind === "preview") {
                            if (!it.geom) continue;
                            const g = it.group || "main";
                            if (prevGroupRef.current !== g) {
                                // A new batch supersedes the last one - the
                                // later date of a change run is the same
                                // ground read again, not more ground.
                                prevGroupRef.current = g;
                                prevRef.current = [];
                            }
                            prevRef.current.push({
                                type: "Feature",
                                geometry: it.geom,
                                properties: {
                                    // The server's own colour wins: for a
                                    // class preview that is the very table
                                    // the finished raster is written with, so
                                    // the sketch and the tiles that replace
                                    // it cannot disagree.
                                    colour: it.colour
                                        || LAYER_COLOURS[it.layer]
                                        || PREVIEW_COLOUR,
                                    preview: true,
                                },
                            });
                            if (prevRef.current.length > MAX_PREVIEW) {
                                prevRef.current.splice(
                                    0, prevRef.current.length - MAX_PREVIEW);
                            }
                            sketched = true;
                            continue;
                        }
                        const f = {
                            type: "Feature",
                            geometry: ring(it.raw),       // as detected; settles to `reg`
                            properties: {
                                colour: nextColour(), stage: "raw", t: Date.now(),
                                _reg: it.reg, area_m2: it.area_m2, floorBin: 0,
                                // Inferred from the surveyed neighbours and the
                                // notified estates, when those are on the server.
                                // Absent for a district that has neither, which
                                // is why these are spread rather than defaulted.
                                ...(it.lu_class ? { lu_class: it.lu_class,
                                                    lu_source: it.lu_source } : {}),
                            },
                        };
                        featsRef.current.push(f);
                        added.push(f);
                    }
                    if (sketched) pushPreview();
                    if (added.length) {
                        setCount(featsRef.current.length);
                        push();
                        // Deliberately not awaited: the DSM laptop measures
                        // this window while the GPU detects the next one.
                        measureBatch(added);
                    }
                }

                if (["done", "failed", "cancelled"].includes(d.status)) {
                    clearInterval(pollRef.current); pollRef.current = null;
                    // A run that stopped produced no result for its sketches
                    // to stand in for. Whatever it did finish - a delineation
                    // cancelled halfway has real footprints - is in
                    // `featsRef` and stays.
                    if (d.status !== "done") clearPreview();
                    if (d.status === "done") {
                        /*
                         * What this job actually wrote, as the job itself
                         * reports it. `class_raster` is written by the server;
                         * `method` covers runs finished before that field
                         * existed, where the delineation path is the one that
                         * leaves no raster behind.
                         */
                        let st = row?.stats || null;
                        if (!st) {
                            // The status request failed on this tick - over a
                            // tunnel that happens. Ask once more rather than
                            // guess: guessing wrong puts a tile layer with no
                            // tiles on the map, which is the fault this
                            // replaced.
                            try {
                                const r = await gpuOnlyFetch(`/area/${id}`);
                                if (r.ok) st = (await r.json()).stats;
                            } catch { /* fall through to the default */ }
                        }
                        st = st || {};
                        /*
                         * When the stats say nothing, go by the model.
                         *
                         * A two-epoch model defaults to the vector method on
                         * the server and writes no classes.tif at all, so
                         * assuming a raster for one puts a tile layer with
                         * no tiles on the map: a legend reporting real
                         * hectares over nothing.
                         *
                         * A single-epoch raster model is the opposite. Land
                         * cover and water detection ARE a class raster and
                         * their vector collection is empty or nearly so, so
                         * assuming vectors for one draws nothing at all -
                         * a finished run with an empty map, which is how
                         * this was reported. Both defaults are now only a
                         * fallback: the server states class_raster outright
                         * and this reads it.
                         */
                        const hasRaster = st.class_raster
                            ?? (st.method ? st.method !== "vector"
                                          : !isTwoEpochRef.current);
                        // Land cover's result is the class raster, not vectors:
                        // loadResult would fetch an empty collection and the
                        // panel would report a finished job with nothing drawn.
                        if (rasterIdsRef.current.has(taskRef.current) && hasRaster) {
                            await showLandcover(id);
                            /*
                             * And if that raster turns out to be empty, draw
                             * the vectors anyway.
                             *
                             * Deciding from metadata is a guess however
                             * carefully it is made; this checks the result.
                             * A two-epoch job always has polygons - they are
                             * what the change is computed from - so falling
                             * back costs one request and can only add what
                             * the operator came for.
                             */
                            if (isTwoEpochRef.current && !featsRef.current.length)
                                await showChangeVectors(id);
                        }
                        // A two-epoch model that wrote no raster: its polygons
                        // and the server's key, which is the whole result.
                        else if (rasterIdsRef.current.has(taskRef.current))
                            await showChangeVectors(id);
                        // Nothing streamed means this task writes its result at
                        // the end rather than per window. Fetch it.
                        // A drone run is straightened AFTER its last window -
                        // turned to its neighbours' angle and squared - so the
                        // outlines that streamed in are the raw ones. Swap them
                        // for the saved result whenever the server did that;
                        // only a replay used to show the corrected shapes.
                        else if (!featsRef.current.length
                                 || (st.align && !st.align.error)) await loadResult(id);
                        /*
                         * The sketches have done their job: the real result
                         * is on the map behind them.
                         *
                         * Cleared here and not a line earlier. Removing them
                         * before the result is drawn leaves one frame of
                         * empty map, which on a long run reads as the whole
                         * thing having come to nothing.
                         */
                        clearPreview();
                        // Only now. Flipping `done` before the result is in
                        // renders one frame of "Finished, but nothing was
                        // found in that area" over a run that found plenty -
                        // seen on a road run that went on to show 26 features.
                        setDone(true);
                        // The audit log recorded only "a model ran". It did
                        // not say WHICH model, so the Data logs page counted
                        // every run as an AOI analysis and showed zero
                        // segmentations and zero change detections while two
                        // dozen runs sat in the table.
                        const tLabel = tasks.find((t) => t.id === taskRef.current)?.label
                            || taskRef.current;
                        logActivity?.({
                            kind: "model",
                            type: isTwoEpochRef.current ? "Change Detection" : "AI Segmentation",
                            label: `${tLabel} — ${featsRef.current.length} features`,
                            metrics: { Features: featsRef.current.length },
                            meta: { job: id, task: taskRef.current },
                        });
                        const runRow = {
                            jobId: id,
                            task: taskRef.current,
                            taskLabel: tLabel,
                            server: gpuBase(),
                            aoi: aoiRef.current,
                            count: featsRef.current.length,
                            kind: rasterIdsRef.current.has(taskRef.current)
                                ? "raster" : "vector",
                            status: "done",
                            when: Date.now(),
                        };
                        setRecent(rememberRun(runRow));
                        pushRun(gpuBase(), runRow);
                    }
                }
            } catch { /* transient; the next tick retries */ }
            finally { inFlightRef.current = false; }
        }, 1200);
    }, [push, pushPreview, clearPreview, measureBatch, loadResult,
        showLandcover, showChangeVectors, stop]);

    /*
     * Let the guided tour operate this panel.
     *
     * Re-registered every render so the closures are fresh - the tour calls
     * these between steps, by which time the panel's state has moved on.
     */
    useEffect(() => {
        registerTour("areaModel", {
            pick: (id) => setTask(id),
            // Run on this image (an upload's "Run models on this").
            useImagery: (id) => setImageryId(id || ""),
            replay: (id) => replaySaved(id),
            clear: () => { clearLayer(); setDone(false); setJob(null); setCount(0); },
            setOpacity: (v) => setOpacity(v),
            byFloors: (v) => setByFloors(!!v),
            // What is on screen now, so a step can read out the real figure.
            result: () => ({ count, legend: lcLegend, task: lcTask || shownTask || task }),
            tasks: () => tasks,
        });
        return () => unregisterTour("areaModel");
    });

    /*
     * Run several models on the drawn area at once.
     *
     * Each ticked model is its own job on the shared queue, so with several
     * model servers they run side by side rather than one after another.
     * Each is added to Recent runs the moment it is queued - shared across
     * devices, and still there if this page is closed - and its count is
     * filled in when it finishes. Settings follow the panel: the picked
     * image for single-date models, 2017 -> 2026 satellite for the change
     * models, the clearest Sentinel-2 pass for water quality, and the
     * floor-change records chosen above.
     */
    const [multiPick, setMultiPick] = useState({});      // task id -> ticked
    const [batch, setBatch] = useState([]);              // [{task,label,jobId,status,percent,msg}]
    const batchPollRef = useRef(null);

    const satFor = (year) => imagery.find((im) =>
        (im.kind || "").toLowerCase() === "satellite" && String(im.name || "").includes(year));

    const runSelected = async () => {
        const picked = tasks.filter((t) => multiPick[t.id]);
        if (!picked.length || !hasAoi) return;
        setErr("");
        {
            const im = imageryId ? imagery.find((x) => x.id === imageryId) : null;
            if (im && !imageMeets(im, aoiFeatures)) {
                setErr(`${im.name || "The chosen imagery"} does not cover the area you drew. `
                    + "Set Imagery to Auto, or pick an image over this area.");
                return;
            }
        }
        const q = QUALITY.find((x) => x.id === quality) || QUALITY[0];
        const aoi = aoiFeatures.length === 1
            ? aoiFeatures[0]
            : { type: "Feature", properties: {},
                geometry: { type: "MultiPolygon", coordinates: aoiFeatures.map((f) => f.geometry.coordinates) } };
        const a17 = satFor("2017"), b26 = satFor("2026");
        let wqDate = date;
        const rows = [];
        for (const t of picked) {
            const two = (t.needs || []).includes("imagery_id_b");
            const body = { task: t.id, aoi, scales: q.scales, min_votes: q.votes };
            if (two) {
                if (!a17 || !b26) { rows.push({ task: t.id, label: t.label, status: "failed", msg: "needs both the 2017 and 2026 satellite images" }); continue; }
                body.imagery_id = a17.id; body.imagery_id_b = b26.id;
            } else if (imageryId) {
                body.imagery_id = imageryId;
            }
            if (t.id === "roadnet") { Object.assign(body, roadParams(roadReg)); }
            Object.assign(body, methodParams(t.id, method));
            if ((t.picks || []).includes("epoch_a")) { body.epoch_a = epochA; body.epoch_b = epochB || "sat26"; }
            if ((t.picks || []).includes("date")) {
                if (!wqDate) {
                    try {
                        const xs = aoiFeatures.flatMap((f) => (f.geometry.type === "MultiPolygon"
                            ? f.geometry.coordinates.flat() : f.geometry.coordinates).flat());
                        const bb = [Math.min(...xs.map((p) => p[0])), Math.min(...xs.map((p) => p[1])),
                                    Math.max(...xs.map((p) => p[0])), Math.max(...xs.map((p) => p[1]))];
                        const d = await (await gpuOnlyFetch(`/area/sentinel-dates?bbox=${bb.map((v) => v.toFixed(5)).join(",")}`)).json();
                        const best = [...(d.dates || [])].sort((x, y) => (x.cloud ?? 100) - (y.cloud ?? 100))[0];
                        wqDate = best?.date || "";
                    } catch { /* reported below */ }
                }
                if (!wqDate) { rows.push({ task: t.id, label: t.label, status: "failed", msg: "no clear Sentinel-2 pass found for this area" }); continue; }
                body.date = wqDate;
            }
            try {
                const r = await gpuOnlyFetch("/area", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
                if (!r.ok) throw new Error(await serverRefusal(r, "start the run"));
                const d = await r.json();
                rows.push({ task: t.id, label: t.label, jobId: d.id, status: "queued", percent: 0 });
                const runRow = { jobId: d.id, task: t.id, taskLabel: t.label + methodSuffix(t.id, method), server: gpuBase(), aoi: aoiRef.current,
                                 count: null, kind: rasterIdsRef.current.has(t.id) ? "raster" : "vector",
                                 status: "running", when: Date.now() };
                setRecent(rememberRun(runRow));
                pushRun(gpuBase(), runRow);
            } catch (e) {
                rows.push({ task: t.id, label: t.label, status: "failed", msg: e.message === "GPU_OFFLINE" ? offlineMessage() : e.message });
            }
        }
        setBatch(rows);
    };

    // Follow the batch until every job has finished, then stop asking.
    useEffect(() => {
        if (batchPollRef.current) { clearInterval(batchPollRef.current); batchPollRef.current = null; }
        if (!batch.some((b) => b.jobId && (b.status === "queued" || b.status === "running"))) return undefined;
        batchPollRef.current = setInterval(async () => {
            const next = await Promise.all(batch.map(async (b) => {
                if (!b.jobId || !(b.status === "queued" || b.status === "running")) return b;
                try {
                    const r = await gpuOnlyFetch(`/area/${b.jobId}`);
                    if (!r.ok) return b;
                    const d = await r.json();
                    const nb = { ...b, status: d.status, percent: Math.round(d.percent || 0), msg: d.message || "" };
                    if (d.status === "done") {
                        const feats = d.stats?.features;
                        const n = d.buildings ?? (feats && typeof feats === "object"
                            ? Object.values(feats).reduce((a, v) => a + (Number(v) || 0), 0) : null);
                        const rows = listRuns().map((x) => (x.jobId === b.jobId ? { ...x, count: n, status: "done", when: x.when } : x));
                        const row = rows.find((x) => x.jobId === b.jobId);
                        if (row) { setRecent(rememberRun(row)); pushRun(gpuBase(), row); }
                    }
                    return nb;
                } catch { return b; }
            }));
            setBatch(next);
        }, 5000);
        return () => { if (batchPollRef.current) clearInterval(batchPollRef.current); };
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [batch]);

    const start = async () => {
        if (!hasAoi) return;
        // An image left selected from an earlier run is the usual way a run
        // fails with "the drawn area does not overlap this imagery". Say so
        // here, by name, instead of queueing a job that cannot succeed.
        for (const id of [imageryId, isTwoEpoch ? imageryIdB : ""]) {
            const im = id ? imagery.find((x) => x.id === id) : null;
            if (im && !imageMeets(im, aoiFeatures)) {
                setErr(`${im.name || "The chosen imagery"} does not cover the area you drew. `
                    + "Set Imagery to Auto, or pick an image over this area.");
                return;
            }
        }
        // Re-entry guard. `running` only becomes true once the POST comes back
        // with a job id, two network round trips after the click, and the
        // button stays live until then - so a second click in that window
        // queued a second identical job. The history shows the damage: three
        // jobs created in the same second, all classifying the same ground,
        // competing for one 6 GB card. A ref, not state, because state would
        // not have updated yet on the second click.
        if (submitRef.current) return;
        submitRef.current = true;
        setSubmitting(true);

        /*
         * Pressing Run while nothing is answering is a request to look again.
         *
         * The panel's verdict can be minutes old - it goes false after three
         * missed probes and only re-checks on its own timer - so the machine
         * may well be back. Probing here is also the only way out of the
         * state for an operator who pinned a machine that then went quiet:
         * forced, so it ignores both the back-off and the recheck interval.
         */
        if (!gpu.ok) {
            try {
                const up = await probeGpu(true);
                if (!up) {
                    setErr(offlineMessage());
                    submitRef.current = false;
                    setSubmitting(false);
                    return;
                }
            } catch {
                setErr(offlineMessage());
                submitRef.current = false;
                setSubmitting(false);
                return;
            }
        }

        // Stop the previous run's poll FIRST. It is otherwise cleared inside
        // poll(), which does not run until the new job exists - two network
        // round trips later - and until then the old interval keeps appending
        // the old run's buildings into the array cleared just below. The count
        // then reads as leftovers plus the new run, higher than any single job
        // ever produced.
        if (pollRef.current) {
            clearInterval(pollRef.current);
            pollRef.current = null;
        }
        runRef.current += 1;
        taskRef.current = task;          // this run's model, whatever the select does next
        setShownTask(task);
        replayedRef.current = false;     // a live run colours by storeys once heights arrive
        setLabels(true);

        setErr(""); setDone(false); setJob(null); setCount(0); setHandoff(null);
        setHeights(null); setByFloors(false); setHeightNote("");
        clearLayer();

        /*
         * Do heights even apply to this imagery?
         *
         * Seeded from the picked raster's kind so the first windows are
         * already handled; the poll replaces it with the server's own answer,
         * which is the one that counts when the raster was left to the server
         * to choose. Optimistic when nothing was picked: the server corrects
         * it within a tick, and the alternative is withholding heights on a
         * drone run for the first second.
         */
        /*
         * Which elevation survey this run measures against, decided by the
         * server from the chosen imagery's own date and sensor. Resolved once
         * per run and carried into every batch, so the live stream and the
         * saved result agree on the surface - and so a satellite run is not
         * silently measured against the drone flight, which is what omitting
         * the epoch gets you.
         */
        const picked = imageryId ? imagery.find((x) => x.id === imageryId) : null;
        heightEpochRef.current = null;
        // Cleared with the epoch: a presentation rule left over from the last
        // run would label this one's footprints off the wrong surface.
        heightReportRef.current = null;
        setHeightReport(null);
        if (picked) {
            const he = await heightEpochFor(picked.id);
            heightEpochRef.current = he.epoch || null;
            heightsApplyRef.current = !!he.epoch;
            heightReportRef.current = heightReportOf(he);
            setHeightReport(heightReportRef.current);
            if (!he.epoch) {
                heightOkRef.current = false;
                setHeightNote(he.reason || NO_MATCHING_SURFACE);
            }
        } else {
            // No picker choice: the server will pick the raster, so it also
            // picks the surface. Ask for heights and let the job say.
            heightsApplyRef.current = true;
        }
        if (heightsApplyRef.current) {
            // Asked once per run, not per window: if the DSM laptop is off, the run
            // should not spend a timeout on every batch discovering that again.
            const hp = await heightsAvailable(true);
            heightOkRef.current = hp.ok;
            if (!hp.ok) setHeightNote(hp.reason);
            else setHeightNote("");
        }

        sinceRef.current = 0;
        const q = QUALITY.find((x) => x.id === quality) || QUALITY[0];
        const aoi = aoiFeatures.length === 1
            ? aoiFeatures[0]
            : { type: "Feature", properties: {},
                geometry: { type: "MultiPolygon", coordinates: aoiFeatures.map((f) => f.geometry.coordinates) } };
        try {
            const r = await gpuOnlyFetch("/area", {
                method: "POST", headers: { "content-type": "application/json" },
                body: JSON.stringify({
                    task, aoi,
                    // Omitted entirely when blank, so the server keeps its own
                    // rule: the finest raster that intersects the area.
                    ...(imageryId ? { imagery_id: imageryId } : {}),
                    ...(isTwoEpoch && imageryIdB ? { imagery_id_b: imageryIdB } : {}),
                    // Floor change compares records, not pictures.
                    ...(wantsEpochPick ? { epoch_a: epochA, epoch_b: epochB } : {}),
                    ...(wantsDate && date ? { date } : {}),
                    scales: q.scales, min_votes: q.votes,
                    ...methodParams(task, method),
                    // Only meaningful to the road model; the server hands each
                    // task the parameters it knows and ignores the rest.
                    ...(isRoad ? roadParams(roadReg) : {}),
                }),
            });
            // Checked BEFORE parsing: an error body is not always JSON.
            if (!r.ok) throw new Error(await serverRefusal(r, "start the run"));
            const d = await r.json();
            setJob({ id: d.id, status: "queued", percent: 0 });
            // Into Recent runs as soon as it is queued, shared with every tab
            // and device - so runs started in several tabs are all listed, and
            // one whose tab is closed is still finished off by any other.
            {
                const tl = ((tasks.find((x) => x.id === task) || {}).label || task)
                    + methodSuffix(task, method);
                const pending = { jobId: d.id, task, taskLabel: tl, server: gpuBase(),
                                  aoi: aoiRef.current, count: null, status: "running",
                                  kind: rasterIdsRef.current.has(task) ? "raster" : "vector",
                                  when: Date.now() };
                setRecent(rememberRun(pending));
                pushRun(gpuBase(), pending);
            }
            poll(d.id);
        } catch (e) {
            setErr(e.message === "GPU_OFFLINE"
                ? offlineMessage()
                : e.message);
        } finally {
            submitRef.current = false;
            setSubmitting(false);
        }
    };

    const cancel = async () => {
        if (!job) return;
        try { await gpuOnlyFetch(`/area/${job.id}/cancel`, { method: "POST" }); } catch { /* best effort */ }
        if (pollRef.current) { clearInterval(pollRef.current); pollRef.current = null; }
        setJob((j) => (j ? { ...j, status: "cancelled" } : j));
        if (featsRef.current.length) setDone(true);   // partial results are still results
    };

    /*
     * Write the heights into the job's GeoPackage.
     *
     * Optional and explicit, because the server re-measures from the saved
     * file to do it — a second full pass over the DSM. The heights already on
     * screen go into the GeoJSON export for free; this is only for when the
     * .gpkg itself needs them, which is what the QGIS exports read.
     */
    const saveHeights = async () => {
        if (!job?.id) return;
        setSaving(true); setErr("");
        try {
            // heightFetch, not gpuOnlyFetch: a height failure must not mark
            // the model server offline for every other call.
            const r = await heightFetch(`/height/area/${job.id}`, { method: "POST" });
            if (!r.ok) throw new Error(await serverRefusal(r, "measure the result"));
            const d = await r.json();
            const st = d.height_status || {};
            if (st.saved_to) {
                setHeightNote("Saved into the result file.");
            } else {
                setErr(st.save_error || "The server measured but could not write the file.");
            }
        } catch (e) {
            setErr(e.message === "GPU_OFFLINE"
                ? offlineMessage()
                : e.message);
        } finally {
            setSaving(false);
        }
    };

    /*
     * Export every attribute the features carry, not a hand-picked few.
     *
     * This used to rebuild each feature's properties from scratch as
     * `{building_id, area_m2}` plus a height block. Everything else the
     * server had attached was dropped on the floor - so a road run exported
     * corridors with no RD_ID, no recorded width and no finding; a change run
     * exported polygons with no verdict, no confidence and no record match;
     * and a building run exported footprints with none of the department's
     * fields, which are the whole point of the attribute pass. The file
     * opened, and it was empty of everything worth having. That is what "the
     * export does not work" meant.
     *
     * Now it carries the department's own fields first, in the issued order,
     * then our analytic fields, and drops only the keys this panel invented
     * for drawing.
     */
    const exportGeoJSON = () => {
        const feats = featsRef.current;
        if (!feats.length) {
            setErr("Nothing to export yet - run a model first.");
            return;
        }
        const out = {
            type: "FeatureCollection",
            // Named so QGIS and ArcGIS read the coordinates as lon/lat rather
            // than guessing. The map works in WGS84, so that is what these are.
            crs: { type: "name", properties: { name: "urn:ogc:def:crs:OGC:1.3:CRS84" } },
            features: feats.map((f, i) => ({
                type: "Feature",
                geometry: f.properties._reg ? ring(f.properties._reg) : f.geometry,
                properties: exportProps(f.properties, i),
            })),
        };
        const name = `urbanly_${task}_${job?.id || handoff?.name || "result"}.geojson`;
        download(new Blob([JSON.stringify(out, null, 1)],
                          { type: "application/geo+json" }), name);
    };

    /*
     * The same features as a flat table, because a download that opens in
     * Excel is what a reviewer with no GIS actually asks for. One row per
     * feature, one column per attribute present anywhere in the set - a
     * feature missing an attribute leaves the cell empty rather than shifting
     * the row.
     */
    const exportCSV = () => {
        const feats = featsRef.current;
        if (!feats.length) {
            setErr("Nothing to export yet - run a model first.");
            return;
        }
        const rows = feats.map((f, i) => exportProps(f.properties, i));
        const cols = [];
        for (const r of rows) for (const k of Object.keys(r)) {
            if (!cols.includes(k)) cols.push(k);
        }
        const cell = (v) => {
            if (v == null) return "";
            const s = String(v);
            return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
        };
        const csv = [cols.join(","),
                     ...rows.map((r) => cols.map((c) => cell(r[c])).join(","))].join("\n");
        download(new Blob([`﻿${csv}`], { type: "text/csv;charset=utf-8" }),
                 `urbanly_${task}_${job?.id || handoff?.name || "result"}.csv`);
    };

    const list = tasks.length ? tasks : [{ id: "hisup", label: "Building delineation", note: "individual footprints" }];
    const chosen = list.find((t) => t.id === task) || list[0];

    // Recomputed off the features on screen, so it cannot disagree with the
    // map. `count` is what actually changes between renders.
    const layerCounts = (() => {
        const by = new Map();
        for (const f of featsRef.current) {
            const l = String(f.properties?.layer || "").toLowerCase();
            if (l) by.set(l, (by.get(l) || 0) + 1);
        }
        return [...by.entries()].sort((a, b) => b[1] - a[1]);
    })();

    // Counted off the features rather than the job's own tally, so it grows
    // with the live feed instead of appearing all at once at the end.
    const useCounts = (() => {
        const by = new Map();
        for (const f of featsRef.current) {
            const u = f.properties?.lu_class;
            if (u && u !== "unknown") by.set(u, (by.get(u) || 0) + 1);
        }
        return [...by.entries()].sort((a, b) => b[1] - a[1]);
    })();

    /*
     * Whether that use was read off a record or worked out.
     *
     * Floor change carries the use the 2017 surveyor wrote down; the detector
     * has no record for a building it just found, so it infers one and says
     * where from. Calling both "inferred" would understate the first and
     * calling both "recorded" would overstate the second, and the difference
     * is exactly what decides whether an operator can act on it.
     */
    const useInferred = featsRef.current.some((f) => f.properties?.lu_source);

    /*
     * Detections against the municipal record, counted off the features so it
     * fills as the run streams. Null until at least one feature carries a
     * verdict, because the server only attaches these where the 2017 survey
     * is on the machine - and an empty table here would read as "nothing
     * found" rather than "not checked".
     */
    const recordCheck = (() => {
        let matched = 0, partial = 0, unrecorded = 0, seen = 0;
        for (const f of featsRef.current) {
            const m = f.properties?.record_match;
            if (!m) continue;
            seen += 1;
            if (m.startsWith("matched")) matched += 1;
            else if (m.startsWith("overlaps")) partial += 1;
            else unrecorded += 1;
        }
        if (!seen) return null;
        return [
            ["In the record", matched, "found and matched"],
            ["Uncertain", partial, "overlaps a record, not conclusively"],
            ["Not in the record", unrecorded, "worth verifying"],
        ].filter(([, n]) => n > 0);
    })();

    /*
     * The same comparison for roads: which recorded segment a corridor is,
     * and how its measured width sits against the books. Counted off the
     * centrelines only, because a corridor is drawn twice - once as a
     * surface, once as a centreline - and the centreline is the only
     * geometry that carries a measured width.
     *
     * The long sentences are the server's own wording, shortened here for a
     * narrow panel; anything unrecognised falls through as written, so a new
     * finding on the server shows up rather than disappearing.
     */
    const roadCheck = (() => {
        const SHORT = {
            "as recorded": ["Width as recorded", ""],
            "narrower on the ground than the recorded carriageway":
                ["Narrower than recorded", "carriageway may be encroached"],
            "wider on the ground than the recorded carriageway":
                ["Wider than recorded", "carriageway widened since survey"],
            "surfaced wider than the recorded right of way":
                ["Beyond the right of way", "surface outside the corridor"],
            "within the recorded right of way": ["Within the right of way", ""],
            "too short a stretch to judge the width":
                ["Too short to judge", "junction stub"],
        };
        let matched = 0, unmapped = 0, seen = 0;
        const findings = new Map();
        for (const f of featsRef.current) {
            const p = f.properties || {};
            if (String(p.layer || "").toLowerCase() !== "road_centrelines") continue;
            if (!p.segment_match) continue;
            seen += 1;
            if (p.segment_match.startsWith("matched")) matched += 1;
            else unmapped += 1;
            const w = p.width_finding;
            if (w && w !== "no recorded width to compare") {
                findings.set(w, (findings.get(w) || 0) + 1);
            }
        }
        if (!seen) return null;
        const rows = [
            ["On a recorded road", matched, "named from the road layer"],
            ["Not in the network", unmapped, "no recorded segment here"],
        ].filter(([, n]) => n > 0);
        for (const [w, n] of findings) {
            const [label, note] = SHORT[w] || [w, ""];
            rows.push([label, n, note]);
        }
        return rows;
    })();

    // What can go out in the department's schema. Keyed off a field only that
    // feature class carries, so a water or land-cover run does not offer a
    // download that would come back empty.
    const hasBuildings = featsRef.current.some((f) => f.properties?.BLD_ID);
    const hasRoadRecord = featsRef.current.some((f) => f.properties?.RD_ID);

    return (
        <div className="space-y-2.5">
            <div className="flex items-center justify-between">
                <span className="text-[10px] font-medium uppercase tracking-wide" style={{ color: "var(--text-muted)" }}>
                    Run a model on this area
                </span>
                <Pill colour={gpu.ok ? "var(--ok)" : "var(--warn)"}>{gpu.ok ? "GPU" : "offline"}</Pill>
            </div>

            <select data-tour="model-select" value={task} onChange={(e) => setTask(e.target.value)} disabled={running}
                    className="w-full rounded-md px-2 py-1.5 text-[11px]"
                    style={{ background: "var(--surface)", border: "1px solid var(--line)", color: "var(--text-primary)" }}>
                {list.map((t) => <option key={t.id} value={t.id}>{t.label}</option>)}
            </select>
            {chosen?.note && <p className="text-[10px]" style={{ color: "var(--text-dim)" }}>{chosen.note}</p>}

            {/* Which imagery. Hidden when the server offers only one, because a
                choice of one is not a choice. "Auto" keeps the old behaviour:
                the finest raster covering the area - which with 3 cm drone
                cover means a satellite epoch could never be picked. */}
            {fixedEpochs && (
                <div className="rounded-md px-2 py-1.5 text-[11px] space-y-1"
                     style={{ background: "var(--surface)", border: "1px solid var(--line)" }}>
                    <div style={{ color: "var(--text-dim)" }}>
                        Fixed epochs — these are the only two floor records that exist
                    </div>
                    {fixedEpochs.map((e, i) => (
                        <div key={e.id} style={{ color: "var(--text-primary)" }}>
                            {i === 0 ? "A" : "B"} · {e.label}
                            <span style={{ color: "var(--text-dim)" }}> — {e.note}</span>
                        </div>
                    ))}
                </div>
            )}

            {/* Water quality: which Sentinel-2 pass to read.
                A list of real passes, not a calendar - Sentinel-2 revisits
                every few days and most dates have no pass at all. Cloud
                cover is shown against each because it decides whether a
                pass is worth using: a 90 % cloudy scene is a date that
                exists and says nothing about the water. */}
            {wantsDate && (
                <div className="space-y-1">
                    {dates === null ? (
                        <div className="text-[11px]" style={{ color: "var(--text-dim)" }}>
                            Looking for satellite passes over this area…
                        </div>
                    ) : dates.length ? (
                        <>
                            <select value={date} onChange={(e) => setDate(e.target.value)}
                                    disabled={running}
                                    className="w-full rounded-md px-2 py-1.5 text-xs"
                                    style={{ background: "var(--surface)",
                                             border: "1px solid var(--line)",
                                             color: "var(--text-primary)" }}>
                                {dates.map((d) => (
                                    <option key={d.date} value={d.date}>
                                        {d.date} — {Math.round(d.cloud)}% cloud
                                    </option>
                                ))}
                            </select>
                            <div className="text-[11px]" style={{ color: "var(--text-dim)" }}>
                                Sentinel-2 at 10 m. A cloudy pass grades little or
                                nothing — the clearest recent date is picked for you.
                            </div>
                        </>
                    ) : (
                        <div className="text-[11px]" style={{ color: "var(--text-dim)" }}>
                            {datesWhy || "No Sentinel-2 pass over this area in the last six months."}
                        </div>
                    )}
                </div>
            )}

            {/* Floor change: which two records to compare. Both default to
                the original pair, so leaving them alone runs exactly the
                model that ran before. */}
            {wantsEpochPick && (
                <div className="space-y-1">
                    <select value={epochA} onChange={(e) => setEpochA(e.target.value)}
                            disabled={running}
                            className="w-full rounded-md px-2 py-1.5 text-[11px]"
                            style={{ background: "var(--surface)", border: "1px solid var(--line)",
                                     color: "var(--text-primary)" }}>
                        {(taskEpochs || []).map((e) => (
                            <option key={e.id} value={e.id}>
                                A · {e.label}{e.gsd_m ? ` — ${Number(e.gsd_m).toFixed(2)} m` : ""}
                            </option>
                        ))}
                    </select>
                    <select value={epochB} onChange={(e) => setEpochB(e.target.value)}
                            disabled={running}
                            className="w-full rounded-md px-2 py-1.5 text-[11px]"
                            style={{ background: "var(--surface)", border: "1px solid var(--line)",
                                     color: "var(--text-primary)" }}>
                        {epochsB.map((e) => (
                            <option key={e.id} value={e.id}>
                                B · {e.label}{e.gsd_m ? ` — ${Number(e.gsd_m).toFixed(2)} m` : ""}
                            </option>
                        ))}
                    </select>
                    {epochA === epochB && (
                        <p className="text-[10px]" style={{ color: "var(--warn, #F5A524)" }}>
                            Pick two different records.
                        </p>
                    )}
                    {epochA !== "survey_2017" && (
                        <p className="text-[10px]" style={{ color: "var(--text-dim)" }}>
                            Both sides measured from a surface model — neither floor count
                            was counted on the ground, so the bar a change must clear is
                            measured from the buildings that did not change.
                        </p>
                    )}
                </div>
            )}

            {!fixedEpochs && !wantsEpochPick && imagery.length > 1 && (
                <select value={imageryId} onChange={(e) => setImageryId(e.target.value)}
                        disabled={running}
                        className="w-full rounded-md px-2 py-1.5 text-[11px]"
                        style={{ background: "var(--surface)", border: "1px solid var(--line)",
                                 color: "var(--text-primary)" }}>
                    <option value="">
                        {isTwoEpoch ? "Earlier epoch — pick one" : "Imagery: auto — finest covering the area"}
                    </option>
                    {/* Images over the drawn area first; the rest stay listed
                        so the operator can see what exists, but cannot be
                        picked - a run on them fails "does not overlap". */}
                    {[...imagery].sort((x, y) => (hasAoi ? (imageMeets(y, aoiFeatures) - imageMeets(x, aoiFeatures)) : 0))
                        .map((im) => {
                            const off = hasAoi && !imageMeets(im, aoiFeatures);
                            return (
                                <option key={im.id} value={im.id} disabled={off}>
                                    {im.name || im.id} — {im.kind || "?"}
                                    {im.gsd_m ? `, ${Number(im.gsd_m).toFixed(2)} m` : ""}
                                    {off ? " — not over this area" : ""}
                                </option>
                            );
                        })}
                </select>
            )}

            {coarseForHisup && !fixedEpochs && (
                <p className="text-[10px] leading-snug rounded-md px-2 py-1.5"
                   style={{ color: "var(--warn-text, #f5c451)",
                            background: "var(--warn-bg, rgba(245,196,81,0.08))",
                            border: "1px solid var(--warn-line, rgba(245,196,81,0.28))" }}>
                    This model was trained on the {coarseForHisup.trained} m drone survey
                    and works at {coarseForHisup.finest}–{coarseForHisup.coarsest} m.
                    The imagery you picked is {coarseForHisup.gsd} m, so it would be
                    upsampled {coarseForHisup.factor}× — that blurs roof edges rather
                    than revealing them, and the run usually finds nothing.
                    Use a drone scene, or Building change for satellite pairs.
                </p>
            )}

            {/* A two-epoch task needs two dates. The second list excludes whatever
                the first is set to: comparing a scene with itself is not a
                comparison, and the server refuses it anyway - better to make
                it unpickable than to explain the refusal afterwards. */}
            {isTwoEpoch && imagery.length > 1 && (
                <>
                    <select value={imageryIdB} onChange={(e) => setImageryIdB(e.target.value)}
                            disabled={running}
                            className="w-full rounded-md px-2 py-1.5 text-[11px]"
                            style={{ background: "var(--surface)", border: "1px solid var(--line)",
                                     color: "var(--text-primary)" }}>
                        <option value="">Later epoch — pick one</option>
                        {imagery.filter((im) => im.id !== imageryId).map((im) => (
                            <option key={im.id} value={im.id}>
                                {im.name || im.id} — {im.kind || "?"}
                                {im.gsd_m ? `, ${Number(im.gsd_m).toFixed(2)} m` : ""}
                            </option>
                        ))}
                    </select>
                    {(!imageryId || !imageryIdB) && (
                        <p className="text-[10px]" style={{ color: "var(--text-dim)" }}>
                            Pick both dates. The comparison runs at the coarser of the
                            two resolutions, on one shared grid.
                        </p>
                    )}
                </>
            )}

            {task === "scene3d" && (
                <>
                    <select value={method} onChange={(e) => setMethod(e.target.value)} disabled={running}
                            aria-label="Building method for the 3D city model"
                            className="w-full rounded-md px-2 py-1.5 text-[11px]"
                            style={{ background: "var(--surface)", border: "1px solid var(--line)",
                                     color: "var(--text-primary)" }}>
                        {METHODS.map((m) => <option key={m.id} value={m.id}>{m.label}</option>)}
                    </select>
                    <p className="text-[10px]" style={{ color: "var(--text-dim)" }}>
                        Buildings for the 3D model: {(METHODS.find((m) => m.id === method) || METHODS[0]).note}
                    </p>
                </>
            )}

            {task === "hisup" && (
                <>
                    <select value={quality} onChange={(e) => setQuality(e.target.value)} disabled={running}
                            className="w-full rounded-md px-2 py-1.5 text-[11px]"
                            style={{ background: "var(--surface)", border: "1px solid var(--line)",
                                     color: "var(--text-primary)" }}>
                        {QUALITY.map((q) => <option key={q.id} value={q.id}>{q.label}</option>)}
                    </select>
                    <p className="text-[10px]" style={{ color: "var(--text-dim)" }}>
                        {(QUALITY.find((q) => q.id === quality) || QUALITY[0]).note}
                    </p>
                    <select value={method} onChange={(e) => setMethod(e.target.value)} disabled={running}
                            aria-label="Method"
                            className="w-full rounded-md px-2 py-1.5 text-[11px]"
                            style={{ background: "var(--surface)", border: "1px solid var(--line)",
                                     color: "var(--text-primary)" }}>
                        {METHODS.map((m) => <option key={m.id} value={m.id}>{m.label}</option>)}
                    </select>
                    <p className="text-[10px]" style={{ color: "var(--text-dim)" }}>
                        {(METHODS.find((m) => m.id === method) || METHODS[0]).note}
                    </p>
                </>
            )}

            {isRoad && (
                <>
                    <select value={roadReg} onChange={(e) => setRoadReg(e.target.value)} disabled={running}
                            className="w-full rounded-md px-2 py-1.5 text-[11px]"
                            style={{ background: "var(--surface)", border: "1px solid var(--line)",
                                     color: "var(--text-primary)" }}>
                        {ROAD_REG.map((r) => <option key={r.id} value={r.id}>{r.label}</option>)}
                    </select>
                    <p className="text-[10px]" style={{ color: "var(--text-dim)" }}>
                        {(ROAD_REG.find((r) => r.id === roadReg) || ROAD_REG[0]).note}
                    </p>
                </>
            )}

            {handoff && (
                <p className="rounded-md px-2 py-1.5 text-[10px]"
                   style={{ background: "var(--accent-dim)", border: "1px solid var(--accent)", color: "var(--text-primary)" }}>
                    Showing <span className="mono">{handoff.name}</span> from Analysis.
                </p>
            )}

            {!running ? (
                /*
                 * One button, and a line underneath saying why it cannot be
                 * pressed when it cannot.
                 *
                 * `gpu.ok` is NOT a disable condition. A machine that has
                 * stopped answering is the commonest reason this button dies,
                 * and greying it out hid both the reason and the remedy -
                 * pressing it is what re-probes every machine and brings the
                 * panel back without a page reload.
                 */
                <>
                    {/*
                      * Never leave the button stuck on "Starting...".
                      *
                      * `start` is async, so anything that throws inside it -
                      * including before its own try block, where the height
                      * probes and the layer reset run - comes back as a
                      * rejected promise rather than propagating. Unhandled,
                      * the flags that disable this button would stay set for
                      * the life of the page and only a reload would clear
                      * them.
                      */}
                    <Button variant="primary" className="w-full"
                            onClick={() => start().catch((e) => {
                                submitRef.current = false;
                                setSubmitting(false);
                                setErr(String(e?.message || e)
                                       || "the run could not be started");
                            })}
                            disabled={!!blocked || submitting}>
                        <Play size={13} /> {submitting ? "Starting…"
                            : !gpu.ok ? "Retry — no machine answering"
                                : done ? "Run again" : "Run on this area"}
                    </Button>
                    {blocked ? (
                        <p className="text-[11px]" style={{ color: "var(--text-dim)" }}>
                            {blocked}
                        </p>
                    ) : null}
                </>
            ) : (
                <>
                    <div className="h-1.5 w-full overflow-hidden rounded-full" style={{ background: "var(--surface-2)" }}>
                        <div className="h-full transition-[width] duration-500"
                             style={{ width: `${job.percent || 0}%`, background: "var(--accent)" }} />
                    </div>
                    <div className="flex items-center justify-between text-[10px]" style={{ color: "var(--text-dim)" }}>
                        <span className="mono">
                            {job.status === "queued" ? "queued…" : `${job.percent ?? 0}%`}
                            {count ? ` · ${count} found` : ""}
                        </span>
                        <span className="mono">
                            {fmt(job.elapsed_s)}{job.eta_s != null ? ` · ~${fmt(job.eta_s)} left` : ""}
                        </span>
                    </div>
                    {/* What it is doing right now. The bar alone cannot tell
                        "window 7 of 16" from "writing the results", and on a
                        large area those are minutes apart - which is what
                        made a run that was still working look stuck. */}
                    {job.message && (
                        <div className="truncate text-[10px]" style={{ color: "var(--text-mute)" }}>
                            {job.message}
                        </div>
                    )}
                    <Button className="w-full" onClick={cancel}><Square size={12} /> Stop</Button>
                </>
            )}

            {/* ── 3D city model: right under the run's progress, so the 3D view,
                 the turn-around and the layer switches are in sight from the
                 first object found to the last model made, and after. ── */}
            {job?.id && (job.task === "scene3d" || shownTask === "scene3d"
                         || (task === "scene3d" && !job.task)) && (
                <Scene3DLayer key={job.id} map={map} jobId={job.id} status={job.status}
                              aoi={aoiFeatures} />
            )}

            {err && (
                <p className="rounded-md px-2 py-1.5 text-[10px]"
                   style={{ background: "var(--danger-dim)", border: "1px solid var(--danger)", color: "var(--danger)" }}>
                    {err}
                </p>
            )}

            {/* The last dozen runs, each one click from being back on the map.
                A finished result already lives on the node that produced it and
                can be fetched by id; what was missing was the list, so a run
                that scrolled away was unreachable even though the bytes were
                still there. */}
            {/* Several models at once, each on its own job. */}
            {tasks.length > 0 && (
                <details className="rounded-md p-2" style={{ background: "var(--surface-2)", border: "1px solid var(--line)" }}>
                    <summary className="cursor-pointer text-[11px]" style={{ color: "var(--text-primary)" }}>
                        Run several models{batch.length ? ` · ${batch.filter((b) => b.status === "done").length}/${batch.length} done` : ""}
                    </summary>
                    <div className="mt-1.5 space-y-0.5">
                        <label className="flex items-center gap-2 text-[10.5px]" style={{ color: "var(--text-dim)" }}>
                            <input type="checkbox"
                                   checked={tasks.every((t) => multiPick[t.id])}
                                   onChange={(e) => setMultiPick(Object.fromEntries(tasks.map((t) => [t.id, e.target.checked])))} />
                            All models
                        </label>
                        {tasks.map((t) => (
                            <label key={t.id} className="flex items-center gap-2 pl-3 text-[10.5px]" style={{ color: "var(--text-secondary)" }}>
                                <input type="checkbox" checked={!!multiPick[t.id]}
                                       onChange={(e) => setMultiPick((m) => ({ ...m, [t.id]: e.target.checked }))} />
                                {t.label}
                            </label>
                        ))}
                        <p className="pt-1 text-[10px] leading-snug" style={{ color: "var(--text-muted)" }}>
                            Uses the image picked above for single-date models, 2017 → 2026 satellite
                            for the change models, and the clearest recent Sentinel-2 pass for water
                            quality. Each runs as its own job, side by side on the GPU servers, and
                            appears in Recent runs.
                        </p>
                        <Button className="mt-1 w-full" onClick={runSelected}
                                disabled={!hasAoi || !tasks.some((t) => multiPick[t.id])}>
                            <Play size={12} /> Run selected ({tasks.filter((t) => multiPick[t.id]).length})
                        </Button>
                        {!hasAoi && (
                            <p className="text-[10px]" style={{ color: "var(--warn)" }}>
                                Draw or upload an area first - the models run inside it.
                            </p>
                        )}
                        {hasAoi && !tasks.some((t) => multiPick[t.id]) && (
                            <p className="text-[10px]" style={{ color: "var(--text-muted)" }}>
                                Tick at least one model.
                            </p>
                        )}
                        {batch.map((b) => (
                            <div key={b.jobId || b.task} className="flex items-center justify-between gap-2 text-[10.5px]"
                                 title={b.msg || ""} style={{ color: b.status === "failed" ? "var(--danger)" : "var(--text-dim)" }}>
                                <span className="truncate">{b.label}</span>
                                <span className="mono shrink-0">
                                    {b.status === "running" ? `${b.percent ?? 0}%` : b.status}
                                </span>
                            </div>
                        ))}
                    </div>
                </details>
            )}

            {recent.length > 0 && (
                <div className="space-y-1 rounded-md p-2"
                     style={{ background: "var(--surface-2)", border: "1px solid var(--line)" }}>
                    <div className="flex items-center justify-between text-[11px]">
                        <span style={{ color: "var(--text-primary)" }}>Recent runs</span>
                        <span style={{ color: "var(--text-muted)" }}>
                            {recentShown.length !== recent.length ? `${recentShown.length} of ${recent.length}` : recent.length}
                        </span>
                    </div>
                    {/* Narrow the list: by what it found, when and from what, how
                        it ended, or any word in it. */}
                    <div className="grid grid-cols-2 gap-1">
                        <input value={rq.text} onChange={(e) => setRq((q) => ({ ...q, text: e.target.value }))}
                               placeholder="Search runs…" className="col-span-2 rounded-[5px] px-1.5 py-1 text-[11px]"
                               style={{ background: "var(--surface)", border: "1px solid var(--line)", color: "var(--text-primary)" }} />
                        {[["model", "All models", recentModels],
                          ["when", "Any date / source", ["2017", "2022", "2026", "Drone", "Satellite", "2017 → 2026"]],
                          ["status", "Any status", ["done", "running", "failed", "cancelled"]]].map(([k, all, opts]) => (
                            <select key={k} value={rq[k]} onChange={(e) => setRq((q) => ({ ...q, [k]: e.target.value }))}
                                    className="rounded-[5px] px-1 py-1 text-[11px]"
                                    style={{ background: "var(--surface)", border: "1px solid var(--line)", color: "var(--text-primary)" }}>
                                <option value="">{all}</option>
                                {opts.map((o) => <option key={o} value={o}>{o}</option>)}
                            </select>
                        ))}
                        {(rq.text || rq.model || rq.when || rq.status) && (
                            <button type="button" onClick={() => setRq({ text: "", model: "", when: "", status: "" })}
                                    className="text-[10.5px] underline" style={{ color: "var(--text-dim)" }}>Clear</button>
                        )}
                    </div>
                    <div className="max-h-[22rem] space-y-0.5 overflow-y-auto pr-0.5">
                        {recentShown.length === 0 && (
                            <p className="py-1 text-[10.5px]" style={{ color: "var(--text-muted)" }}>No run matches.</p>
                        )}
                        {recentShown.map((r) => (
                            <RecentRunRow key={r.jobId} run={r} replaying={replaying}
                                          onReplay={replayRun} onChange={setRecent} onError={setErr} />
                        ))}
                    </div>
                    <p className="text-[10px] leading-snug" style={{ color: "var(--text-muted)" }}>
                        Click a run to draw it again. The list is shared by every
                        device. "Add to layers" lists the run under the image it was
                        run on, in the layer rail.
                    </p>
                </div>
            )}

            {/* Land cover: a raster result, so there is no feature count to show.
                What there is, is the share of the drawn area each class takes —
                which is the answer a land-use survey wanted in the first place. */}
            {(lcShown || (lcLegend && lcLegend.length > 0)) && (
                <div data-tour="result-legend" className="space-y-2 rounded-md p-2"
                     style={{ background: "var(--surface-2)", border: "1px solid var(--line)" }}>
                    <div className="flex items-center justify-between text-[11px]">
                        <span style={{ color: "var(--text-primary)" }}>
                            {legendTitle(tasks, lcTask || shownTask || task)}
                        </span>
                        <div className="flex items-center gap-1.5">
                            {/* Only when a class raster was actually drawn. A
                                delineation change run writes vectors alone, and
                                this link handed the operator a 404. */}
                            {lcShown && (
                                <a className="text-[10px] underline" style={{ color: "var(--text-dim)" }}
                                   href={`${gpuBase()}/results/${job?.id}/classes.tif`}>GeoTIFF</a>
                            )}
                            <a className="text-[10px] underline" style={{ color: "var(--text-dim)" }}
                               href={`${gpuBase()}/results/${job?.id}/download`}>GeoPackage</a>
                        </div>
                    </div>
                    <div className="space-y-1">
                        {(lcLegend || []).map((c) => (
                            <div key={c.name} className="flex items-center gap-2 text-[10px]"
                                 title={c.notDrawn ? "Not drawn on the map - this result holds the changes, not what stayed the same" : c.note}
                                 style={{ opacity: c.notDrawn ? 0.55 : 1 }}>
                                <span className="inline-block h-2.5 w-4 shrink-0 rounded-[2px]"
                                      style={c.notDrawn ? { background: "transparent", border: `1px dashed ${c.color}` }
                                                        : { background: c.color, border: "1px solid var(--line)" }} />
                                <span style={{ color: "var(--text-dim)" }}>
                                    {c.label || c.name}{c.notDrawn ? " · not drawn" : ""}
                                </span>
                                <span className="mono ml-auto" style={{ color: "var(--text-mute)" }}>
                                    {c.percent != null && <span>{c.percent.toFixed(1)}%</span>}
                                    {c.area_ha != null && (
                                        <span className={c.percent != null ? "ml-1.5" : ""}>
                                            {c.area_ha >= 0.1 ? `${c.area_ha.toFixed(2)} ha`
                                                              : `${Math.round(c.area_m2 ?? 0)} m²`}
                                        </span>
                                    )}
                                </span>
                            </div>
                        ))}
                        {lcShown && (!lcLegend || lcLegend.length === 0) && (
                            <p className="text-[10px]" style={{ color: "var(--text-mute)" }}>
                                The key did not load. The colours above the map are still the
                                model's own — reload to fetch it again.
                            </p>
                        )}
                    </div>
                    <label className="block">
                        <div className="flex items-center justify-between text-[10px]" style={{ color: "var(--text-dim)" }}>
                            <span>Overlay opacity</span><span className="mono">{Math.round(opacity * 100)}%</span>
                        </div>
                        <input type="range" min="0" max="1" step="0.05" value={opacity}
                               onChange={(e) => setOpacity(Number(e.target.value))}
                               className="w-full accent-[var(--accent)]" />
                    </label>
                </div>
            )}

            {count > 0 && (
                <div className="space-y-2 rounded-md p-2" style={{ background: "var(--surface-2)", border: "1px solid var(--line)" }}>
                    <div className="flex items-center justify-between text-[11px]">
                        <span style={{ color: "var(--text-primary)" }}>
                            <span className="mono">{count.toLocaleString()}</span>
                            {(shownTask || task) === "hisup" ? " buildings" : " features"}
                        </span>
                        {(done || !running) && (
                            <span className="flex items-center gap-1">
                                <Button onClick={exportGeoJSON}>
                                    <Download size={12} /> GeoJSON
                                </Button>
                                <Button onClick={exportCSV}>
                                    <Download size={12} /> CSV
                                </Button>
                            </span>
                        )}
                    </div>
                    {(done || !running) && (
                        <RunQuery map={map} features={featsRef.current} version={`${job?.id || ""}:${count}`}
                                  layers={QUERY_LAYERS} onApplied={push}
                                  label={(shownTask || task) === "hisup" ? "buildings" : "features"} />
                    )}
                    {/* The colour key for a result drawn in several classes - floor
                        change, open plots, roads ... Keyed on the run on the map,
                        not the model in the select: a floor change opened from
                        Model runs left the select on buildings and hid its key.
                        Runs with their own key card above don't repeat it here. */}
                    {(shownTask || task) !== "hisup" && layerCounts.length > 0 && !(lcLegend && lcLegend.length) && (
                        <div className="space-y-1">
                            <div className="text-[10px] font-semibold uppercase tracking-[0.08em]"
                                 style={{ color: "var(--text-mute)" }}>Colour key</div>
                            {layerCounts.map(([name, n]) => (
                                <div key={name} className="flex items-center gap-2 text-[10px]">
                                    <span className="inline-block h-2.5 w-4 shrink-0 rounded-[2px]"
                                          style={{ background: LAYER_COLOURS[name] || "#94A3B8",
                                                   border: "1px solid var(--line)" }} />
                                    <span style={{ color: "var(--text-dim)" }}>
                                        {LAYER_LABELS[name] || name}
                                    </span>
                                    {LAYER_NOTES[name] && (
                                        <span style={{ color: "var(--text-mute)" }}>
                                            {LAYER_NOTES[name]}
                                        </span>
                                    )}
                                    <span className="mono ml-auto" style={{ color: "var(--text-mute)" }}>{n.toLocaleString()}</span>
                                </div>
                            ))}
                        </div>
                    )}

                    {/*
                     * What the detected buildings are, where the ground around
                     * them says so. The server only sends this when the survey
                     * and the industrial estates are on the machine, so its
                     * absence is a missing layer, not a missing finding - which
                     * is why it says "inferred" when it is there and says
                     * nothing at all when it is not.
                     */}
                    {useCounts.length > 0 && (
                        <div className="space-y-1 border-t pt-2" style={{ borderColor: "var(--line)" }}>
                            <div className="text-[10px]" style={{ color: "var(--text-mute)" }}>
                                {useInferred ? "Inferred use" : "Recorded use · 2017 survey"}
                            </div>
                            {useCounts.map(([name, n]) => (
                                <div key={name} className="flex items-center gap-2 text-[10px]">
                                    <span style={{ color: "var(--text-dim)" }}>{name}</span>
                                    <span className="mono ml-auto" style={{ color: "var(--text-mute)" }}>{n}</span>
                                </div>
                            ))}
                        </div>
                    )}

                    {/*
                     * How the detections line up against the municipal record.
                     * This is the comparison the whole exercise is for, so it
                     * is on the panel and not only in the download - and the
                     * middle row exists because a footprint drawn slightly
                     * differently from its own 2017 polygon must not be
                     * counted as a building the record is missing.
                     */}
                    {recordCheck && (
                        <div className="space-y-1 border-t pt-2" style={{ borderColor: "var(--line)" }}>
                            <div className="text-[10px]" style={{ color: "var(--text-mute)" }}>
                                Against the 2017 municipal record
                            </div>
                            {recordCheck.map(([label, n, note]) => (
                                <div key={label} className="flex items-baseline gap-2 text-[10px]">
                                    <span style={{ color: "var(--text-dim)" }}>{label}</span>
                                    {note && (
                                        <span style={{ color: "var(--text-mute)" }}>{note}</span>
                                    )}
                                    <span className="mono ml-auto" style={{ color: "var(--text-mute)" }}>{n}</span>
                                </div>
                            ))}
                        </div>
                    )}

                    {/*
                     * The road corridors against the delivered road network.
                     * A width narrower than the recorded carriageway is the
                     * finding worth acting on, so it is stated on the panel
                     * rather than left in the file.
                     */}
                    {roadCheck && (
                        <div className="space-y-1 border-t pt-2" style={{ borderColor: "var(--line)" }}>
                            <div className="text-[10px]" style={{ color: "var(--text-mute)" }}>
                                Against the recorded road network
                            </div>
                            {roadCheck.map(([label, n, note]) => (
                                <div key={label} className="flex items-baseline gap-2 text-[10px]">
                                    <span style={{ color: "var(--text-dim)" }}>{label}</span>
                                    {note && (
                                        <span style={{ color: "var(--text-mute)" }}>{note}</span>
                                    )}
                                    <span className="mono ml-auto" style={{ color: "var(--text-mute)" }}>{n}</span>
                                </div>
                            ))}
                        </div>
                    )}

                    {/*
                     * The handover download. The same features as the
                     * GeoPackage above, but carrying only the department's
                     * own fields, spelled and sized as DATAMODEL.xlsx issues
                     * them - which is the file an evaluator opens, so it is
                     * offered as plainly as the working one.
                     */}
                    {job?.id && (done || !running) && (hasBuildings || hasRoadRecord) && (
                        <div className="flex items-center gap-2 border-t pt-2 text-[10px]"
                             style={{ borderColor: "var(--line)" }}>
                            <span style={{ color: "var(--text-mute)" }}>Department format</span>
                            <a className="ml-auto underline" style={{ color: "var(--text-dim)" }}
                               href={`${gpuBase()}/results/${job.id}/datamodel.zip`}>Shapefile</a>
                            <a className="underline" style={{ color: "var(--text-dim)" }}
                               href={`${gpuBase()}/results/${job.id}/datamodel.gpkg`}>GeoPackage</a>
                        </div>
                    )}

                    <label className="block">
                        <div className="flex items-center justify-between text-[10px]" style={{ color: "var(--text-dim)" }}>
                            <span>Overlay opacity</span><span className="mono">{Math.round(opacity * 100)}%</span>
                        </div>
                        <input type="range" min="0" max="1" step="0.05" value={opacity}
                               onChange={(e) => setOpacity(Number(e.target.value))}
                               className="w-full accent-[var(--accent)]" />
                    </label>

                    {/* ── how well the two dates lined up ── */}
                    <RegistrationNote reg={job?.stats?.registration} />

                    {/* ── height change, for the two-epoch building pass ── */}
                    <HeightChangeBlock hc={job?.stats?.height_change} />

                    {/* ── heights, measured as the buildings arrive ── */}
                    {!heights && heightNote && (
                        <p className="text-[10px]" style={{ color: "var(--text-dim)" }}>
                            <Ruler size={10} className="mr-1 inline" />
                            No heights: {heightNote}.
                        </p>
                    )}

                    {heights?.measured > 0 && (
                        <div className="space-y-2 border-t pt-2" style={{ borderColor: "var(--line)" }}>
                            <div className="flex items-center justify-between text-[11px]">
                                <span style={{ color: "var(--text-primary)" }}>
                                    {/*
                                      * Storeys where the surface reports storeys.
                                      * A "6.94 m mean" off the 2017 nDSM is the
                                      * mean of a storey count times 3.4, printed
                                      * to a precision nothing was measured to.
                                      */}
                                    {heightReport?.height_report_as === "floors"
                                     && heights.median_floors != null ? (
                                        <>
                                            <span className="mono">{heights.median_floors}</span>
                                            {heights.median_floors === 1 ? " storey" : " storeys"} median
                                            {heights.max_floors != null && (
                                                <span style={{ color: "var(--text-dim)" }}>
                                                    {" · "}<span className="mono">{heights.max_floors}</span> tallest
                                                </span>
                                            )}
                                        </>
                                    ) : (
                                        <>
                                            <span className="mono">{heights.mean_height_m ?? "—"}</span> m mean
                                            {heights.max_height_m != null && (
                                                <span style={{ color: "var(--text-dim)" }}>
                                                    {" · "}<span className="mono">{heights.max_height_m}</span> m tallest
                                                </span>
                                            )}
                                        </>
                                    )}
                                </span>
                                <Pill colour="var(--signal)" mono>
                                    {heights.measured}/{heights.n}
                                    {running ? " …" : ""}
                                </Pill>
                            </div>

                            <label className="flex cursor-pointer items-center gap-2 text-[10px]"
                                   style={{ color: "var(--text-dim)" }}>
                                <input type="checkbox" checked={byFloors}
                                       onChange={(e) => setByFloors(e.target.checked)}
                                       className="accent-[var(--accent)]" />
                                Colour by storeys
                            </label>
                            <label className="flex cursor-pointer items-center gap-2 text-[10px]"
                                   style={{ color: "var(--text-dim)" }}>
                                <input type="checkbox" checked={labels}
                                       onChange={(e) => setLabels(e.target.checked)}
                                       className="accent-[var(--accent)]" />
                                Height on each building
                                <span style={{ color: "var(--text-mute)" }}>(zoom in)</span>
                            </label>

                            {byFloors && (
                                <div className="space-y-1">
                                    {FLOOR_COLOURS.map((c, i) => (
                                        <div key={c} className="flex items-center gap-2 text-[10px]">
                                            <span className="inline-block h-2.5 w-4 shrink-0 rounded-[2px]"
                                                  style={{ background: c, border: "1px solid var(--line)" }} />
                                            <span style={{ color: "var(--text-dim)" }}>{FLOOR_LABELS[i]}</span>
                                            <span className="mono ml-auto" style={{ color: "var(--text-mute)" }}>
                                                {heights.bins?.[i] || "—"}
                                            </span>
                                        </div>
                                    ))}
                                    {heights.measured < heights.n && (
                                        <div className="flex items-center gap-2 text-[10px]">
                                            <span className="inline-block h-2.5 w-4 shrink-0 rounded-[2px]"
                                                  style={{ background: UNMEASURED, border: "1px solid var(--line)" }} />
                                            <span style={{ color: "var(--text-dim)" }}>
                                                {running ? "measuring" : "not measured"}
                                            </span>
                                            <span className="mono ml-auto" style={{ color: "var(--text-mute)" }}>
                                                {heights.n - heights.measured}
                                            </span>
                                        </div>
                                    )}
                                </div>
                            )}

                            <p className="text-[10px]" style={{ color: "var(--text-mute)" }}>
                                Labels appear from zoom {LABEL_MINZOOM} — below that they would
                                be wider than the buildings. Click any building for its full
                                numbers at any zoom.
                            </p>

                            {/* Not offered on satellite: the server refuses it,
                                and this button writes into the result file the
                                QGIS exports read, so offering it there invites
                                a wrong height into the issued record. */}
                            {done && job?.id && job?.heights?.apply !== false && (
                                <Button className="w-full" onClick={saveHeights} disabled={saving}>
                                    <Ruler size={12} />
                                    {saving ? "Saving…" : "Save heights into the result file"}
                                </Button>
                            )}
                        </div>
                    )}
                </div>
            )}

            {/* Land cover has no features by design - it is a raster, so `count`
                is always 0 and this said "nothing was found" over a perfectly
                good class map. Only claim nothing was found when there is also
                no raster result. */}
            {/* Raster drawn but the key did not arrive: say so rather than
                leaving the panel silent, because the overlay IS on the map. */}
            {done && isRasterTask && !lcLegend && (
                <p className="text-[10px]" style={{ color: "var(--text-dim)" }}>
                    Class map drawn on the map. The legend could not be loaded —
                    check that the data server proxies /results/&#123;job&#125;/legend.
                </p>
            )}

            {done && count === 0 && !handoff && !lcLegend && !isRasterTask && (
                <p className="text-[10px]" style={{ color: "var(--text-dim)" }}>
                    Finished, but nothing was found in that area.
                </p>
            )}

            {/* A finished run can be mailed to whoever monitors the block it
                sits in. Offered only when there is actually a result: a run
                that found nothing has nothing to report on. */}
            {done && hasAoi && (count > 0 || (lcLegend && lcLegend.length > 0)) && (
                <SendReportPanel
                    map={map}
                    geometry={aoiGeometry}
                    task={shownTask || task}
                    taskLabel={(tasks.find((t) => t.id === (shownTask || task))?.label || chosen?.label || task)
                        .replace(/\s*\(2 epochs\)\s*$/, "")}
                    job={job}
                    feats={featsRef.current}
                    legend={lcLegend}
                    heights={heights}
                    imagery={imagery}
                    imageryId={imageryId}
                    imageryIdB={imageryIdB}
                    isRaster={isRasterTask}
                />
            )}
        </div>
    );
}


/*
 * One row of Recent runs: replay on click, and its own exports and "add to
 * layers". Exports read the run from the host serving the page now, not the
 * address it had when it ran: a quick tunnel changes its address on every
 * restart, while the job stays on the same machine.
 */
const RASTER_EXPORT = new Set(["landcover", "water", "waterchange", "vegchange",
                               "buildingchange", "waterquality"]);
const DATAMODEL_EXPORT = new Set(["hisup", "roadnet"]);

function RecentRunRow({ run, replaying, onReplay, onChange, onError }) {
    const [open, setOpen] = useState(false);
    const [busy, setBusy] = useState("");
    const base = gpuBase();
    const jid = encodeURIComponent(run.jobId);
    const stem = `${(run.taskLabel || run.task || "run").replace(/[^A-Za-z0-9]+/g, "_")}_${run.jobId}`;

    const asFile = async (fmt) => {
        setBusy(fmt);
        try {
            const r = await fetch(`${base}/area/${jid}/result.geojson`);
            if (!r.ok) throw new Error(`the server no longer has this run (HTTP ${r.status})`);
            const fc = await r.json();
            if (fmt === "kml") {
                download(new Blob([toKml(fc, run.taskLabel)], { type: "application/vnd.google-earth.kml+xml" }), `${stem}.kml`);
            } else {
                download(new Blob([JSON.stringify(fc)], { type: "application/geo+json" }), `${stem}.geojson`);
            }
            onError("");
        } catch (e) {
            onError(`Export failed: ${e.message}`);
        } finally {
            setBusy("");
        }
    };

    const toggleLayers = async () => {
        setBusy("layers");
        try {
            if (run.publishedAs) await unpublishRun(base, run.jobId);
            else await publishRun(base, run.jobId);
            onChange(listRuns());
            onError("");
        } catch (e) {
            onError(`Could not ${run.publishedAs ? "remove it from" : "add it to"} the layers: ${e.message}`);
        } finally {
            setBusy("");
        }
    };

    const link = (href, label) => (
        <a key={label} href={href} className="rounded px-1.5 py-0.5 underline"
           style={{ color: "var(--text-dim)" }}>{label}</a>
    );

    return (
        <div className="rounded" style={{ background: replaying === run.jobId ? "var(--surface-3)" : "transparent" }}>
            <div className="flex items-center gap-1">
                <button type="button" disabled={!!replaying} onClick={() => onReplay(run)}
                        title={`${run.taskLabel} · job ${run.jobId}`}
                        className="flex min-w-0 flex-1 items-center justify-between gap-2 px-1.5 py-1 text-left text-[11px] disabled:opacity-60"
                        style={{ color: "var(--text-secondary)" }}>
                    <span className="min-w-0 flex-1 truncate">
                        {run.taskLabel}
                        {run.publishedAs && <span style={{ color: "var(--ok)" }}> · in layers</span>}
                    </span>
                    <span title={run.why || ""} style={{ color: run.status === "failed" || run.status === "cancelled"
                        ? "var(--danger)" : "var(--text-muted)" }}>
                        {replaying === run.jobId ? "loading…"
                            : run.status === "running" ? `running · ${whenLabel(run.when)}`
                                : run.status === "failed" || run.status === "cancelled"
                                    ? `${run.status} · ${whenLabel(run.when)}`
                                    : `${run.count ?? "?"} · ${whenLabel(run.when)}`}
                    </span>
                </button>
                <button type="button" onClick={() => setOpen((o) => !o)} title="Export, add to layers"
                        className="rounded px-1 py-1" style={{ color: "var(--text-muted)" }}>
                    <Download size={12} />
                </button>
                <button type="button" title="Delete this run from Recent runs" disabled={!!busy}
                        onClick={async () => {
                            if (run.publishedAs) {
                                try { await unpublishRun(base, run.jobId); } catch { /* still removed from the list */ }
                            }
                            try {
                                onChange(await deleteRun(base, run.jobId));
                                onError("");
                            } catch (e) {
                                onChange(e.rows || listRuns());
                                onError(e.status === 409
                                    // Nothing was deleted: the run was still
                                    // going, so the server cancelled it and
                                    // kept everything. The row stays on
                                    // purpose, for a second click.
                                    ? "That run was still going, so it has been "
                                      + "cancelled instead. Delete it again once "
                                      + "it has stopped."
                                    // Deleted here but not there, which the
                                    // next sync would undo. Silence about that
                                    // made the button look broken.
                                    : `Removed here, but the server kept it: ${
                                        String(e.message || e).slice(0, 140)
                                    }. It may reappear on the next refresh.`);
                            }
                        }}
                        className="rounded px-1 py-1" style={{ color: "var(--text-muted)" }}>
                    <Trash2 size={12} />
                </button>
            </div>
            {open && (
                <div className="flex flex-wrap items-center gap-x-1 gap-y-0.5 px-1.5 pb-1.5 text-[10px]">
                    <button type="button" className="rounded px-1.5 py-0.5 underline" style={{ color: "var(--text-dim)" }}
                            onClick={() => asFile("geojson")} disabled={!!busy}>{busy === "geojson" ? "…" : "GeoJSON"}</button>
                    <button type="button" className="rounded px-1.5 py-0.5 underline" style={{ color: "var(--text-dim)" }}
                            onClick={() => asFile("kml")} disabled={!!busy}>{busy === "kml" ? "…" : "KML"}</button>
                    {link(`${base}/results/${jid}/download`, "GeoPackage")}
                    {DATAMODEL_EXPORT.has(run.task) && link(`${base}/results/${jid}/datamodel.zip`, "Shapefile")}
                    {(run.kind === "raster" || RASTER_EXPORT.has(run.task)) && link(`${base}/results/${jid}/classes.tif`, "GeoTIFF")}
                    {(run.status === "failed" || run.status === "cancelled") && (
                        <button type="button" disabled={!!busy}
                                className="rounded px-1.5 py-0.5"
                                style={{ background: "var(--surface-3)", color: "var(--signal)" }}
                                title="Run it again - a large area reruns only the pieces that did not finish"
                                onClick={async () => {
                                    setBusy("resume");
                                    try {
                                        const r = await fetch(`${base}/area/${jid}/resume`, { method: "POST" });
                                        if (!r.ok) throw new Error(`HTTP ${r.status}`);
                                        const row = { ...run, status: "running", why: undefined, count: null, when: run.when };
                                        onChange(rememberRun(row));
                                        pushRun(base, row);
                                        onError("");
                                    } catch (e) {
                                        onError(`Could not resume it: ${e.message}`);
                                    } finally {
                                        setBusy("");
                                    }
                                }}>
                            {busy === "resume" ? "…" : "Resume"}
                        </button>
                    )}
                    <button type="button" onClick={toggleLayers} disabled={!!busy}
                            className="ml-auto rounded px-1.5 py-0.5"
                            style={{ background: "var(--surface-3)", color: run.publishedAs ? "var(--text-dim)" : "var(--signal)" }}
                            title={run.publishedAs ? `Listed under ${run.publishedAs}` : "List this run under the image it was run on"}>
                        {busy === "layers" ? "…" : run.publishedAs ? "Remove from layers" : "Add to layers"}
                    </button>
                </div>
            )}
        </div>
    );
}
