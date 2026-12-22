/*
 * One document for a whole survey block.
 *
 * The per-run report answers "what did this model just find". A block
 * reviewer has a different question — "what is known about my block" — and
 * answering it with six separate emails makes them do the assembly. This
 * collects every finished run inside a block, keeps the most recent of each
 * model, and lays them out as one report.
 *
 * Runs come from the model server's own job list, not from the activity log:
 * the job list is what actually ran, carries the AOI it ran on, and survives
 * a browser that has never seen the earlier runs.
 */
import { jsPDF } from "jspdf";
import {
    CW, DIM, INK, M, MUTED, PH, TEAL,
    evidence, fitText, footer, header, heading, kpiRow, loadLogo, panel, para,
    profileCard, signoff, table, text, verdictBand, fmtArea,
} from "./runReport";
import { describeRun } from "./reportData";
import { centroidOf } from "./clipLookup";
import { clipLabel } from "../data/clipOwners";
import { gpuBase } from "./modelApi";

/* Presentation order: what is on the ground, then what changed about it.
   A reviewer reads the inventory before the deltas. */
const ORDER = ["hisup", "roadnet", "openplot", "landcover", "buildingchange", "vegchange", "waterchange"];
const LABELS = {
    hisup: "Building delineation",
    roadnet: "Road extraction",
    openplot: "Open plot detection",
    landcover: "Land-use classification",
    buildingchange: "Building change",
    vegchange: "Vegetation change",
    waterchange: "Water change & encroachment",
    parking: "Parking lot detection",
    water: "Water detection",
    waterquality: "Water quality",
    floorchange: "Building floor change",
    roadchange: "Road change",
};
const RASTER = new Set(["landcover", "buildingchange", "vegchange", "waterchange", "water", "waterquality"]);

const bottom = PH - 56;

/** Every finished job the model server still holds. */
export async function fetchJobs(limit = 400) {
    const base = gpuBase();
    if (!base) return [];
    try {
        const r = await fetch(`${base}/jobs?limit=${limit}`, { cache: "no-store" });
        if (!r.ok) return [];
        const j = await r.json();
        return Array.isArray(j) ? j : (j.jobs || []);
    } catch {
        return [];
    }
}

/* Even-odd ray cast, same test the block lookup uses. */
function inRing(ring, x, y) {
    let inside = false;
    for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
        const [xi, yi] = ring[i], [xj, yj] = ring[j];
        if (((yi > y) !== (yj > y)) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
    }
    return inside;
}
function hitsBlock(geom, pt) {
    if (!geom || !pt) return false;
    const polys = geom.type === "Polygon" ? [geom.coordinates]
        : geom.type === "MultiPolygon" ? geom.coordinates : [];
    return polys.some((rings) => inRing(rings[0], pt[0], pt[1])
        && !rings.slice(1).some((h) => inRing(h, pt[0], pt[1])));
}

/**
 * The runs that belong to a block: finished, inside it, newest of each model.
 *
 * Newest-wins rather than all-of-them because a model re-run is a correction,
 * not an additional finding, and a report that listed three building counts
 * for one block would be asking the reviewer to guess which is current.
 */
export function runsForBlock(jobs, blockGeometry) {
    const best = new Map();
    for (const j of jobs) {
        if (j.status !== "done") continue;
        const aoi = j.params?.aoi?.geometry;
        const c = aoi && centroidOf(aoi);
        if (!c || !hitsBlock(blockGeometry, c)) continue;
        const prev = best.get(j.task);
        if (!prev || (j.finished || 0) > (prev.finished || 0)) best.set(j.task, j);
    }
    /*
     * Only the models a reviewer is meant to read.
     *
     * The job table also holds internal and superseded tasks — roadnet_v2,
     * fusion, segment — whose results are not served in a form this report
     * can summarise. Listing them produced rows that said nothing except
     * "no data", which reads as a fault in the block rather than what it is:
     * a task that was never meant to appear here.
     */
    return ORDER.filter((t) => best.has(t)).map((t) => best.get(t));
}

/** Pull whatever numbers a finished job can still produce. */
export async function describeJob(job) {
    const base = gpuBase();
    const task = job.task;
    let legend = null, feats = [];

    if (RASTER.has(task)) {
        try {
            const r = await fetch(`${base}/results/${job.id}/legend`);
            if (r.ok) legend = (await r.json())?.classes || null;
        } catch { /* a job whose files were pruned still gets its counts below */ }
    } else {
        try {
            const r = await fetch(`${base}/area/${job.id}/result.geojson`);
            if (r.ok) feats = (await r.json())?.features || [];
        } catch { /* same */ }
    }

    const desc = describeRun({
        task, taskLabel: LABELS[task] || task, job,
        feats, legend, heights: null,
        geometry: job.params?.aoi?.geometry || null,
        clip: null, owner: null, imagery: [], shots: [], logo: null,
    });

    return {
        task, label: LABELS[task] || task, job, desc,
        when: job.finished ? new Date(job.finished * 1000) : null,
        gotData: !!(legend?.length || feats.length),
    };
}

/* ── the document ──────────────────────────────────────────────────────── */

/**
 * Build the block report.
 *
 * @param {object} o
 * @param {string} o.clip        block id
 * @param {string} o.owner       reviewer name, or null
 * @param {number} o.areaM2      block area
 * @param {Array}  o.sections    describeJob() results, in order
 * @param {string} o.locator     optional map capture of the block
 * @param {string} o.logo
 */
export function buildAreaReport({ clip, owner, areaM2, sections, locator, logo, district = "Ongole, Prakasam" }) {
    const doc = new jsPDF({ unit: "pt", format: "a4", compress: true });
    const when = new Date();
    const title = `${clipLabel(clip)} — survey block report`;
    const head = () => header(doc, { title, subtitle: `${district} · all models`, generatedAt: when, logo });

    let y = head();

    const dates = sections.map((s) => s.when).filter(Boolean).sort((a, b) => a - b);
    const span = dates.length
        ? (dates.length === 1 || dates[0].toDateString() === dates[dates.length - 1].toDateString()
            ? dates[0].toLocaleDateString("en-IN")
            : `${dates[0].toLocaleDateString("en-IN")} – ${dates[dates.length - 1].toLocaleDateString("en-IN")}`)
        : "—";

    y = heading(doc, "Block profile", y);
    y = profileCard(doc, y, [
        { k: "Survey block", v: clipLabel(clip), big: true },
        { k: "Assigned reviewer", v: owner || "Unassigned", big: true },
        { k: "Models run", v: String(sections.length) },
        { k: "Block area", v: fmtArea(areaM2) },
        { k: "Analysis dates", v: span },
        { k: "District", v: district },
    ]);

    /* The contents table: every model and its single headline figure, so the
       first page answers "what is known here" without turning over. */
    if (sections.length) {
        y = heading(doc, "What has been run on this block", y);
        y = table(doc, y, {
            columns: [
                { label: "Model", w: 2.3, strong: true },
                { label: "Headline result", w: 3.0 },
                { label: "Run on", w: 1.2, align: "right" },
            ],
            rows: sections.map((s) => [
                s.label,
                s.gotData ? (s.desc.verdict?.status || "—") : "result files no longer held",
                s.when ? s.when.toLocaleDateString("en-IN") : "—",
            ]),
            maxRows: 12,
        });
        /*
         * Said plainly, because the block profile above gives the block's full
         * area and each section below gives a much smaller one. A reader who
         * assumes the models covered the whole block would read every figure
         * here as a block-wide total, which none of them are.
         */
        y = para(doc,
            "Each model was run on its own area of interest drawn inside this block, not across the whole "
            + "block. The area each one covered is stated in its section below, and the figures are totals "
            + "for that area alone.",
            y, { size: 7.6, colour: DIM }) + 12;
    }

    if (locator && bottom - y > 150) {
        y = heading(doc, "Block extent", y);
        y = evidence(doc, y, [{ caption: `${clipLabel(clip)} — ${district}`, dataUrl: locator }],
                     { height: Math.min(200, bottom - y - 20) });
    }

    /* ── one section per model ── */
    for (const s of sections) {
        const kpis = s.desc.kpis || [];
        const tbl = s.desc.table;
        const rows = tbl?.rows?.length || 0;
        const need = 12 + (kpis.length ? 64 : 0) + (rows ? 18 + Math.min(rows, 8) * 17 + 12 : 0) + 40;

        if (bottom - y < need) { doc.addPage(); y = head(); }

        y = heading(doc, s.label, y);

        if (!s.gotData) {
            panel(doc, M, y, CW, 30, [244, 247, 250], 4);
            fitText(doc, `Run ${s.job.id} completed on ${s.when ? s.when.toLocaleDateString("en-IN") : "an unknown date"}, `
                       + `but its result files are no longer in storage, so no figures can be shown.`,
                    M + 12, y + 19, CW - 24, { size: 8, colour: MUTED });
            y += 44;
            continue;
        }

        if (kpis.length) y = kpiRow(doc, y, kpis);
        if (rows) y = table(doc, y, { ...tbl, maxRows: 8 });

        // The one-line finding, in smaller type than a per-run report would
        // give it: here it is one model among several.
        if (s.desc.verdict?.text) {
            y = para(doc, s.desc.verdict.text, y, { size: 7.8, colour: DIM, leading: 10.5 }) + 12;
        }

        // A second section (building height, or change per date) belongs with
        // its model, not at the end.
        const s2 = s.desc.section2;
        if (s2 && (s2.kpis?.length || s2.table?.rows?.length)) {
            const need2 = 12 + (s2.kpis?.length ? 64 : 0) + ((s2.table?.rows?.length || 0) ? 18 + Math.min(s2.table.rows.length, 7) * 17 : 0);
            if (bottom - y < need2) { doc.addPage(); y = head(); }
            y = heading(doc, `${s.label} — ${s2.title.toLowerCase()}`, y);
            if (s2.kpis?.length) y = kpiRow(doc, y, s2.kpis);
            if (s2.table?.rows?.length) y = table(doc, y, { ...s2.table, maxRows: 7 });
        }
    }

    /* ── closing ── */
    if (bottom - y < 150) { doc.addPage(); y = head(); }

    y = heading(doc, "Assessment", y);
    const withData = sections.filter((s) => s.gotData);
    y = verdictBand(doc, y, {
        status: `${withData.length} of ${sections.length} models reporting`,
        tone: withData.length === sections.length ? "info" : "warn",
        text: withData.length
            ? `This block has been analysed by ${sections.length} model${sections.length > 1 ? "s" : ""} `
              + `${span === "—" ? "" : `between ${span} `}over ${fmtArea(areaM2)}. `
              + `Each finding above is the model's own output and has not been field-verified; `
              + `the figures are a survey shortlist for inspection, not a cadastral record.`
            : `No model results are currently held for this block. Re-run the models to populate this report.`,
    });

    y = para(doc,
        `Generated automatically by the Urbanly platform. Where a model has been run more than once on this `
        + `block, only the most recent finished run is shown — a re-run corrects the earlier one rather than `
        + `adding to it. Per-model data exports are attached to the covering email.`,
        y, { size: 7.6, colour: DIM }) + 12;

    signoff(doc, Math.max(y + 10, PH - 118), { reviewer: owner });

    const pages = doc.getNumberOfPages();
    for (let p = 1; p <= pages; p++) { doc.setPage(p); footer(doc, p, pages, { runId: clipLabel(clip) }); }

    return {
        doc,
        blob: doc.output("blob"),
        filename: `urbanly_${clipLabel(clip).replace(/\s+/g, "").toLowerCase()}_block_report.pdf`,
        pages,
    };
}

export { loadLogo, LABELS };
