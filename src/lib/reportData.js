/*
 * Turn one finished model run into the shape the report and the email want.
 *
 * Every model answers a different question, so a single generic "here are
 * your numbers" page would be useless for all of them: a change run is about
 * what moved between two dates, a building run is about how many and how
 * tall, a land-cover run is about shares of an area. The per-model sections
 * below are that difference, written once.
 *
 * Nothing here invents a figure. Each number traces to the legend the server
 * returned or to the features drawn on the map, and where a quantity was not
 * measured the report says so rather than printing a zero.
 */
import { clipLabel as fmtClip } from "../data/clipOwners";
import { areaOf, centroidOf } from "./clipLookup";
import { fmtArea } from "./runReport";

/*
 * Drop features that are the same thing twice.
 *
 * Defensive, not decorative. The live feed streams each footprint as it is
 * found, and a slow link used to make the panel collect the same ones over
 * and over — 180 buildings arriving as 5,826. That is fixed at the source,
 * but this figure goes out by email to someone who will act on it and cannot
 * see the map it came from, so it is worth a few milliseconds to be sure the
 * count is of distinct objects. Keyed on the centroid at roughly centimetre
 * precision: two separate buildings never share one, and the same building
 * re-sent always does.
 */
export function dedupe(feats) {
    const seen = new Set();
    const out = [];
    for (const f of feats) {
        const c = centroidOf(f?.geometry);
        const k = c ? `${c[0].toFixed(7)},${c[1].toFixed(7)}` : null;
        if (k && seen.has(k)) continue;
        if (k) seen.add(k);
        out.push(f);
    }
    return out;
}

/* Outcome vocabulary for the two-epoch models. Water and vegetation change
   come from gpu-server/app/classchange.py: one "retained" class, one gain
   class named "gained" or "new", and the rest are ways of losing the thing.
   Building change comes from gpu-server/app/bldgchange.py and adds two words
   of its own, because it matches whole buildings rather than pixel classes:
   "persistent" is its name for retained, and "expanded" is a building that
   stood on both dates and grew.

   Which bucket a class lands in is not cosmetic. Anything not listed here
   falls through to "lost", so a class whose name is missing is reported as a
   disappearance - leaving "persistent" out would turn every surviving
   building in the area into a demolition. */
const GAIN_NAMES = new Set(["gained", "new"]);
const RETAIN_NAMES = new Set(["retained", "persistent"]);
// Stood on both dates but changed: grew, shrank, or was rebuilt on the plot.
// Counting "reduced" and "redeveloped" as lost reported every rebuilt house as
// a demolition.
const GROWTH_NAMES = new Set(["expanded", "reduced", "redeveloped"]);
const CHANGE_TASKS = new Set(["waterchange", "buildingchange", "vegchange"]);

const SUBJECT = {
    waterchange: "water",
    buildingchange: "buildings",
    vegchange: "vegetation",
};

const hex = (h) => {
    const m = /^#?([0-9a-f]{6})$/i.exec(String(h || ""));
    if (!m) return [148, 163, 184];
    const v = parseInt(m[1], 16);
    return [(v >> 16) & 255, (v >> 8) & 255, v & 255];
};

const ha = (m2) => (Number.isFinite(+m2) ? +m2 / 1e4 : null);
const n1 = (v) => (Number.isFinite(+v) ? (+v).toFixed(1) : "—");
const n2 = (v) => (Number.isFinite(+v) ? (+v).toFixed(2) : "—");

/** Classes that actually render — alpha 0 means "nothing here", not a finding. */
const visible = (legend) => (legend || []).filter((c) => c.alpha !== 0);

/* ── per-model content ─────────────────────────────────────────────────── */

function changeContent({ task, legend, areaM2, hc = null }) {
    const cls = visible(legend).filter((c) => (c.pixels ?? 0) > 0 || (c.area_m2 ?? 0) > 0);
    const subject = SUBJECT[task] || "the mapped class";

    const sum = (pred) => cls.filter(pred).reduce((s, c) => s + (c.area_m2 || 0), 0);
    const gained = sum((c) => GAIN_NAMES.has(c.name));
    const retained = sum((c) => RETAIN_NAMES.has(c.name));
    // A building that grew stood on both dates, so it belongs on both sides
    // of the before/after arithmetic — but it is still a change, and it is
    // kept separate rather than folded into "retained" so it keeps its own
    // row and its own share of the change.
    const grew = sum((c) => GROWTH_NAMES.has(c.name));
    const lost = sum((c) => !GAIN_NAMES.has(c.name) && !RETAIN_NAMES.has(c.name)
                            && !GROWTH_NAMES.has(c.name));
    const net = gained - lost;
    const before = retained + grew + lost;   // what was there on the earlier date
    const pct = before > 0 ? (net / before) * 100 : null;

    const table = {
        title: "Change by outcome",
        columns: [
            { label: "Outcome", w: 3.0 },
            { label: "Area", w: 1.3, align: "right", strong: true },
            { label: "Share of change", w: 1.7 },
        ],
        rows: [],
        barIndex: 2,
    };
    const changeTotal = gained + lost + grew;
    cls.sort((a, b) => (b.area_m2 || 0) - (a.area_m2 || 0)).forEach((c) => {
        const isChange = !RETAIN_NAMES.has(c.name);
        table.rows.push([
            { swatch: hex(c.color), label: c.label || c.name },
            `${n2(ha(c.area_m2))} ha`,
            // "Share of change" is undefined for the class that did not
            // change, so it gets a dash rather than a 0% bar.
            isChange && changeTotal > 0 ? ((c.area_m2 || 0) / changeTotal) * 100 : null,
        ]);
    });

    const dir = net > 0 ? "gain" : net < 0 ? "loss" : "no net change";
    const tone = Math.abs(pct ?? 0) < 2 ? "ok" : net < 0 ? "bad" : "warn";

    /* How much of the subject stood on each date. Not a separate measurement —
       it falls straight out of the outcome classes (what stayed plus what went
       on the earlier date; what stayed plus what arrived on the later one) —
       but it is the number a reviewer looking at the two pictures actually
       wants, and without it they are comparing photographs by eye. */
    const after = retained + grew + gained;
    const epochTotals = { before, after };

    /*
     * Height change, when the run measured it.
     *
     * It goes in the verdict rather than in a section of its own because a
     * building that gained a floor is a finding of exactly the same kind as
     * one that appeared - it is simply the one a plan-view detector cannot
     * see. The calibration and the caveat go to the method note instead: they
     * are what the finding is worth, not the finding.
     */
    const hcFinding = (() => {
        if (!hc || hc.state !== "ok") return "";
        const v = hc.verdicts || {};
        const grewN = v["vertical-growth"] || 0;
        const shrankN = v["vertical-reduction"] || 0;
        if (!grewN && !shrankN) {
            return ` No building in this area changed height by more than the `
                 + `${hc.calibration?.bar_m ?? "?"} m this pair of surfaces can resolve.`;
        }
        const bits = [];
        if (grewN) {
            bits.push(`${grewN} building${grewN > 1 ? "s" : ""} measured taller`
                + (hc.median_growth_m != null ? ` (median +${hc.median_growth_m} m` : "")
                + (hc.floors_added_est ? `, about ${hc.floors_added_est} floors added)` 
                   : hc.median_growth_m != null ? ")" : ""));
        }
        if (shrankN) bits.push(`${shrankN} measured shorter`);
        const uncN = v["reduction-unconfirmed"] || 0;
        if (uncN) bits.push(`${uncN} read shorter but are still standing (unconfirmed, not counted)`);
        return ` Of ${hc.assessed ?? 0} buildings standing on both dates, `
             + `${bits.join(" and ")} — vertical change a plan-view comparison cannot see.`;
    })();

    const hcMethod = (() => {
        if (!hc) return "";
        if (hc.state !== "ok") {
            return ` Height change was not measured for this run: ${hc.detail || hc.state}`;
        }
        const cal = hc.calibration || {};
        let t = ` Height change is measured between two elevation surfaces, not from the imagery.`;
        if (cal.state === "calibrated") {
            t += ` The ${cal.n_persistent} buildings standing on both dates differ by a median of `
               + `${cal.offset_m > 0 ? "+" : ""}${cal.offset_m} m, which is taken as the offset between `
               + `the two surfaces and removed from every delta; they scatter by ${cal.spread_m ?? "?"} m `
               + `about that, so a building is only called changed past ${cal.bar_m} m.`;
        } else if (cal.note) {
            t += ` ${cal.note.charAt(0).toUpperCase()}${cal.note.slice(1)}`;
        }
        if (hc.quantised_epochs) {
            t += " " + Object.entries(hc.quantised_epochs).map(([k, m]) =>
                `The ${k} surface only ever takes values ${m} m apart, because it was synthesised `
                + `from a storey count rather than measured, so a delta of about ${m} m may be one `
                + `step of that rather than any growth — read this comparison as floor counts `
                + `differenced, not as heights.`).join(" ");
        }
        return t;
    })();

    return {
        epochTotals,
        /* Each frame is captioned with its own total, so the picture and its
           figure travel together. */
        captionShots: (shots) => shots.map((s, i) => {
            if (shots.length < 2) return s;
            const v = i === 0 ? before : after;
            return { ...s, caption: `${s.caption} · ${subject} ${n2(ha(v))} ha` };
        }),
        section2: {
            title: `${subject} on each date`,
            kpis: [
                { label: `earlier date`, value: n2(ha(before)), unit: "ha", tone: "plain" },
                { label: `later date`, value: n2(ha(after)), unit: "ha", tone: "plain" },
                { label: "difference", value: `${net >= 0 ? "+" : "-"}${n2(Math.abs(ha(net)))}`, unit: "ha",
                  tone: net >= 0 ? "ok" : "bad" },
                { label: "change", value: pct == null ? "—" : `${pct >= 0 ? "+" : "-"}${n1(Math.abs(pct))}`,
                  unit: pct == null ? "" : "%", tone: net >= 0 ? "ok" : "bad" },
            ],
            table: null,
            note: `Each date's total is what the classifier found standing on that date inside the area drawn: `
                + `the unchanged class plus whatever was lost (earlier date) or gained (later date). The two `
                + `totals are measured on one shared grid, so they are directly comparable.`,
        },
        kpis: [
            { label: `${subject} gained`, value: n2(ha(gained)), unit: "ha", tone: "ok" },
            { label: `${subject} lost`, value: n2(ha(lost)), unit: "ha", tone: "bad" },
            { label: "unchanged", value: n2(ha(retained)), unit: "ha", tone: "plain" },
            { label: "net change", value: `${net >= 0 ? "+" : "-"}${n2(Math.abs(ha(net)))}`, unit: "ha", tone: net >= 0 ? "ok" : "bad" },
        ],
        table,
        evidenceTitle: "Evidence — the two dates compared",
        method: task === "buildingchange"
            ? `Buildings are delineated separately on each date and matched building by building, so the outcomes are `
              + `about whole buildings: new, demolished, grown, shrunk, rebuilt on the plot, or standing unchanged. `
              + `Matching allows for the two images not lining up exactly; a building found on one date and missed on `
              + `the other is checked again with a more permissive second look before it is called new or demolished, `
              + `because a missed detection and a demolition look the same. Areas are measured from the matched `
              + `footprints. Buildings found only on the drone survey, which neither satellite date resolved, are `
              + `listed as not assessed rather than as unchanged.` + hcMethod
            : `Both dates are classified by the same land-cover model and compared pixel for pixel on one shared grid, `
            + `resampled to the coarser of the two resolutions so neither date is given an artificial advantage. `
            + `A pixel is only reported as changed where the class differs on the two dates; the outcome classes above `
            + `distinguish what replaced ${subject}, because a water body built over and one that merely dried up call `
            + `for completely different action. Areas are measured from the classified raster, not estimated from counts. `
            + `Co-registration error between the two epochs sets the floor on what can honestly be called change — `
            + `features smaller than roughly two pixels across should be treated as indicative and confirmed on the imagery.` + hcMethod,
        verdict: {
            // "0.00 ha net no net change" is what the generic phrasing produced
            // when nothing moved; say it once, properly.
            status: net === 0 ? "No net change" : `${n2(Math.abs(ha(net)))} ha net ${dir}`,
            tone,
            text: pct == null
                ? `Net ${dir} of ${n2(Math.abs(ha(net)))} ha across the area analysed. `
                  + `There was no ${subject} on the earlier date to measure against, so no percentage is given.`
                  + hcFinding
                : `Across ${fmtArea(areaM2)} analysed, ${subject} shows a net ${dir} of ${n2(Math.abs(ha(net)))} ha — `
                  + `${n1(Math.abs(pct))}% of the ${n2(ha(before))} ha present on the earlier date. `
                  + `${n2(ha(gained))} ha gained against ${n2(ha(lost))} ha lost.`
                  + hcFinding,
        },
    };
}

function landcoverContent({ legend, areaM2 }) {
    const cls = visible(legend).filter((c) => (c.percent ?? 0) > 0 || (c.area_m2 ?? 0) > 0);
    const sorted = [...cls].sort((a, b) => (b.area_m2 || 0) - (a.area_m2 || 0));
    const top = sorted[0];

    return {
        kpis: [
            { label: "dominant class", value: top?.label || "—", tone: "info" },
            { label: "share", value: n1(top?.percent), unit: "%", tone: "info" },
            { label: "classes present", value: String(sorted.length), tone: "plain" },
            { label: "area classified", value: fmtArea(areaM2), tone: "plain" },
        ],
        table: {
            title: "Land cover by class",
            columns: [
                { label: "Class", w: 3.0 },
                { label: "Area", w: 1.3, align: "right", strong: true },
                { label: "Share of area", w: 1.7 },
            ],
            rows: sorted.map((c) => [
                { swatch: hex(c.color), label: c.label || c.name },
                `${n2(ha(c.area_m2))} ha`,
                c.percent ?? 0,
            ]),
            barIndex: 2,
        },
        method:
            `Classification is per pixel across the whole area drawn, so the shares above are measured rather than `
            + `sampled. Percentages are of the classified area only: pixels the model declined to label are excluded `
            + `from the denominator and reported separately, so a confident 60% is not diluted by ground the model `
            + `would not commit to. Class boundaries follow the imagery and are therefore as sharp as its ground `
            + `resolution allows — at parcel scale, confirm any boundary that matters against the image itself. `
            + `The building and road classes are not drawn by the general classifier: each comes from a detector `
            + `trained on this city for that one feature, substituted into the same per-pixel answer before the `
            + `class is decided, so buildings separate from their neighbours and carriageways follow the road `
            + `rather than the corridor around it.`,
        verdict: {
            status: `${top?.label || "—"} dominates at ${n1(top?.percent)}%`,
            tone: "info",
            text: `Of ${fmtArea(areaM2)} classified, ${top?.label || "the leading class"} accounts for `
                + `${n1(top?.percent)}% (${n2(ha(top?.area_m2))} ha), across ${sorted.length} classes present.`,
        },
    };
}

/* What the run says about its own height surface, in a reader's words. */
function heightSource(stats, feats) {
    const ep = stats?.height?.epoch || feats.find((f) => f.properties?.height_epoch)?.properties?.height_epoch;
    const copied = feats.filter((f) => String(f.properties?.measurement_quality || "").startsWith("copied_from")).length;
    if (ep === "drone22") {
        return { kind: "drone", text: `Heights are measured on the 2022 drone survey's surface and terrain models, `
            + `roof against the surveyed ground around it. That surface is on a 3 m grid, so a small roof covers only a `
            + `few of its cells and many small buildings carry no height rather than a guessed one.` };
    }
    if (ep === "sat26") {
        return { kind: "satellite", text: `Heights are read from the 2026 satellite surface model, already height above `
            + `ground, at 0.3 m. Parts of that surface were filled from the 2017 layer, which holds storey counts rather `
            + `than measurements; those pixels are set aside, so every height here is a 2026 measurement`
            + (copied ? `, and the ${copied.toLocaleString("en-IN")} buildings standing wholly on filled ground carry `
                + `no height rather than a 2017 storey count.` : `.`) };
    }
    if (ep === "sat17") {
        return { kind: "satellite", text: `Heights are read from the 2017 satellite surface, which was built from `
            + `recorded storey counts at 3.4 m a floor rather than measured: read them as floor counts, good to one `
            + `storey and no finer.` };
    }
    return { kind: null, text: "" };
}

/* The height summary from the buildings themselves, when the caller has none -
   a report built from Data logs, not from the panel that measured them. */
function heightsFromFeats(feats) {
    const hs = feats.map((f) => +f.properties?.height_m).filter((v) => Number.isFinite(v) && v > 0);
    if (!hs.length) return null;
    const bins = [0, 0, 0, 0, 0, 0];
    for (const f of feats) {
        const st = +(f.properties?.storeys ?? f.properties?.floors);
        if (Number.isFinite(st) && st >= 1) bins[Math.min(6, Math.round(st)) - 1] += 1;
    }
    return { n: feats.length, measured: hs.length, bins,
             mean_height_m: hs.reduce((a, b) => a + b, 0) / hs.length, max_height_m: Math.max(...hs) };
}

function buildingsContent({ feats, heights: given, areaM2, stats = {} }) {
    const heights = given || heightsFromFeats(feats);
    const src = heightSource(stats, feats);
    const notes = feats.map((f) => String(f.properties?.angle_note || ""));
    const turned = notes.filter((t) => t.startsWith("turned")).length;
    const squared = notes.filter((t) => t.includes(" made ")).length;
    const areas = feats.map((f) => +f.properties?.area_m2).filter((v) => Number.isFinite(v) && v > 0);
    const med = areas.length ? [...areas].sort((a, b) => a - b)[Math.floor(areas.length / 2)] : null;
    const built = areas.reduce((s, v) => s + v, 0);
    /*
     * Cover above 100% is not a dense neighbourhood, it is a fault — footprints
     * overlapping, or the same building counted twice. Report nothing rather
     * than a figure the reviewer would have to know to disbelieve. (Buildings
     * straddling the boundary are returned whole, so a few points over is
     * possible; the allowance is deliberately small.)
     */
    const raw = areaM2 > 0 ? (built / areaM2) * 100 : null;
    const cover = raw != null && raw <= 105 ? Math.min(raw, 100) : null;

    /*
     * Detection and height are reported as two separate sections.
     *
     * They are two different measurements from two different sources: the
     * footprints come from the imagery, the heights from a photogrammetric
     * surface that may not even cover the area. Mixing them into one row of
     * tiles put "376 buildings" next to "8.6 m mean" as if they carried the
     * same confidence, and hid the fact that a height is only available for
     * some of the buildings.
     */
    const sizeBands = [
        ["Under 50 m²", (a) => a < 50],
        ["50 – 100 m²", (a) => a >= 50 && a < 100],
        ["100 – 200 m²", (a) => a >= 100 && a < 200],
        ["200 – 500 m²", (a) => a >= 200 && a < 500],
        ["500 m² and over", (a) => a >= 500],
    ];
    const sizeRows = sizeBands
        .map(([label, test]) => {
            const n = areas.filter(test).length;
            return [label, String(n), areas.length ? (n / areas.length) * 100 : 0];
        })
        .filter((r) => +r[1] > 0);

    const bins = heights?.bins || [];
    const labels = ["1 storey", "2 storeys", "3 storeys", "4 storeys", "5 storeys", "6+ storeys"];
    const binTotal = bins.reduce((s, v) => s + (v || 0), 0);
    const storeyRows = bins
        .map((v, i) => [labels[i], String(v || 0), binTotal > 0 ? ((v || 0) / binTotal) * 100 : 0])
        .filter((r) => +r[1] > 0);
    if (heights && heights.measured < heights.n) {
        storeyRows.push(["Height not measured", String(heights.n - heights.measured), null]);
    }

    const measured = heights?.measured || 0;
    const heightSection = measured > 0
        ? {
            title: "Building height",
            kpis: [
                { label: "heights measured", value: `${measured.toLocaleString("en-IN")}`,
                  note: `of ${(heights.n || feats.length).toLocaleString("en-IN")} buildings`, tone: "info" },
                { label: "mean height", value: n1(heights.mean_height_m), unit: "m", tone: "plain" },
                { label: "tallest", value: n1(heights.max_height_m), unit: "m", tone: "warn" },
                { label: "typical storeys", value: binTotal ? String(bins.indexOf(Math.max(...bins)) + 1) : "—", tone: "plain" },
            ],
            table: storeyRows.length ? {
                title: "Buildings by storey count",
                columns: [
                    { label: "Storeys", w: 3.0 },
                    { label: "Buildings", w: 1.3, align: "right", strong: true },
                    { label: "Share of measured", w: 1.7 },
                ],
                rows: storeyRows, barIndex: 2,
            } : null,
            note: (src.text ? src.text + " " : "")
                + `${measured.toLocaleString("en-IN")} of ${(heights.n || feats.length).toLocaleString("en-IN")} buildings `
                + `could be measured; the rest are reported without a height rather than interpolated. Storeys are `
                + `converted from height with thresholds calibrated on the 2017 survey's recorded floor counts and `
                + `capped at four, above which the survey no longer supports a count - an estimate, not a survey of `
                + `the building.`,
        }
        : {
            title: "Building height",
            kpis: null, table: null,
            note: "No height surface covered this area, so no heights were measured. The footprint counts "
                + "above are unaffected.",
        };

    return {
        kpis: [
            { label: "buildings found", value: feats.length.toLocaleString("en-IN"), tone: "info" },
            { label: "median footprint", value: med ? Math.round(med).toLocaleString("en-IN") : "—", unit: "m²", tone: "plain" },
            { label: "total footprint", value: n2(ha(built)), unit: "ha", tone: "plain" },
            { label: "built-up cover", value: cover != null ? n1(cover) : "—", unit: "%", tone: "plain" },
        ],
        table: sizeRows.length ? {
            title: "Buildings by footprint size",
            columns: [
                { label: "Footprint", w: 3.0 },
                { label: "Buildings", w: 1.3, align: "right", strong: true },
                { label: "Share", w: 1.7 },
            ],
            rows: sizeRows, barIndex: 2,
        } : null,
        section2: heightSection,
        method:
            (src.kind === "drone"
                ? `On the drone survey, footprints come from a building delineation model fine-tuned on 36,844 Ongole `
                  + `drone buildings, used on its own. Each outline is then checked against the drone image itself: one `
                  + `turned away from its neighbours is turned to the direction of its roof edges, and a triangle, skewed `
                  + `or stair-stepped outline is rebuilt with square corners - keeping at least 92% of what was detected `
                  + `and never overlapping a neighbour`
                  + (turned || squared ? ` (${turned.toLocaleString("en-IN")} turned, ${squared.toLocaleString("en-IN")} `
                      + `squared in this result; each building says which in its angle note)` : "") + `. `
                : src.kind === "satellite"
                ? `On 30 cm satellite imagery, a delineation model finds where the buildings are and a promptable `
                  + `segmenter separates adjoining roofs, so a terrace is not counted as one building. At this resolution `
                  + `small sheds are missed and some adjoining houses still merge, so counts are lower than on the drone `
                  + `survey; built-up area is the fairer comparison between dates. `
                : ``)
            + `Footprints are delineated as individual buildings rather than as one built-up mask, so adjoining houses `
            + `sharing a wall are counted separately, and each outline is regularized to straight edges and square `
            + `corners afterwards. Areas are measured from the regularized polygon. Counts are of what the model `
            + `found: a building hidden under canopy is not in this total, and a structure straddling the boundary `
            + `is returned whole, so the footprint total can slightly exceed the area drawn. Detection and height `
            + `are reported as separate sections because they come from different sources and carry different `
            + `confidence: the footprints from the imagery, the heights from a terrain surface that may not cover `
            + `the whole area.`,
        verdict: {
            status: `${feats.length.toLocaleString("en-IN")} buildings delineated`,
            tone: "info",
            text: `${feats.length.toLocaleString("en-IN")} individual footprints across ${fmtArea(areaM2)}`
                + (med ? `, median ${Math.round(med).toLocaleString("en-IN")} m²` : "")
                + (cover != null ? `, covering ${n1(cover)}% of the area` : "") + ".",
        },
    };
}

function roadsContent({ feats, areaM2 }) {
    const lens = feats.map((f) => +f.properties?.length_m).filter((v) => Number.isFinite(v) && v > 0);
    const widths = feats.map((f) => +f.properties?.width_m).filter((v) => Number.isFinite(v) && v > 0);
    const totalKm = lens.reduce((s, v) => s + v, 0) / 1000;
    const meanW = widths.length ? widths.reduce((s, v) => s + v, 0) / widths.length : null;
    const density = areaM2 > 0 ? totalKm / (areaM2 / 1e6) : null;

    return {
        kpis: [
            { label: "segments", value: feats.length.toLocaleString("en-IN"), tone: "info" },
            { label: "network length", value: totalKm > 0 ? n2(totalKm) : "—", unit: "km", tone: "info" },
            { label: "mean width", value: meanW ? n1(meanW) : "—", unit: "m", tone: "plain" },
            { label: "density", value: density ? n1(density) : "—", unit: "km/km²", tone: "plain" },
        ],
        table: null,
        method:
            `The road surface is segmented from the imagery and then rebuilt into geometry: the raw mask is `
            + `skeletonized to a centreline, width is measured across it, and fragments broken by tree canopy or `
            + `shadow are bridged where the two ends point at each other. What is exported is therefore a connected `
            + `network with a width per segment, not a blob of road-coloured pixels. Length is measured along the `
            + `centreline. A road fully under canopy for its whole length cannot be recovered and will be absent. `
            + `The detector was retrained on this city's own 2017 and 2026 satellite imagery alongside the drone `
            + `survey, which matters most for the older imagery: on held-out ground its agreement with surveyed `
            + `road rose from 0.57 to 0.70 on 2017 and from 0.84 to 0.88 on 2026, so a road absent from a 2017 `
            + `result is now far more likely to be genuinely absent than merely unseen.`,
        verdict: {
            status: totalKm > 0 ? `${n2(totalKm)} km of road network` : `${feats.length} segments extracted`,
            tone: "info",
            text: `${feats.length.toLocaleString("en-IN")} segments across ${fmtArea(areaM2)}`
                + (totalKm > 0 ? `, totalling ${n2(totalKm)} km` : "")
                + (density ? ` at ${n1(density)} km per km²` : "") + ".",
        },
    };
}

function plotsContent({ feats, areaM2 }) {
    const areas = feats.map((f) => +f.properties?.area_m2).filter((v) => Number.isFinite(v) && v > 0);
    const total = areas.reduce((s, v) => s + v, 0);
    const med = areas.length ? [...areas].sort((a, b) => a - b)[Math.floor(areas.length / 2)] : null;

    return {
        kpis: [
            { label: "open plots", value: feats.length.toLocaleString("en-IN"), tone: "info" },
            { label: "total vacant area", value: n2(ha(total)), unit: "ha", tone: "info" },
            { label: "median plot", value: med ? Math.round(med).toLocaleString("en-IN") : "—", unit: "m²", tone: "plain" },
            { label: "share of area", value: areaM2 > 0 ? n1((total / areaM2) * 100) : "—", unit: "%", tone: "plain" },
        ],
        table: null,
        method:
            `Open plots are detected as individual parcels rather than as a vacant-land mask, so two adjacent empty `
            + `plots are two results and not one. Detection is tuned to the parcel scale the model was trained at, and `
            + `slivers below roughly 120 m² are discarded as artefacts rather than reported as plots. Validation on `
            + `held-out tiles recorded 76% recall and 63% precision at this threshold; the project's own review found `
            + `most apparent false positives were vacant ground that had simply never been labelled, so precision in `
            + `the field is likely better than that figure. Treat the count as a survey shortlist, not a cadastral record.`,
        verdict: {
            status: `${feats.length.toLocaleString("en-IN")} open plots identified`,
            tone: "info",
            text: `${feats.length.toLocaleString("en-IN")} vacant parcels totalling ${n2(ha(total))} ha`
                + (areaM2 > 0 ? `, ${n1((total / areaM2) * 100)}% of the ${fmtArea(areaM2)} analysed` : "") + ".",
        },
    };
}

function countBy(feats, key) {
    const by = new Map();
    for (const f of feats) {
        const k = String(f.properties?.[key] || "").toLowerCase();
        if (k) by.set(k, (by.get(k) || 0) + 1);
    }
    return by;
}

function parkingContent({ feats, areaM2 }) {
    const areas = feats.map((f) => +f.properties?.area_m2).filter((v) => Number.isFinite(v) && v > 0);
    const total = areas.reduce((s, v) => s + v, 0);
    const big = areas.length ? Math.max(...areas) : null;
    return {
        kpis: [
            { label: "parking lots", value: feats.length.toLocaleString("en-IN"), tone: "info" },
            { label: "total area", value: n2(ha(total)), unit: "ha", tone: "info" },
            { label: "largest", value: big ? Math.round(big).toLocaleString("en-IN") : "—", unit: "m²", tone: "plain" },
            { label: "area analysed", value: fmtArea(areaM2), tone: "plain" },
        ],
        table: null,
        method: `Parking lots are found on the drone survey only - at 30 cm a satellite image cannot show the parked `
            + `vehicles that make a lot a lot. A paved area is reported only where vehicles are seen parked on it, so `
            + `an empty forecourt is not counted, and lots under trees or roofs are missed.`,
        verdict: {
            status: `${feats.length.toLocaleString("en-IN")} parking lots`,
            tone: "info",
            text: `${feats.length.toLocaleString("en-IN")} parking lots totalling ${n2(ha(total))} ha across ${fmtArea(areaM2)}.`,
        },
    };
}

function waterContent({ feats, legend, areaM2 }) {
    const w = (visible(legend) || []).find((c) => c.name === "water");
    const waterM2 = w?.area_m2 ?? feats.reduce((s, f) => s + (+f.properties?.area_m2 || 0), 0);
    return {
        kpis: [
            { label: "water area", value: n2(ha(waterM2)), unit: "ha", tone: "info" },
            { label: "water bodies", value: feats.length ? feats.length.toLocaleString("en-IN") : "—", tone: "info" },
            { label: "share of area", value: areaM2 > 0 ? n1((waterM2 / areaM2) * 100) : "—", unit: "%", tone: "plain" },
            { label: "area analysed", value: fmtArea(areaM2), tone: "plain" },
        ],
        table: null,
        method: `Water is classified per pixel by the land-cover model and drawn as one outline per water body. `
            + `Tanks, ponds and channels are found where open water shows on the image; a dry tank bed, water under `
            + `weed or a channel narrower than a few pixels reads as ground, so seasonal water depends on the date the `
            + `image was taken.`,
        verdict: {
            status: `${n2(ha(waterM2))} ha of water`,
            tone: "info",
            text: `${n2(ha(waterM2))} ha of open water`
                + (feats.length ? ` in ${feats.length.toLocaleString("en-IN")} water bodies` : "")
                + ` across ${fmtArea(areaM2)}.`,
        },
    };
}

function waterQualityContent({ legend, areaM2, stats = {} }) {
    const cls = visible(legend).filter((c) => (c.area_m2 ?? 0) > 0 || (c.percent ?? 0) > 0);
    const total = cls.reduce((s, c) => s + (c.area_m2 || 0), 0);
    const date = stats.date || stats.sentinel_date || null;
    return {
        kpis: [
            { label: "water graded", value: n2(ha(total)), unit: "ha", tone: "info" },
            { label: "grades present", value: String(cls.length), tone: "plain" },
            { label: "Sentinel-2 pass", value: date || "—", tone: "plain" },
            { label: "area analysed", value: fmtArea(areaM2), tone: "plain" },
        ],
        table: cls.length ? {
            title: "Water by grade",
            columns: [
                { label: "Grade", w: 3.0 },
                { label: "Area", w: 1.3, align: "right", strong: true },
                { label: "Share of water", w: 1.7 },
            ],
            rows: cls.map((c) => [
                { swatch: hex(c.color), label: c.label || c.name },
                `${n2(ha(c.area_m2))} ha`,
                total > 0 ? ((c.area_m2 || 0) / total) * 100 : 0,
            ]),
            barIndex: 2,
        } : null,
        method: `The water is found first on this host's own imagery; its turbidity and chlorophyll are then read from `
            + `Sentinel-2 at 10 m for the pass shown, and graded on a five-step scale. These are optical indicators - how `
            + `turbid and how green the water looks - not a laboratory water quality index: they say nothing about `
            + `dissolved oxygen, coliform or pH. A water body narrower than about two Sentinel-2 pixels is not graded.`,
        verdict: cls.length ? {
            status: `${n2(ha(total))} ha of water graded`,
            tone: "info",
            text: `${n2(ha(total))} ha of water graded across ${cls.length} grades`
                + (date ? ` from the Sentinel-2 pass of ${date}` : "") + `.`,
        } : {
            status: "No water graded",
            tone: "warn",
            text: `No water could be graded in this area - either none was found, or no clear Sentinel-2 pass covered it.`,
        },
    };
}

const FLOOR_LABELS = {
    "vertical-growth": "Floors added",
    "possible-removal": "Possibly removed or lowered",
    consistent: "Consistent with the 2017 record",
    unassessed: "Not assessed",
};

function floorChangeContent({ feats, stats = {} }) {
    const by = countBy(feats.map((f) => ({ properties: { layer: f.properties?.layer || f.properties?.verdict } })), "layer");
    const n = (k) => by.get(k) || 0;
    const assessed = n("vertical-growth") + n("possible-removal") + n("consistent");
    const reasons = countBy(feats.filter((f) => (f.properties?.layer || f.properties?.verdict) === "unassessed"), "note");
    const copied = [...reasons.entries()].filter(([k]) => k.includes("copy of")).reduce((s, [, v]) => s + v, 0);
    const later = stats.epoch_b?.name ? `the ${stats.epoch_b.name}` : "the later elevation survey";
    return {
        kpis: [
            { label: "surveyed buildings", value: feats.length.toLocaleString("en-IN"), tone: "plain" },
            { label: "assessed", value: assessed.toLocaleString("en-IN"), tone: "info" },
            { label: "floors added", value: n("vertical-growth").toLocaleString("en-IN"), tone: "warn" },
            { label: "possibly removed", value: n("possible-removal").toLocaleString("en-IN"), tone: "bad" },
        ],
        table: {
            title: "Surveyed buildings by finding",
            columns: [
                { label: "Finding", w: 3.0 },
                { label: "Buildings", w: 1.3, align: "right", strong: true },
                { label: "Share", w: 1.7 },
            ],
            rows: ["vertical-growth", "possible-removal", "consistent", "unassessed"].filter((k) => n(k) > 0)
                .map((k) => [FLOOR_LABELS[k], n(k).toLocaleString("en-IN"), feats.length ? (n(k) / feats.length) * 100 : 0]),
            barIndex: 2,
        },
        method: `Each building in the 2017 municipal survey keeps its recorded floor count, and its height is measured `
            + `on ${later}. A building is called grown only where that height is an outlier for its recorded floor `
            + `class, and possibly removed where nothing stands above ground; everything else is consistent. `
            + `A building is not assessed where the survey holds no floor count, too few height pixels fall on it, or `
            + `the later surface there is not a new measurement`
            + (copied ? ` - ${copied.toLocaleString("en-IN")} buildings stand wholly on parts of the 2026 surface that `
                + `were filled from the 2017 storey layer, so comparing them would compare 2017 with itself.` : `.`),
        verdict: {
            status: `${n("vertical-growth").toLocaleString("en-IN")} buildings with floors added`,
            tone: n("vertical-growth") ? "warn" : "ok",
            text: `Of ${feats.length.toLocaleString("en-IN")} surveyed buildings, ${assessed.toLocaleString("en-IN")} could be `
                + `compared: ${n("vertical-growth").toLocaleString("en-IN")} show floors added and `
                + `${n("possible-removal").toLocaleString("en-IN")} may have been removed or lowered.`
                + (n("unassessed") ? ` ${n("unassessed").toLocaleString("en-IN")} could not be assessed.` : ""),
        },
    };
}

function roadChangeContent({ feats }) {
    const km = {};
    for (const f of feats) {
        const l = String(f.properties?.layer || "");
        if (!l.endsWith("_centrelines")) continue;
        const k = l.replace("_roads_centrelines", "");
        km[k] = (km[k] || 0) + (+f.properties?.length_m || 0) / 1000;
    }
    const v = (k) => km[k] || 0;
    const gained = v("new") + v("extended") + v("widened");
    const names = { new: "New road", extended: "Road extended", widened: "Road widened", demolished: "Road gone" };
    return {
        kpis: [
            { label: "new road", value: n1(v("new")), unit: "km", tone: "ok" },
            { label: "extended", value: n1(v("extended")), unit: "km", tone: "ok" },
            { label: "widened", value: n1(v("widened")), unit: "km", tone: "ok" },
            { label: "gone", value: n1(v("demolished")), unit: "km", tone: "bad" },
        ],
        table: Object.keys(km).length ? {
            title: "Road change by kind",
            columns: [
                { label: "Change", w: 3.0 },
                { label: "Length", w: 1.3, align: "right", strong: true },
                { label: "Share", w: 1.7 },
            ],
            rows: ["new", "extended", "widened", "demolished"].filter((k) => km[k])
                .map((k) => [names[k], `${n1(km[k])} km`, (km[k] / (gained + v("demolished"))) * 100]),
            barIndex: 2,
        } : null,
        method: `The road network is extracted on each date and the two networks are compared segment by segment, `
            + `measured along the centreline: a road on the later date only is new, one that continues further is `
            + `extended, one measured wider is widened, and one on the earlier date only is gone. Roads under tree `
            + `cover on either date can read as a change that did not happen, so check a short isolated finding on `
            + `the image.`,
        verdict: {
            status: `${n1(gained)} km gained, ${n1(v("demolished"))} km gone`,
            tone: gained >= v("demolished") ? "ok" : "warn",
            text: `${n1(v("new"))} km of new road, ${n1(v("extended"))} km extended and ${n1(v("widened"))} km widened, `
                + `against ${n1(v("demolished"))} km no longer found.`,
        },
    };
}

function genericContent({ feats, layerCounts, areaM2, label }) {
    return {
        kpis: [
            { label: "features found", value: feats.length.toLocaleString("en-IN"), tone: "info" },
            { label: "classes", value: String(layerCounts.length || 1), tone: "plain" },
            { label: "area analysed", value: fmtArea(areaM2), tone: "plain" },
        ],
        table: layerCounts.length ? {
            title: "Features by class",
            columns: [
                { label: "Class", w: 3.1 },
                { label: "Count", w: 1.1, align: "right", strong: true },
                { label: "Share", w: 1.8 },
            ],
            rows: layerCounts.map(([name, n]) => [
                name, String(n), feats.length > 0 ? (n / feats.length) * 100 : 0,
            ]),
            barIndex: 2,
        } : null,
        method: `${label} run over the area drawn, at the finest imagery covering it. Every figure above is `
            + `counted from the features the model returned inside the area boundary.`,
        verdict: {
            status: `${feats.length.toLocaleString("en-IN")} features`,
            tone: "info",
            text: `${label} returned ${feats.length.toLocaleString("en-IN")} features across ${fmtArea(areaM2)}.`,
        },
    };
}

/* ── assembly ──────────────────────────────────────────────────────────── */

/**
 * Describe a finished run.
 *
 * @param {object} o
 * @param {string} o.task         model id, e.g. "buildingchange"
 * @param {string} o.taskLabel    human label from the server's task list
 * @param {object} o.job          the finished job ({ id, elapsed_s, ... })
 * @param {Array}  o.feats        GeoJSON features drawn on the map
 * @param {Array}  o.legend       class legend from the server, if a raster task
 * @param {object} o.heights      height summary, if measured
 * @param {object} o.geometry     the AOI geometry (4326)
 * @param {string} o.clip         resolved survey block id
 * @param {string} o.owner        the block's reviewer
 * @param {Array}  o.imagery      [{ label, role }] the epochs used
 * @param {Array}  o.shots        [{ caption, dataUrl }] map captures
 * @param {object} o.extraShot    optional third capture for the overlay page
 */
export function describeRun(o) {
    const {
        task, taskLabel, job, feats: rawFeats = [], legend = null, heights = null,
        geometry = null, clip = null, owner = null, imagery = [], shots = [],
        extraShot = null, logo = null, district = "Ongole, Prakasam",
    } = o;

    const feats = dedupe(rawFeats);
    const areaM2 = geometry ? areaOf(geometry) : 0;
    const label = taskLabel || task;

    const layerCounts = (() => {
        const by = new Map();
        for (const f of feats) {
            const l = String(f.properties?.layer || "").toLowerCase();
            if (l) by.set(l, (by.get(l) || 0) + 1);
        }
        return [...by.entries()].sort((a, b) => b[1] - a[1]);
    })();

    const stats = job?.stats || {};
    let content;
    if (CHANGE_TASKS.has(task)) content = changeContent({ task, legend, areaM2, hc: stats.height_change });
    else if (task === "landcover") content = landcoverContent({ legend, areaM2 });
    else if (task === "hisup") content = buildingsContent({ feats, heights, areaM2, stats });
    else if (task === "roadnet" || task === "roadnet_v2") content = roadsContent({ feats, areaM2 });
    else if (task === "openplot") content = plotsContent({ feats, areaM2 });
    else if (task === "parking") content = parkingContent({ feats, areaM2 });
    else if (task === "water") content = waterContent({ feats, legend, areaM2 });
    else if (task === "waterquality") content = waterQualityContent({ legend, areaM2, stats });
    else if (task === "floorchange") content = floorChangeContent({ feats, stats });
    else if (task === "roadchange") content = roadChangeContent({ feats });
    else content = genericContent({ feats, layerCounts, areaM2, label });

    const epochs = imagery.filter(Boolean);
    /* "Ongole satellite 2017 → Ongole satellite 2026" is twice as long as the
       card column it has to sit in, and almost all of it is the same words
       twice. Dropping the shared opening words keeps what distinguishes the
       two dates, which is the only part a reader needs. */
    const epochLine = (() => {
        if (epochs.length < 2) return epochs[0]?.label || "finest imagery covering the area";
        const a = String(epochs[0].label).split(/\s+/);
        const b = String(epochs[1].label).split(/\s+/);
        let i = 0;
        while (i < a.length - 1 && i < b.length - 1 && a[i] === b[i]) i++;
        const shared = a.slice(0, i).join(" ");
        const tailA = a.slice(i).join(" ");
        const tailB = b.slice(i).join(" ");
        return shared ? `${shared} ${tailA} → ${tailB}` : `${tailA} → ${tailB}`;
    })();

    const runId = job?.id || "—";
    const generatedAt = new Date().toISOString();

    return {
        /* identity */
        runId, task, title: `${label} — run report`,
        subtitle: `${fmtClip(clip)} · ${district}`,
        filename: `urbanly_${task}_${fmtClip(clip).replace(/\s+/g, "").toLowerCase()}_${runId}.pdf`,
        generatedAt, logo, reviewer: owner,

        /* the grey card */
        profile: [
            { k: "Survey block", v: fmtClip(clip), big: true },
            { k: "Assigned reviewer", v: owner || "Unassigned", big: true },
            { k: "Model", v: label },
            { k: "Imagery", v: epochLine },
            { k: "Area analysed", v: fmtArea(areaM2) },
            { k: "Run reference", v: runId },
        ],

        /* model-specific */
        kpis: content.kpis,
        table: content.table,
        section2: content.section2 || null,
        method: content.method,
        verdict: content.verdict,
        evidenceTitle: content.evidenceTitle || "Evidence — result over the imagery",
        // Captions carry each frame's own figure, so a reader comparing the
        // two pictures does not have to hold the numbers in their head.
        shots: content.captionShots ? content.captionShots(shots) : shots,
        extraShot,

        note: `Generated automatically by the Urbanly platform on completion of run ${runId}`
            + `${job?.elapsed_s ? ` (${Math.round(job.elapsed_s)} s)` : ""}. `
            + `Figures are the model's own output over the area drawn and have not been field-verified. `
            + `Vector and raster exports of this result are attached to the covering email.`,

        /* for the email body */
        areaLabel: fmtArea(areaM2),
        clipLabel: fmtClip(clip),
        modelLabel: label,
        emailStats: content.kpis.slice(0, 4).map((k) => ({
            label: k.label, value: k.value, unit: k.unit || "",
        })),
    };
}
