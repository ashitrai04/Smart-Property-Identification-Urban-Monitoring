/*
 * The SOP's attribute table, for any feature the platform reports.
 *
 * Section 6 of the SOP, "Automated Geometry Attribute Assignment", says that
 * once a new polygon is generated the system should automatically populate
 * relevant attributes, and gives sixteen of them in a two-column table:
 * the attribute, and the source or method it should come from. This module is
 * that table, in the SOP's own order and its own words, with a reader for each
 * row that knows every field name the server might answer it under.
 *
 * Why it is one module rather than a block in each panel: the table was shown
 * for a building delineation run and nothing else, so clicking a land-cover
 * patch, an open plot, a water change or a stretch of road damage gave a
 * handful of ad-hoc rows and no indication of which SOP attributes the run had
 * answered and which it had not. The same table now renders for every task, and
 * a row the run cannot answer is reported as unanswered with the reason, rather
 * than silently omitted or shown as a dash.
 *
 * Three rules, and they are the whole point:
 *
 *   1. Nothing here invents a value. Every reader reads a field the server
 *      wrote. Where a model produced no confidence, the row says no confidence
 *      was produced - it does not derive one from something else and present it
 *      as the model's.
 *
 *   2. A value that is our reading of the data, rather than a specified field,
 *      says so. Property ID is the one such row: the issued data model has no
 *      PROPERTY_ID, and the ten-digit assessment number in REMARKS appears to
 *      be it, but that is our reading and not a specification, so it is labelled
 *      as the assessment number and never as a confirmed Property ID.
 *
 *   3. The "Source / Method" column is the SOP's text, verbatim. It names a
 *      method, never an implementation.
 */

const esc = (s) =>
    String(s).replace(/[&<>"]/g, (c) =>
        ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

/** A field that is present and not blank. Zero and false are values. */
const has = (v) => v !== undefined && v !== null && v !== "" && v !== "nan";

/*
 * A number, or null when there isn't one.
 *
 * The null check is not redundant: Number(null) is 0, Number("") is 0 and
 * Number(false) is 0, so without it every absent numeric field arrived here
 * as a real zero. That is how a footprint the height server returned
 * ground_elev_m: null for showed "Ground: 0.00 m" - a reading at sea level,
 * invented out of a missing value - and how an unmatched building reported a
 * recorded footprint of 0 m². Caught by measuring a real 2017 footprint,
 * which has no ground elevation because an nDSM has no separate ground model.
 */
const num = (v) => {
    if (v === null || v === undefined || v === "" || typeof v === "boolean") {
        return null;
    }
    const n = Number(v);
    return Number.isFinite(n) ? n : null;
};

/** `true` whether the server sent a boolean, a string or 0/1. */
const flag = (v) => v === true || v === "true" || v === 1 || v === "1";

/*
 * `true` when the elevation surface produced nothing usable for this footprint,
 * whatever the height fields happen to hold.
 *
 * Three footprints in the 2026 run came back at 0.0 m with quality
 * `below_min_height` and still carried a storey count of 1 - the estimator's
 * floor, not a reading. Rendered as "1 storey", "0.00 m", or "1 floor derived
 * from the measured height", that is a guess wearing a measurement's clothes.
 * One predicate so the height row, the floor count and the findings all agree
 * about it rather than each deciding separately.
 *
 * `rough` is deliberately not here: an uneven roof still produced a real
 * height, and the findings flag the roughness on its own.
 */
const unmeasured = (p) => num(p.height_m) === 0
    || ["below_min_height", "no_dsm", "low_pixels"]
        .includes(p.quality || p.measurement_quality);

/*
 * The epoch keys the elevation surveys and imagery are labelled with, in
 * words. A popup saying "sat17" is naming a file; one saying "2017 satellite"
 * is naming a survey, which is what the Source Date row is for.
 */
const EPOCH_LABEL = {
    sat17: "2017 satellite",
    drone22: "2022 drone survey",
    sat26: "2026 satellite",
    survey_2017: "2017 field survey",
};

export const epochLabel = (k) =>
    (k && EPOCH_LABEL[k]) || (has(k) ? String(k) : null);

/*
 * How a change run describes what happened. The server's own vocabulary, from
 * gpu-server/app/bldgchange.py and changehisup.py.
 */
const CHANGE_LABEL = {
    new: "newly built",
    NEW_CONSTRUCTION: "newly built",
    demolished: "demolished",
    DEMOLISHED: "demolished",
    expanded: "footprint extended",
    EXPANDED: "footprint extended",
    reduced: "footprint shrank",
    REDUCED: "footprint shrank",
    redeveloped: "plot redeveloped",
    REDEVELOPED: "plot redeveloped",
    unchanged: "no change",
    PERSISTENT: "no change",
};

/*
 * Construction status, as section 6 asks for it: the SOP pairs the row with
 * "Change detection", so the status is read off what a change run concluded,
 * and off the municipal record where a detection run matched one.
 */
const STATUS_FROM_CHANGE = {
    new: "newly constructed since the earlier survey",
    NEW_CONSTRUCTION: "newly constructed since the earlier survey",
    demolished: "no longer standing",
    DEMOLISHED: "no longer standing",
    expanded: "standing, extended since the earlier survey",
    EXPANDED: "standing, extended since the earlier survey",
    reduced: "standing, smaller than the earlier survey",
    REDUCED: "standing, smaller than the earlier survey",
    redeveloped: "standing, rebuilt on a re-divided plot",
    REDEVELOPED: "standing, rebuilt on a re-divided plot",
    unchanged: "standing, unchanged since the earlier survey",
    PERSISTENT: "standing, unchanged since the earlier survey",
};

/** The ward, under any of the three field names the layers use for it. */
const readWard = (p) => {
    const no = has(p.WARD_NO) ? p.WARD_NO : null;
    const id = has(p.WARD_ID) ? p.WARD_ID : (has(p.WRD_ID) ? p.WRD_ID : null);
    if (no !== null && id !== null && String(no) !== String(id)) {
        return `${no} (${id})`;
    }
    if (no !== null) return String(no);
    if (id !== null) return String(id);
    return null;
};

/*
 * The sixteen rows of the SOP's table, in its order.
 *
 * `method` is the SOP's Source/Method cell, verbatim.
 * `read(p)` returns the value as a string, or null when the run did not
 *     produce it.
 * `absent(p)` returns why, for a row that read null - so the footer can say
 *     "no roof-type model" rather than leaving a reader to guess whether the
 *     attribute failed or was never applicable.
 */
export const SOP_ATTRIBUTES = [
    {
        id: "geometry",
        label: "Polygon Geometry",
        method: "AI extraction",
        read: (p) => {
            const a = num(p.area_m2);
            const l = num(p.length_m);
            const parts = [];
            if (a !== null) parts.push(`${a.toLocaleString()} m²`);
            if (l !== null) parts.push(`${l.toFixed(1)} m long`);
            const v = num(p.n_vertices);
            if (v !== null) parts.push(`${v} vertices`);
            // A feature always has geometry - it is the thing that was
            // clicked - so this row is answered even when neither a measured
            // area nor a length came with it.
            return parts.length ? parts.join(" · ") : "extracted";
        },
    },
    {
        id: "parcel_id",
        label: "Parcel ID",
        method: "Spatial intersection",
        read: (p) => (has(p.PCL_ID) ? String(p.PCL_ID) : null),
        absent: (p) =>
            has(p.BLD_ID)
                ? "this footprint matched no surveyed parcel; a parcel id taken "
                  + "from a neighbour would assert that two buildings share one"
                : "parcels are assigned to buildings; this is not a building",
    },
    {
        id: "property_id",
        label: "Property ID",
        method: "Spatial relationship",
        read: (p) => {
            if (has(p.PROPERTY_ID)) return String(p.PROPERTY_ID);
            // Our reading of the data, labelled as such - see the note at the
            // top of this file. Only a bare ten-digit number qualifies.
            const r = has(p.REMARKS) ? String(p.REMARKS).trim() : "";
            if (/^\d{10}$/.test(r)) return `${r} (assessment no.)`;
            return null;
        },
        absent: () =>
            "the issued data model has no Property ID field; where the record "
            + "carries a ten-digit assessment number it is shown here instead",
    },
    {
        id: "building_id",
        label: "Building ID",
        method: "AI/database linkage",
        read: (p) => {
            if (!has(p.BLD_ID)) return null;
            const id = String(p.BLD_ID);
            // Whether it is the ULB's number or one the platform minted is the
            // single most important thing about a building id here, so it is
            // never shown bare.
            if (has(p.matched_bld_id) && String(p.matched_bld_id) === id) {
                return `${id} · the ULB's own number`;
            }
            return `${id} · minted, no surveyed record at this footprint`;
        },
        absent: () => "building ids are assigned to buildings; this is not one",
    },
    {
        id: "ulb",
        label: "ULB",
        method: "Administrative boundary",
        read: (p) => {
            const name = has(p.ulb_name) ? String(p.ulb_name) : null;
            const code = has(p.ULB_CODE) ? String(p.ULB_CODE) : null;
            if (name && code) return `${name} (${code})`;
            return name || code;
        },
    },
    {
        id: "ward",
        label: "Ward",
        method: "Spatial intersection",
        read: readWard,
        absent: () =>
            "no surveyed building near enough to read a ward from, and no ward "
            + "boundary layer on this server",
    },
    {
        id: "locality",
        label: "Locality",
        method: "Spatial intersection",
        read: (p) => {
            const n = has(p.LOCALITY) ? String(p.LOCALITY) : null;
            const c = has(p.LOC_CODE) ? String(p.LOC_CODE) : null;
            if (n && c) return `${n} (${c})`;
            return n || c;
        },
    },
    {
        id: "land_use",
        label: "Land Use",
        method: "AI classification",
        read: (p) => {
            // The issued code, where a building carries one.
            if (has(p.LU_CODE)) {
                const det = has(p.LUSE_DET) ? String(p.LUSE_DET) : "";
                return det ? `${p.LU_CODE} · ${det}` : String(p.LU_CODE);
            }
            // Otherwise the class the land-cover or segmentation run gave it,
            // which is this row's answer for a feature that is not a building.
            if (has(p.class)) return String(p.class);
            if (has(p.class_name)) return String(p.label || p.class_name);
            return null;
        },
        absent: () => "no recorded use at this feature and no class assigned",
    },
    {
        id: "height",
        label: "Building Height",
        method: "DSM/LiDAR/3D source",
        read: (p) => {
            const h = num(p.height_m);
            // An unmeasured footprint falls through to absent(), which names
            // the reason, instead of reporting the estimator's floor as a fact.
            if (h !== null && !unmeasured(p)) {
                /*
                 * Floors, not metres, where the surface says so.
                 *
                 * The 2017 satellite nDSM takes twelve distinct values, every
                 * one a multiple of 3.4 m, because it was synthesised from a
                 * storey count rather than derived from stereo. "6.80 m" off
                 * that surface is not a measurement to two decimals - it is
                 * "2 storeys" with a unit it did not earn, and shown to a
                 * reviewer it invites a precision the data cannot support.
                 *
                 * Which surfaces read as floors is the server's call, carried
                 * on the feature as `height_report_as`. Deciding it here
                 * would put a rule about elevation data back in the browser,
                 * which is exactly the mistake that made every satellite run
                 * report "no heights" while the surface sat on disk.
                 */
                const st = num(p.storeys) ?? num(p.TFLOR) ?? num(p.floors);
                if (p.height_report_as === "floors" && st !== null) {
                    const word = st === 1 ? "storey" : "storeys";
                    const ep = epochLabel(p.height_epoch);
                    return `${st} ${word}${ep ? ` · from the ${ep}` : ""}`;
                }
                const src = p.height_source === "dtm"
                    ? "ground from the surveyed DTM"
                    : (has(p.height_source) ? "ground estimated around it" : null);
                return src ? `${h.toFixed(2)} m · ${src}` : `${h.toFixed(2)} m`;
            }
            // A change feature carries one height per date instead of one.
            const t1 = num(p.height_t1_m), t2 = num(p.height_t2_m);
            if (t1 !== null || t2 !== null) {
                const a = t1 === null ? "not measured"
                    : `${t1.toFixed(2)} m`;
                const b = t2 === null ? "not measured"
                    : `${t2.toFixed(2)} m`;
                const la = epochLabel(p.height_epoch_t1) || "earlier";
                const lb = epochLabel(p.height_epoch_t2) || "later";
                return `${a} (${la}) → ${b} (${lb})`;
            }
            return null;
        },
        absent: (p) => {
            const q = p.quality || p.measurement_quality;
            return ({
                no_dsm: "outside the coverage of every elevation survey",
                low_pixels: "too few pixels under this footprint to measure",
                below_min_height: "below the minimum building height",
                rough: "roof too uneven to measure - tree overhang, or two "
                    + "buildings merged",
                no_ground: "no ground level could be established here",
            }[q]) || (has(p.BLD_ID)
                ? "this run did not measure heights"
                : "heights are measured on buildings; this is not one");
        },
    },
    {
        id: "floors",
        label: "Floors",
        method: "AI/derived/authoritative data",
        read: (p) => {
            // The issued count first: for a matched footprint it is the
            // surveyed figure, which outranks anything derived.
            if (has(p.TFLOR) && !(unmeasured(p) && !has(p.matched_bld_id))) {
                // Don't call a quantised nDSM's height "measured": on the 2017
                // surface the storey count IS the source, not a derivation.
                const how = has(p.matched_bld_id)
                    ? " · as surveyed"
                    : has(p.height_step_m)
                        ? ` · read off a surface built in ${p.height_step_m} m steps`
                        : " · derived from the measured height";
                return `${p.TFLOR}${how}`;
            }
            if (has(p.floor_label)) return String(p.floor_label);
            if (has(p.floors)) return String(p.floors);
            const d = num(p.floor_delta_est);
            if (d !== null && d !== 0) return `${d > 0 ? "+" : ""}${d} storeys`;
            return null;
        },
        absent: () => "no surveyed floor count, and no height good enough to derive one",
    },
    {
        id: "roof_type",
        label: "Roof Type",
        method: "AI classification",
        read: (p) => (has(p.roof_type) ? String(p.roof_type) : null),
        // Stated plainly rather than left blank: this is a known gap, not a
        // failure of this run, and it is the same on every feature.
        absent: () =>
            "not produced by this platform - no roof-type model, and no "
            + "labelled roof-type data for this city to train or check one against",
    },
    {
        id: "construction_status",
        label: "Construction Status",
        method: "Change detection",
        read: (p) => {
            const t = p.change_type || p.change;
            if (has(t) && STATUS_FROM_CHANGE[t]) return STATUS_FROM_CHANGE[t];
            if (has(p.record_match)) return String(p.record_match);
            return null;
        },
        absent: () => "no change comparison covers this feature",
    },
    {
        id: "construction_date",
        label: "Construction Date/Period",
        method: "Temporal imagery",
        read: (p) => {
            if (has(p.built_year_est)) {
                return `${p.built_year_est} · the ULB's estimated build year`;
            }
            // A change run brackets it between the two dates it compared,
            // which is the best temporal imagery can say.
            const t = p.change_type || p.change;
            if (t === "new" || t === "NEW_CONSTRUCTION") {
                const a = epochLabel(p.height_epoch_t1) || has(p.epoch_a) && String(p.epoch_a);
                const b = epochLabel(p.height_epoch_t2) || has(p.epoch_b) && String(p.epoch_b);
                if (a && b) return `between ${a} and ${b}`;
                return "since the earlier survey";
            }
            return null;
        },
        absent: (p) => {
            const a = epochLabel(p.height_epoch_t1) || epochLabel(p.epoch_a);
            const b = epochLabel(p.height_epoch_t2) || epochLabel(p.epoch_b);
            if (a && b) {
                // The run DID compare two dates; this feature simply is not a
                // new build, so those dates bracket nothing about when it was
                // put up. Saying "this run compared none" here was false.
                return `this feature was already standing in the ${a}, so the `
                    + `comparison with the ${b} brackets no construction date`;
            }
            return "derivable only to the resolution of the imagery dates "
                + "available, and this run compared none";
        },
    },
    {
        id: "change_type",
        label: "Change Type",
        method: "AI change detection",
        read: (p) => {
            const t = p.change_type || p.change;
            if (has(t)) return CHANGE_LABEL[t] || String(t);
            if (has(p.verdict)) return String(p.verdict);
            return null;
        },
        absent: () => "this run reported a state, not a change",
    },
    {
        /*
         * How many floors, and from what to what.
         *
         * "Vertical growth" is a verdict about method and says nothing an
         * operator can act on. A notice is written about a building that
         * went from two floors to four, not about one that is in the
         * growth bucket. The server reports the signed count, the two
         * endpoints and a phrase; all three are shown, because the phrase
         * alone invites "taller by how much" and the count alone invites
         * "taller than what".
         */
        id: "floor_change",
        label: "Floor Change",
        method: "AI/derived from both records",
        read: (p) => {
            const lab = p.change_label;
            const d = num(p.floor_delta);
            const a = num(p.floors_a);
            const b = num(p.floors_b_est);
            if (!has(lab) && d === null) return null;
            const head = has(lab) ? String(lab)
                : (d === 0 ? "no floor change"
                   : `${d > 0 ? "+" : ""}${d} floor${Math.abs(d) === 1 ? "" : "s"}`);
            if (a !== null && b !== null) return `${head}  (${a} \u2192 ${b})`;
            return head;
        },
        absent: () => "no floor count on both records, so no change to state",
    },
    {
        id: "height_change",
        label: "Height Change",
        method: "AI/measured surfaces",
        read: (p) => {
            const d = num(p.height_delta_m);
            if (d === null) return null;
            const a = num(p.height_a_m);
            const b = num(p.height_b_m);
            const head = `${d > 0 ? "+" : ""}${d.toFixed(2)} m`;
            if (a !== null && b !== null) {
                return `${head}  (${a.toFixed(2)} \u2192 ${b.toFixed(2)} m)`;
            }
            return head;
        },
        // A floor COUNT has no metres to difference. Saying so is better
        // than an empty row that reads as a missing measurement.
        absent: () => "one side is a counted floor total, not a measured "
            + "surface, so there are no metres to difference",
    },
    {
        id: "confidence",
        label: "Confidence Score",
        method: "AI model",
        read: (p) => {
            const c = num(p.confidence);
            if (c === null) return null;
            return `${Math.round(c * 100)}%`;
        },
        absent: (p) => {
            if (p.source === "delineation" || has(p.match_score)) {
                return "this feature is a comparison between two delineations, "
                    + "scored by how well they match rather than by a model";
            }
            return "this comparison is a threshold on measured quantities, "
                + "not a model that produces a score";
        },
    },
    {
        id: "source_date",
        label: "Source Date",
        method: "Imagery metadata",
        read: (p) => {
            /*
             * `source_date` before TIME_ST, and the order matters.
             *
             * TIME_ST is the issued field "date of survey", and a footprint
             * that matches a surveyed record inherits that record's date -
             * correctly, for the issued field. Read as the SOP's source date
             * it then claims the wrong thing: a demolition seen between the
             * 2017 and 2026 scenes was reporting "10-February-2018", the date
             * a surveyor visited, as the date it was observed. The server now
             * carries the imagery's own date separately.
             */
            if (has(p.source_date)) return String(p.source_date);
            // A change feature reports as of the later scene it compared.
            const later = epochLabel(p.height_epoch_t2) || epochLabel(p.epoch);
            if (later) return later;
            if (has(p.date_t2)) return String(p.date_t2);
            if (has(p.TIME_ST)) return `${p.TIME_ST} (date of survey)`;
            return null;
        },
        absent: () => "the imagery this run read carries no capture date",
    },
];

/**
 * The SOP table for one feature, split into what the run answered and what it
 * did not.
 *
 * Returns { filled: [{id,label,method,value}], missing: [{id,label,why}] }.
 */
export function sopRows(props) {
    const p = props || {};
    const filled = [];
    const missing = [];
    for (const row of SOP_ATTRIBUTES) {
        let value = null;
        try {
            value = row.read(p);
        } catch {
            value = null;
        }
        if (has(value)) {
            filled.push({ id: row.id, label: row.label, method: row.method, value });
        } else {
            let why = null;
            try {
                why = row.absent ? row.absent(p) : null;
            } catch {
                why = null;
            }
            missing.push({ id: row.id, label: row.label, why });
        }
    }
    return { filled, missing };
}

/**
 * The feature's own findings - everything worth reading that the SOP's sixteen
 * rows have no column for.
 *
 * These are not SOP attributes and are not presented as such. They are the
 * comparisons against the municipal record that section 8 asks for, and the
 * caveats a run attaches to its own answer, and losing them to make room for
 * the table would be a worse popup than the one this replaces.
 */
export function findingRows(props) {
    const p = props || {};
    const out = [];
    const push = (k, v) => { if (has(v)) out.push({ label: k, value: String(v) }); };

    // Against the books: footprint, width, length.
    // A footprint that matched no record has no recorded area, and the field
    // carries 0 rather than nothing. "Recorded footprint: 0 m²" next to
    // "Difference: 0.0 m²" reads as a building the books say has no area, so
    // the two are shown only where a record was actually matched.
    const rec = num(p.area_m2_recorded);
    if (rec !== null && rec > 0) {
        push("Recorded footprint", `${rec.toLocaleString()} m²`);
        const d = num(p.area_delta_m2);
        if (d !== null) push("Difference", `${d > 0 ? "+" : ""}${d.toFixed(1)} m²`);
    }
    const wm = num(p.width_measured_m), wr = num(p.width_recorded_m);
    if (wm !== null) push("Width measured", `${wm.toFixed(2)} m`);
    if (wr !== null) {
        push("Width recorded",
            `${wr.toFixed(2)} m${has(p.width_basis) ? ` · ${p.width_basis}` : ""}`);
    }
    const wd = num(p.width_delta_m);
    if (wd !== null) push("Difference", `${wd > 0 ? "+" : ""}${wd.toFixed(2)} m`);
    if (has(p.width_finding)) push("Finding", p.width_finding);
    const lr = num(p.length_recorded_m);
    if (lr !== null) push("Recorded length", `${lr.toFixed(1)} m`);
    const ld = num(p.length_delta_m);
    if (ld !== null) push("Difference", `${ld > 0 ? "+" : ""}${ld.toFixed(1)} m`);

    // The recorded road, where a corridor matched one.
    if (has(p.RD_NAME)) push("Road", p.RD_NAME);
    if (has(p.RD_ID)) push("Segment", p.RD_ID);
    if (has(p.RD_TYPE)) {
        push("Road class",
            `${p.RD_TYPE}${has(p.rd_type_name) ? ` · ${p.rd_type_name}` : ""}`);
    }
    if (has(p.MTD_BY)) push("Maintained by", p.MTD_BY);
    if (has(p.CON_MAT)) push("Surface", p.CON_MAT);
    if (has(p.FPAT_STAT)) push("Footpath", p.FPAT_STAT);
    if (has(p.MDN_STAT)) push("Median", p.MDN_STAT);
    if (has(p.remarks_recorded)) push("Recorded remark", p.remarks_recorded);
    if (!has(p.RD_ID) && has(p.segment_match)) push("Record", p.segment_match);
    if (num(p.segments_touched) > 1) {
        push("Crosses", `${p.segments_touched} recorded segments`);
    }
    // A building footprint's road comes from the buildings layer's own fields.
    if (has(p.ROAD_NAME)) push("Road", p.ROAD_NAME);
    if (has(p.OLD_H_NO)) push("House no.", p.OLD_H_NO);
    if (has(p.BUILD_NAME)) push("Building name", p.BUILD_NAME);

    // Height, beyond the single figure the SOP row carries.
    const hd = num(p.height_delta_m);
    if (hd !== null) push("Height change", `${hd > 0 ? "+" : ""}${hd.toFixed(2)} m`);
    if (has(p.height_verdict)) {
        push("Height verdict", {
            "vertical-growth": "grew taller",
            "vertical-reduction": "became shorter",
            "reduction-unconfirmed": "read shorter, unconfirmed",
            "height-consistent": "no height change",
            "built-up": "new, this is its height",
            "height-removed": "this height has gone",
            "earlier-surface-empty": "earlier surface read flat here",
            implausible: "the two dates disagree too much to use",
            unassessed: "not measurable on both dates",
        }[p.height_verdict] || p.height_verdict);
    }
    if (has(p.height_confidence)) push("Confidence in that", p.height_confidence);
    if (flag(p.height_contradicts_footprint)) {
        push("Check", "elevation disagrees with this call");
    }
    if (has(p.height_note)) push("Why", p.height_note);
    const ge = num(p.ground_elev_m), re = num(p.roof_elev_m);
    if (ge !== null) push("Ground", `${ge.toFixed(2)} m`);
    if (re !== null) push("Roof", `${re.toFixed(2)} m`);
    /*
     * Where the SOP row above reported storeys, the metre figure still goes
     * here - but only when it means something. On a synthesised surface it
     * is storeys times a constant and repeating it would re-assert the
     * precision the row above deliberately dropped, so that case gets the
     * caveat instead of the number.
     */
    if (p.height_report_as === "floors" && num(p.height_m) !== null
            && !unmeasured(p)) {
        if (has(p.height_step_m)) {
            push("How that was derived", p.height_basis
                || `the surface steps in ${p.height_step_m} m units`);
        } else {
            push("Measured height", `${num(p.height_m).toFixed(2)} m`);
            if (has(p.height_basis)) push("Surface", p.height_basis);
        }
    }
    /*
     * Two floor counts that disagree, said out loud.
     *
     * The row above reports what the surface read; the Floors row reports the
     * ULB's surveyed count, which outranks it. On a matched footprint those
     * can differ - 23 of 82 did on the 2026 run - and two different numbers in
     * one popup with nothing joining them reads as a fault in the tool rather
     * than as what it is: the record and the imagery disagreeing, which is
     * itself worth someone's attention.
     */
    const surveyed = num(p.TFLOR), measured = num(p.storeys) ?? num(p.floors);
    if (has(p.matched_bld_id) && surveyed !== null && measured !== null
            && surveyed !== measured) {
        const d = Math.abs(surveyed - measured);
        push("Floor count disagrees",
            `the record says ${surveyed}, this surface reads ${measured}`
            + ` - ${d === 1 ? "one storey" : `${d} storeys`} apart`
            + (measured > surveyed
                ? ", so it may have been built on since the survey"
                : ", so check the record or the roof"));
    }

    // What the run says about its own answer.
    if (has(p.boundary)) {
        push("Boundary", {
            rectilinear: "squared to the plot's own direction",
            rectangle: "near enough a box to use one",
            simplified: "straightened outline disagreed with the trace; smoothed trace kept",
            traced: "traced from the mask, not squared",
        }[p.boundary] || p.boundary);
    }
    if (has(p.note)) push("Note", p.note);
    if (has(p.on_road) && !flag(p.on_road)) {
        push("Note", "not on a road - kept for inspection only");
    }
    const q = p.quality || p.measurement_quality;
    if (has(q) && q !== "good") {
        push("Note", {
            no_dsm: "outside the elevation survey coverage",
            low_pixels: "too few pixels to measure",
            below_min_height: "below the minimum building height",
            rough: "uneven roof — tree overhang, or two buildings merged",
            no_ground: "no ground level could be established",
        }[q] || q);
    }

    // How the place fields were arrived at, so a voted ward is never read as
    // a surveyed one.
    if (has(p.attr_source)) push("Attributes from", p.attr_source);
    else if (has(p.place_source)) push("Place from", p.place_source);

    return out;
}

/*
 * What was clicked, in words, for the popup's heading.
 *
 * Every task's features arrive in one map layer, so the heading is the only
 * thing telling a reader whether they are looking at a building, a plot or a
 * stretch of damaged carriageway - and it used to say "Building" for all of
 * them.
 */
const LAYER_TITLE = {
    buildings: "Building",
    roads: "Road surface",
    road_centrelines: "Road centreline",
    road_damage: "Road damage",
    open_plots: "Open plot",
    openareas: "Open ground",
    open: "Open ground",
    water: "Water body",
    waterbodies: "Water body",
    waterlog: "Waterlogging",
    encroachment: "Encroachment",
    encroached: "Water body encroached",
    receded: "Water receded",
    gained: "Water gained",
    vegetation: "Vegetation",
};

export function featureTitle(props) {
    const p = props || {};
    const key = String(p.layer || "").toLowerCase();
    if (LAYER_TITLE[key]) return LAYER_TITLE[key];

    // A change feature names itself by what changed.
    const ct = p.change_type || p.change;
    if (has(ct)) {
        const word = CHANGE_LABEL[ct] || String(ct);
        return `Building · ${word}`;
    }
    // A land-cover or segmentation patch names itself by its class.
    if (has(p.class)) {
        const c = String(p.class);
        return c.charAt(0).toUpperCase() + c.slice(1);
    }
    if (has(p.label)) return String(p.label);
    if (has(p.class_name)) return String(p.class_name);
    // A road is whatever was matched against the road network.
    if (has(p.segment_match) || has(p.width_finding) || key.startsWith("road")) {
        return "Road";
    }
    if (has(p.BLD_ID) || has(p.height_m)) return "Building";
    if (has(p.verdict)) return "Floor change";
    return "Feature";
}

const rowHTML = (k, v) =>
    `<div class="popup-row"><span class="popup-key">${esc(k)}</span>`
    + `<span class="popup-value">${esc(v)}</span></div>`;

/**
 * The whole popup for one clicked feature: the SOP's attribute table, then the
 * run's own findings, then the attributes this run did not produce.
 *
 * `title` names what was clicked. `compact` drops the Source/Method column,
 * for a popup that has to fit beside a panel.
 */
export function featurePopupHTML(props, {
    title = "Feature", compact = false, origin = "run",
} = {}) {
    const p = props || {};
    const { filled, missing } = sopRows(p);
    const findings = findingRows(p);

    const head = `<div class="popup-title">${esc(title)}</div>`;

    const table = filled.map((r) =>
        `<div class="popup-row sop-row">`
        + `<span class="popup-key">${esc(r.label)}`
        + (compact ? "" : `<span class="sop-method">${esc(r.method)}</span>`)
        + `</span>`
        + `<span class="popup-value">${esc(r.value)}</span>`
        + `</div>`).join("");

    const findingBlock = findings.length
        ? `<div class="sop-section">Findings</div>`
          + findings.map((f) => rowHTML(f.label, f.value)).join("")
        : "";

    // Named, with the reason, rather than omitted. An evaluator reading this
    // popup against section 6 has to be able to see which of the sixteen the
    // run answered, and a row that is quietly absent reads as an oversight.
    // The same sixteen rows describe a feature the department delivered and
    // one the platform generated, but the reason a row is empty is not the
    // same thing in the two cases, so the heading is not either: a blank in a
    // delivered layer is a gap in the record, not a model that produced
    // nothing.
    const missingHead = origin === "record"
        ? "Not held in this record"
        : "Not produced by this run";
    const missingBlock = missing.length
        ? `<div class="sop-section">${esc(missingHead)}</div>`
          + missing.map((m) =>
              `<div class="popup-row sop-missing">`
              + `<span class="popup-key">${esc(m.label)}</span>`
              + `<span class="popup-value">${esc(m.why || "not produced")}</span>`
              + `</div>`).join("")
        : "";

    return head
        + `<div class="sop-section">SOP §6 attributes</div>`
        + table + findingBlock + missingBlock;
}

export default {
    SOP_ATTRIBUTES, sopRows, findingRows, featurePopupHTML, featureTitle, epochLabel,
};
