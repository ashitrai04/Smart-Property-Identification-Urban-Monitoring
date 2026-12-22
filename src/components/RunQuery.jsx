import { useEffect, useMemo, useRef, useState } from "react";
import { Download, Filter, MessageSquare, Plus, Search, X } from "lucide-react";
import { gpuBase } from "../lib/modelApi";

/*
 * Filter, search and question a run's attributes - for a department working
 * through a result: "buildings over 3 floors in ward 35", "encroachments
 * larger than 500 m2", "roads narrower than their recorded width".
 *
 * Everything is computed here, from the features on the map. A plain-English
 * question goes to the serving host (/ask/filter), which turns it into the
 * same conditions a person could have set by hand - the language model there
 * sees the field names and ranges, never the data, so it cannot invent a
 * count. The conditions it chose are shown and can be edited.
 *
 * Matching features stay on the map and the rest are hidden (or dimmed);
 * clicking a row flies to that feature.
 */

// Properties the panel adds for drawing, not attributes of the result.
const INTERNAL = new Set(["colour", "stage", "t", "id", "floorBin", "hlabel", "_reg", "qmiss", "geometry"]);
const OPS_NUM = [["=", "="], ["!=", "≠"], [">", ">"], [">=", "≥"], ["<", "<"], ["<=", "≤"], ["empty", "is empty"], ["notempty", "has a value"]];
const OPS_TXT = [["=", "is"], ["!=", "is not"], ["in", "is one of"], ["contains", "contains"], ["empty", "is empty"], ["notempty", "has a value"]];

/*
 * What each attribute is called on screen. The issued and internal names stay
 * visible in brackets - they are what the GeoPackage and the shapefile carry -
 * but a department looking for "residential" should not have to know it is
 * filed under lu_class.
 */
export const FIELD_LABELS = {
    lu_class: "Land use", LUSE_DET: "Land use (survey detail)", LU_CODE: "Land use code",
    lu_source: "Land use from", record_match: "2017 survey match", matched_bld_id: "Matched survey building",
    change: "Change", layer: "Layer", verdict: "Floor finding", height_verdict: "Height verdict",
    WARD_NO: "Ward", WARD_ID: "Ward ID", LOCALITY: "Locality", ROAD_NAME: "Road", RD_NAME: "Road",
    BLD_ID: "Building ID", PCL_ID: "Parcel ID", BUILD_NAME: "Building name", OLD_H_NO: "House number",
    TFLOR: "Floors (survey, else estimate)", storeys: "Storeys (measured)", floors_2017: "Floors in 2017 survey",
    floors_b_est: "Floors now (estimate)", floor_delta: "Floors added", floor_delta_est: "Floors added (estimate)",
    height_m: "Height (m)", mean_height_m: "Mean height (m)", height_delta_m: "Height change (m)",
    measurement_quality: "Height quality", area_m2: "Area (m²)", area_m2_recorded: "Area in survey (m²)",
    area_delta_m2: "Area vs survey (m²)", angle_note: "Outline correction", angle_fix_deg: "Turned (°)",
    length_m: "Length (m)", width_m: "Width (m)", width_recorded_m: "Recorded width (m)",
    width_finding: "Width finding", segment_match: "Road record match",
};
export const fieldLabel = (k) => (FIELD_LABELS[k] ? `${FIELD_LABELS[k]} (${k})` : k);

// Mixed use ("Mix (Resd + Ind)" in the survey) is partly residential, so it is
// its own filter and is in neither "Residential" nor "Non-residential".
const NON_RES = ["commercial", "industrial", "government", "educational", "health", "religious",
                 "recreational", "banking", "transport", "utility", "public", "institutional", "other"];

/*
 * One-tap filters for the questions a department asks of a building result.
 * Each is offered only when the result carries its fields, with how many
 * features it matches; one that matches nothing is not shown.
 */
const CLASS_LABELS = {
    encroached: "Water encroached", receded: "Water receded", gained: "Gained", retained: "Unchanged",
    built_over: "Green built over", bare: "Green now bare", lost_unclear: "Lost, cause unclear",
    new_roads: "New roads", extended_roads: "Extended roads", widened_roads: "Widened roads",
    demolished_roads: "Roads gone", roads: "Road surface", open_plots: "Open plots", parking: "Parking lots",
};

const PRESETS = [
    // land use - building delineation and building change alike
    { group: "Land use", label: "Residential", conds: [{ field: "lu_class", op: "=", value: "residential" }] },
    { group: "Land use", label: "Non-residential", conds: [{ field: "lu_class", op: "in", value: NON_RES.join(",") }] },
    { group: "Land use", label: "Mixed use (residential + other)", conds: [{ field: "lu_class", op: "=", value: "mixed" }] },
    { group: "Land use", label: "Residential or mixed", conds: [{ field: "lu_class", op: "in", value: "residential,mixed" }] },
    { group: "Land use", label: "Commercial", conds: [{ field: "lu_class", op: "=", value: "commercial" }] },
    { group: "Land use", label: "Industrial", conds: [{ field: "lu_class", op: "=", value: "industrial" }] },
    { group: "Land use", label: "Public & institutional", conds: [{ field: "lu_class", op: "in", value: "government,educational,health,religious" }] },
    { group: "Land use", label: "Use not recorded (inferred)", conds: [{ field: "lu_source", op: "!=", value: "recorded in the 2017 survey" }] },
    // building change
    { group: "Change", label: "Newly constructed", conds: [{ field: "change", op: "=", value: "new" }] },
    { group: "Change", label: "New residential", conds: [{ field: "change", op: "=", value: "new" }, { field: "lu_class", op: "=", value: "residential" }] },
    { group: "Change", label: "New non-residential", conds: [{ field: "change", op: "=", value: "new" }, { field: "lu_class", op: "in", value: NON_RES.join(",") }] },
    { group: "Change", label: "New mixed use", conds: [{ field: "change", op: "=", value: "new" }, { field: "lu_class", op: "=", value: "mixed" }] },
    { group: "Change", label: "New and not in the survey", conds: [{ field: "change", op: "=", value: "new" }, { field: "record_match", op: "=", value: "no surveyed building at this footprint" }] },
    { group: "Change", label: "Demolished", conds: [{ field: "change", op: "=", value: "demolished" }] },
    { group: "Change", label: "Extended", conds: [{ field: "change", op: "=", value: "expanded" }] },
    { group: "Change", label: "Rebuilt on the plot", conds: [{ field: "change", op: "=", value: "redeveloped" }] },
    { group: "Change", label: "Reduced", conds: [{ field: "change", op: "=", value: "reduced" }] },
    { group: "Change", label: "Unchanged", conds: [{ field: "change", op: "=", value: "persistent" }] },
    { group: "Change", label: "Not assessed", conds: [{ field: "change", op: "=", value: "not_assessed" }] },
    { group: "Change", label: "Floors added (estimate)", conds: [{ field: "floor_delta_est", op: ">", value: "0" }] },
    // floor change
    { group: "Floor change", label: "Floors added", conds: [{ field: "verdict", op: "=", value: "vertical-growth" }] },
    { group: "Floor change", label: "Possibly removed", conds: [{ field: "verdict", op: "=", value: "possible-removal" }] },
    { group: "Floor change", label: "Consistent with 2017", conds: [{ field: "verdict", op: "=", value: "consistent" }] },
    { group: "Floor change", label: "Not assessed", conds: [{ field: "verdict", op: "=", value: "unassessed" }] },
    // the survey record
    { group: "Survey record", label: "Not in the 2017 survey", conds: [{ field: "record_match", op: "=", value: "no surveyed building at this footprint" }] },
    { group: "Survey record", label: "Matched to the survey", conds: [{ field: "record_match", op: "=", value: "matched to the 2017 survey record" }] },
    { group: "Survey record", label: "Uncertain match", conds: [{ field: "record_match", op: "contains", value: "not closely enough" }] },
    { group: "Survey record", label: "Bigger than recorded (+25 m²)", conds: [{ field: "area_delta_m2", op: ">", value: "25" }] },
    // roads
    { group: "Roads", label: "Wider than recorded", conds: [{ field: "width_finding", op: "contains", value: "wider" }] },
    { group: "Roads", label: "Surfaced past the right of way", conds: [{ field: "width_finding", op: "=", value: "surfaced wider than the recorded right of way" }] },
    { group: "Roads", label: "Narrower than recorded (2 m+)", conds: [{ field: "width_delta_m", op: "<", value: "-2" }] },
    { group: "Roads", label: "No road on record", conds: [{ field: "segment_match", op: "=", value: "no recorded road at this corridor" }] },
    { group: "Roads", label: "Municipal streets", conds: [{ field: "rd_type_name", op: "=", value: "municipal street" }] },
    { group: "Roads", label: "National highway", conds: [{ field: "rd_type_name", op: "=", value: "national highway" }] },
    { group: "Roads", label: "R&B roads", conds: [{ field: "rd_type_name", op: "contains", value: "R&B" }] },
    { group: "Roads", label: "Concrete", conds: [{ field: "CON_MAT", op: "=", value: "Concrete" }] },
    { group: "Roads", label: "Asphalt", conds: [{ field: "CON_MAT", op: "=", value: "Asphalt" }] },
    { group: "Roads", label: "WBM (unsurfaced)", conds: [{ field: "CON_MAT", op: "=", value: "WBM" }] },
    // water, plots, parking: by size
    { group: "Size", label: "Water over 1 ha", conds: [{ field: "class", op: "=", value: "water" }, { field: "area_ha", op: ">", value: "1" }] },
    { group: "Size", label: "Small ponds (under 0.1 ha)", conds: [{ field: "class", op: "=", value: "water" }, { field: "area_ha", op: "<", value: "0.1" }] },
    { group: "Size", label: "Plots over 1,000 m²", conds: [{ field: "layer", op: "=", value: "open_plots" }, { field: "area_m2", op: ">", value: "1000" }] },
    { group: "Size", label: "Plots under 200 m²", conds: [{ field: "layer", op: "=", value: "open_plots" }, { field: "area_m2", op: "<", value: "200" }] },
    { group: "Size", label: "Parking over 500 m²", conds: [{ field: "layer", op: "=", value: "parking" }, { field: "area_m2", op: ">", value: "500" }] },
    // floors - the issued count (surveyed where matched, else estimated)
    { group: "Floors", label: "Ground only (G)", conds: [{ field: "TFLOR", op: "=", value: "1" }] },
    { group: "Floors", label: "G+1", conds: [{ field: "TFLOR", op: "=", value: "2" }] },
    { group: "Floors", label: "G+2", conds: [{ field: "TFLOR", op: "=", value: "3" }] },
    { group: "Floors", label: "G+3 and above", conds: [{ field: "TFLOR", op: ">=", value: "4" }] },
    // footprint size - buildings
    { group: "Footprint", label: "Under 50 m²", conds: [{ field: "lu_class", op: "notempty" }, { field: "area_m2", op: "<", value: "50" }] },
    { group: "Footprint", label: "50 – 100 m²", conds: [{ field: "lu_class", op: "notempty" }, { field: "area_m2", op: ">=", value: "50" }, { field: "area_m2", op: "<", value: "100" }] },
    { group: "Footprint", label: "100 – 200 m²", conds: [{ field: "lu_class", op: "notempty" }, { field: "area_m2", op: ">=", value: "100" }, { field: "area_m2", op: "<", value: "200" }] },
    { group: "Footprint", label: "200 – 500 m²", conds: [{ field: "lu_class", op: "notempty" }, { field: "area_m2", op: ">=", value: "200" }, { field: "area_m2", op: "<", value: "500" }] },
    { group: "Footprint", label: "Over 500 m²", conds: [{ field: "lu_class", op: "notempty" }, { field: "area_m2", op: ">=", value: "500" }] },
    // height change between the two dates (building change)
    { group: "Change", label: "Grew taller (3 m+)", conds: [{ field: "height_delta_m", op: ">=", value: "3" }] },
    { group: "Change", label: "Surveyed building changed", conds: [{ field: "change", op: "in", value: "expanded,reduced,redeveloped,demolished" }, { field: "record_match", op: "=", value: "matched to the 2017 survey record" }] },
    // floor change: by the surveyed floor count
    { group: "Floor change", label: "Grown from G", conds: [{ field: "verdict", op: "=", value: "vertical-growth" }, { field: "floors_2017", op: "=", value: "1" }] },
    { group: "Floor change", label: "Grown from G+1", conds: [{ field: "verdict", op: "=", value: "vertical-growth" }, { field: "floors_2017", op: "=", value: "2" }] },
    // size and height
    { group: "Size & height", label: "Height measured", conds: [{ field: "measurement_quality", op: "=", value: "good" }] },
    { group: "Size & height", label: "Outline corrected", conds: [{ field: "angle_note", op: "contains", value: "turned" }] },
];

const isBlank = (v) => v === null || v === undefined || v === "" || (typeof v === "number" && Number.isNaN(v));
const asNum = (v) => (typeof v === "number" ? v : (typeof v === "string" && v.trim() !== "" ? Number(v) : NaN));

/** Field list with types, ranges and common values, from the features themselves. */
export function schemaOf(features) {
    const stats = new Map();
    const n = features.length;
    const step = Math.max(1, Math.floor(n / 4000));      // a sample is enough for the schema
    for (let i = 0; i < n; i += step) {
        const p = features[i].properties || {};
        for (const [k, v] of Object.entries(p)) {
            if (INTERNAL.has(k) || k.startsWith("_") || (v !== null && typeof v === "object")) continue;
            let s = stats.get(k);
            if (!s) { s = { name: k, seen: 0, num: 0, min: Infinity, max: -Infinity, values: new Map() }; stats.set(k, s); }
            if (isBlank(v)) continue;
            s.seen += 1;
            const x = asNum(v);
            if (Number.isFinite(x) && typeof v !== "boolean") {
                s.num += 1;
                if (x < s.min) s.min = x;
                if (x > s.max) s.max = x;
            }
            if (s.values.size < 400 || s.values.has(String(v))) s.values.set(String(v), (s.values.get(String(v)) || 0) + 1);
        }
    }
    return [...stats.values()]
        .filter((s) => s.seen > 0)
        .map((s) => {
            const numeric = s.num >= 0.95 * s.seen;
            const values = [...s.values.entries()].sort((a, b) => b[1] - a[1]).map(([v]) => v);
            return {
                name: s.name, numeric,
                ...(numeric ? { min: s.min, max: s.max } : {}),
                values: numeric ? [] : values.slice(0, 60),
                distinct: s.values.size,
            };
        })
        .sort((a, b) => a.name.localeCompare(b.name));
}

function test(p, c, numeric) {
    const v = p[c.field];
    if (c.op === "empty") return isBlank(v);
    if (c.op === "notempty") return !isBlank(v);
    if (isBlank(v)) return c.op === "!=";
    if (numeric && c.op !== "contains") {
        const x = asNum(v), y = Number(c.value);
        if (!Number.isFinite(x) || !Number.isFinite(y)) return false;
        switch (c.op) {
            case "=": return x === y;
            case "!=": return x !== y;
            case ">": return x > y;
            case ">=": return x >= y;
            case "<": return x < y;
            case "<=": return x <= y;
            default: return false;
        }
    }
    const a = String(v).toLowerCase(), b = String(c.value ?? "").toLowerCase();
    if (c.op === "contains") return a.includes(b);
    if (c.op === "in") return b.split(",").map((x) => x.trim()).filter(Boolean).includes(a);
    if (c.op === "!=") return a !== b;
    return a === b;
}

function bboxOf(geom) {
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    const walk = (c) => {
        if (typeof c[0] === "number") {
            if (c[0] < x0) x0 = c[0]; if (c[0] > x1) x1 = c[0];
            if (c[1] < y0) y0 = c[1]; if (c[1] > y1) y1 = c[1];
        } else c.forEach(walk);
    };
    try { walk(geom.coordinates); } catch { return null; }
    return Number.isFinite(x0) ? [[x0, y0], [x1, y1]] : null;
}

const fmt = (v) => {
    if (isBlank(v)) return "—";
    const x = asNum(v);
    if (Number.isFinite(x) && typeof v !== "boolean") return Math.abs(x) >= 1000 ? Math.round(x).toLocaleString() : String(Math.round(x * 100) / 100);
    return String(v);
};

// Columns worth showing first in the match table, when present.
const KEY_COLS = ["BLD_ID", "RD_NAME", "ROAD_NAME", "LOCALITY", "WARD_NO", "LUSE_DET", "change", "verdict", "layer",
    "area_m2", "height_m", "TFLOR", "floors", "length_m", "width_m"];

export default function RunQuery({ map, features, version, layers, onApplied, label = "features" }) {
    const [open, setOpen] = useState(false);
    const [conds, setConds] = useState([]);
    const [match, setMatch] = useState("all");
    const [text, setText] = useState("");
    const [sort, setSort] = useState({ field: "", order: "desc" });
    const [limit, setLimit] = useState(0);
    const [mode, setMode] = useState("hide");          // hide | dim the rest
    const [question, setQuestion] = useState("");
    const [asking, setAsking] = useState(false);
    const [said, setSaid] = useState("");
    const [sumField, setSumField] = useState("");
    // Quick filters in use, one per group: { "Land use": "Non-residential",
    // "Floors": "4+ floors" }. Filters from different groups stack - all must
    // match - and a second pick inside a group replaces the first.
    const [picked, setPicked] = useState({});
    const [ward, setWard] = useState("");
    const fitNext = useRef(false);                       // zoom to the matches once they are known
    const baseFilters = useRef({});

    const schema = useMemo(() => (open ? schemaOf(features || []) : []), [open, features, version]);   // eslint-disable-line react-hooks/exhaustive-deps
    const byName = useMemo(() => Object.fromEntries(schema.map((f) => [f.name, f])), [schema]);
    const numericFields = schema.filter((f) => f.numeric);

    // A new result: start clean.
    useEffect(() => {
        setConds([]); setText(""); setSort({ field: "", order: "desc" }); setLimit(0); setSaid("");
        setPicked({}); setWard(""); setPlace("");
        baseFilters.current = {};
    }, [version]);

    // Quick filters this result can answer, each with its count.
    const presets = useMemo(() => {
        if (!open) return [];
        const fs = features || [];
        // One filter per class the result was drawn in - water change's
        // encroached / receded / gained, green cover's built over, road
        // change's new / widened ... - whatever this run actually holds.
        const layerVals = (byName.layer?.values || []).filter((v) => !v.endsWith("_centrelines"));
        const byClass = layerVals.length > 1 && layerVals.length <= 12 && !byName.change && !byName.verdict
            ? layerVals.map((v) => ({ group: "By class", label: CLASS_LABELS[v] || v.replace(/_/g, " "),
                                      conds: [{ field: "layer", op: "contains", value: v.replace(/_centrelines$/, "") }] }))
            : [];
        // "At least N floors" off whichever floor count this result carries:
        // floors now (floor change), measured storeys, or the survey's floors.
        const ff = ["floors_b_est", "storeys", "floors", "TFLOR"].find((k) => byName[k]?.numeric);
        const atLeast = ff ? [2, 3, 4, 5, 6].map((n) => ({ group: "Floors", label: `${n}+ floors`,
            title: `G+${n - 1} and above (${fieldLabel(ff).toLowerCase()})`,
            conds: [{ field: ff, op: ">=", value: String(n) }] })) : [];
        return [...PRESETS, ...atLeast, ...byClass].filter((pr) => pr.conds.every((c) => byName[c.field]));
    }, [open, byName, version]);   // eslint-disable-line react-hooks/exhaustive-deps

    // Each chip's count is what it would show alongside the filters already
    // picked in other groups, so "4+ floors 312" reads as 312 non-residential
    // buildings of four floors or more once Non-residential is on.
    const counted = useMemo(() => {
        const fs = features || [];
        const num = (c) => byName[c.field]?.numeric;
        const others = (g) => Object.entries(picked).filter(([pg]) => pg !== g)
            .flatMap(([, l]) => presets.find((x) => x.label === l)?.conds || []);
        const extra = conds.filter((c) => !c.pick && c.field && c.value !== "" && c.value != null);
        return presets.map((pr) => {
            const all = [...pr.conds, ...others(pr.group), ...extra];
            return { ...pr, n: fs.reduce((k, f) => k + (all.every((c) => test(f.properties || {}, c, num(c))) ? 1 : 0), 0) };
        }).filter((pr) => pr.n > 0 || picked[pr.group] === pr.label);
    }, [presets, picked, conds, features, byName]);
    const wardField = byName.WARD_NO ? "WARD_NO" : byName.WRD_ID ? "WRD_ID" : null;
    const [place, setPlace] = useState("");
    const localities = useMemo(() => (byName.LOCALITY ? [...new Set((features || []).map((f) => f.properties?.LOCALITY)
        .filter((v) => !isBlank(v)).map(String))].sort() : []), [byName, features, version]);   // eslint-disable-line react-hooks/exhaustive-deps
    const applyPlace = (v) => {
        setPlace(v);
        setConds((cs) => [...cs.filter((c) => c.field !== "LOCALITY"), ...(v ? [{ field: "LOCALITY", op: "=", value: v }] : [])]);
        setMatch("all"); setMode("hide");
        fitNext.current = !!v;
    };
    const wards = useMemo(() => (wardField ? [...new Set((features || []).map((f) => f.properties?.[wardField])
        .filter((v) => !isBlank(v)).map((v) => String(Number.isFinite(asNum(v)) ? asNum(v) : v)))]
        .sort((a, b) => (asNum(a) - asNum(b)) || a.localeCompare(b)) : []), [wardField, features, version]);   // eslint-disable-line react-hooks/exhaustive-deps

    // A quick filter and a ward are just conditions - shown in the list below,
    // editable like any other.
    const applyQuick = (label) => {
        const pr = presets.find((x) => x.label === label);
        if (!pr) return;
        const next = { ...picked };
        if (next[pr.group] === label) delete next[pr.group]; else next[pr.group] = label;
        const fromPicks = Object.values(next).flatMap((l) =>
            (presets.find((x) => x.label === l)?.conds || []).map((c) => ({ ...c, pick: l })));
        setPicked(next);
        setMatch("all");
        setMode("hide");
        fitNext.current = true;
        setConds((cs) => [...cs.filter((c) => !c.pick), ...fromPicks]);
    };
    const applyWard = (w) => {
        setWard(w);
        setConds((cs) => [...cs.filter((c) => c.field !== wardField), ...(w ? [{ field: wardField, op: "=", value: w }] : [])]);
        setMatch("all");
        setMode("hide");
        fitNext.current = !!w;
    };

    useEffect(() => {
        if (!sumField && numericFields.length) {
            setSumField((numericFields.find((f) => /area_m2|length_m/.test(f.name)) || numericFields[0]).name);
        }
    }, [numericFields, sumField]);

    // A condition still being typed (no value yet) is not applied.
    const ready = useMemo(() => conds.filter((c) => c.field && (["empty", "notempty"].includes(c.op)
        || (c.value !== undefined && c.value !== null && String(c.value).trim() !== ""))), [conds]);
    const active = ready.length > 0 || text.trim() !== "" || (sort.field && limit > 0);

    const result = useMemo(() => {
        const fs = features || [];
        if (!open || !active) return null;
        const q = text.trim().toLowerCase();
        let hits = fs.filter((f) => {
            const p = f.properties || {};
            if (ready.length) {
                const r = ready.map((c) => test(p, c, byName[c.field]?.numeric));
                if (match === "all" ? !r.every(Boolean) : !r.some(Boolean)) return false;
            }
            if (q) {
                let any = false;
                for (const [k, v] of Object.entries(p)) {
                    if (INTERNAL.has(k) || isBlank(v)) continue;
                    if (String(v).toLowerCase().includes(q)) { any = true; break; }
                }
                if (!any) return false;
            }
            return true;
        });
        if (sort.field) {
            const s = sort.order === "asc" ? 1 : -1;
            hits = hits.slice().sort((a, b) => {
                const x = asNum(a.properties?.[sort.field]), y = asNum(b.properties?.[sort.field]);
                if (!Number.isFinite(x)) return 1;
                if (!Number.isFinite(y)) return -1;
                return (x - y) * s;
            });
            if (limit > 0) hits = hits.slice(0, limit);
        }
        return hits;
    }, [open, active, features, ready, match, text, sort, limit, byName]);

    // A quick filter or a ward shows only its matches - the rest are hidden -
    // and the map closes in on them.
    useEffect(() => {
        if (!fitNext.current || !map || !result) return;
        fitNext.current = false;
        let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
        for (const f of result.hits || result) {
            const b = bboxOf(f.geometry || {});
            if (!b) continue;
            x0 = Math.min(x0, b[0][0]); y0 = Math.min(y0, b[0][1]); x1 = Math.max(x1, b[1][0]); y1 = Math.max(y1, b[1][1]);
        }
        if (Number.isFinite(x0)) {
            try { map.fitBounds([[x0, y0], [x1, y1]], { padding: 60, maxZoom: 18, duration: 900 }); } catch { /* raced a style change */ }
        }
    }, [result, map]);


    // Show only the matches on the map (or dim the rest).
    const appliedRef = useRef(false);
    useEffect(() => {
        if (!map || !features) return;
        // Nothing to undo and nothing to apply: leave the map alone rather
        // than re-sending every feature to it.
        if (!result && !appliedRef.current) return;
        appliedRef.current = !!result;
        const hit = result ? new Set(result) : null;
        for (const f of features) {
            const miss = hit ? !hit.has(f) : false;
            if (miss) f.properties.qmiss = true; else delete f.properties.qmiss;
        }
        onApplied?.();
        for (const id of layers) {
            if (!map.getLayer?.(id)) continue;
            if (!(id in baseFilters.current)) baseFilters.current[id] = map.getFilter(id) || null;
            const base = baseFilters.current[id];
            const keep = ["!=", ["get", "qmiss"], true];
            const isFillOrLine = ["fill", "line"].includes(map.getLayer(id).type);
            if (!hit || (mode === "dim" && isFillOrLine)) {
                map.setFilter(id, base);
            } else {
                map.setFilter(id, base ? ["all", base, keep] : keep);
            }
            if (map.getLayer(id).type === "fill") {
                map.setPaintProperty(id, "fill-opacity-transition", { duration: 0 });
                const cur = map.getPaintProperty(id, "fill-opacity");
                const baseOp = typeof cur === "number" ? cur : (baseFilters.current[`${id}:op`] ?? 0.6);
                if (typeof cur === "number") baseFilters.current[`${id}:op`] = cur;
                map.setPaintProperty(id, "fill-opacity", hit && mode === "dim"
                    ? ["case", ["==", ["get", "qmiss"], true], 0.08, baseOp] : baseOp);
            }
        }
    }, [map, features, result, mode, layers, onApplied]);

    // Put the map back when the panel closes or goes away.
    useEffect(() => () => {
        if (!map) return;
        for (const id of layers) {
            if (map.getLayer?.(id) && id in baseFilters.current) map.setFilter(id, baseFilters.current[id]);
            if (map.getLayer?.(id)?.type === "fill" && `${id}:op` in baseFilters.current) {
                map.setPaintProperty(id, "fill-opacity", baseFilters.current[`${id}:op`]);
            }
        }
        for (const f of features || []) delete f.properties.qmiss;
    }, [map, layers, features]);

    const ask = async () => {
        const q = question.trim();
        if (q.length < 2) return;
        setAsking(true); setSaid("");
        try {
            const r = await fetch(`${gpuBase()}/ask/filter`, {
                method: "POST", headers: { "content-type": "application/json" },
                body: JSON.stringify({ q, fields: schema.map(({ name, numeric, min, max, values }) => ({ name, numeric, min, max, values: (values || []).slice(0, 30) })) }),
            });
            if (!r.ok) throw new Error(r.status === 404 ? "the server needs restarting to answer questions" : `HTTP ${r.status}`);
            const p = await r.json();
            if (p.error) throw new Error(p.error);
            setConds(p.conditions || []);
            setPicked({});
            setMatch(p.match === "any" ? "any" : "all");
            setSort(p.sort?.field ? p.sort : { field: "", order: "desc" });
            setLimit(p.limit || 0);
            setText("");
            setSaid(p.conditions?.length || p.sort?.field
                ? `Understood as: ${p.explain}${p.source === "ollama" ? "" : " (rule-based)"}`
                : "Could not turn that into a filter - try naming a field, e.g. \"height above 10\".");
        } catch (e) {
            setSaid(`Could not ask: ${e.message || e}`);
        } finally {
            setAsking(false);
        }
    };

    const fly = (f) => {
        const b = bboxOf(f.geometry);
        if (b && map) map.fitBounds(b, { padding: 120, maxZoom: 19, duration: 700 });
    };

    const download = (kind) => {
        const rows = result || [];
        let blob, name;
        if (kind === "geojson") {
            blob = new Blob([JSON.stringify({
                type: "FeatureCollection",
                features: rows.map((f) => ({ type: "Feature", geometry: f.geometry, properties: clean(f.properties) })),
            })], { type: "application/geo+json" });
            name = "query_result.geojson";
        } else {
            const cols = schema.map((f) => f.name);
            const esc = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
            blob = new Blob([[cols.join(","), ...rows.map((f) => cols.map((c) => esc(f.properties?.[c])).join(","))].join("\n")], { type: "text/csv" });
            name = "query_result.csv";
        }
        const a = document.createElement("a");
        a.href = URL.createObjectURL(blob); a.download = name; a.click();
    };

    const total = features?.length || 0;
    const shown = result ? result.length : total;
    const sum = useMemo(() => {
        if (!sumField) return null;
        const rows = result || features || [];
        let s = 0, k = 0, mn = Infinity, mx = -Infinity;
        for (const f of rows) {
            const x = asNum(f.properties?.[sumField]);
            if (!Number.isFinite(x)) continue;
            s += x; k += 1; if (x < mn) mn = x; if (x > mx) mx = x;
        }
        return k ? { s, k, mean: s / k, mn, mx } : null;
    }, [sumField, result, features]);

    const cols = useMemo(() => {
        const inUse = [...new Set(conds.map((c) => c.field).concat(sort.field ? [sort.field] : []))];
        const keys = KEY_COLS.filter((k) => byName[k] && !inUse.includes(k));
        return [...inUse, ...keys].slice(0, 5);
    }, [conds, sort, byName]);

    if (!total) return null;
    const box = "w-full rounded-[5px] border border-[var(--border-default)] bg-[var(--surface-2)] px-1.5 py-1 text-[11px] text-[var(--text-primary)]";

    return (
        <div className="rounded-[7px] border border-[var(--border-default)] bg-[var(--surface)]">
            <button onClick={() => setOpen((o) => !o)}
                className="w-full flex items-center justify-between px-2.5 py-2 text-[12px] font-semibold text-[var(--text-primary)]">
                <span className="inline-flex items-center gap-1.5"><Filter size={13} /> Query this result</span>
                <span className="text-[10.5px] font-normal text-[var(--text-muted)]">
                    {open && active ? `${shown.toLocaleString()} of ${total.toLocaleString()} ${label}` : `${total.toLocaleString()} ${label}`}
                </span>
            </button>
            {open && (
                <div className="px-2.5 pb-2.5 space-y-2">
                    {/* plain-English question */}
                    <div className="flex gap-1">
                        <div className="relative flex-1">
                            <MessageSquare size={12} className="absolute left-1.5 top-1/2 -translate-y-1/2 text-[var(--text-muted)]" />
                            <input value={question} onChange={(e) => setQuestion(e.target.value)}
                                onKeyDown={(e) => e.key === "Enter" && ask()}
                                placeholder='Ask, e.g. "buildings over 2 floors in ward 35"'
                                className={box} style={{ paddingLeft: 22 }} />
                        </div>
                        <button onClick={ask} disabled={asking || question.trim().length < 2}
                            className="px-2 rounded-[5px] bg-[var(--accent)] text-[#04201C] text-[11px] font-semibold disabled:opacity-40">
                            {asking ? "…" : "Ask"}
                        </button>
                    </div>
                    {said && <p className="text-[10.5px] text-[var(--text-secondary)] leading-snug">{said}</p>}

                    {/* text search */}
                    <div className="relative">
                        <Search size={12} className="absolute left-1.5 top-1/2 -translate-y-1/2 text-[var(--text-muted)]" />
                        <input value={text} onChange={(e) => setText(e.target.value)} placeholder="Search any attribute (ID, road, locality…)"
                            className={box} style={{ paddingLeft: 22 }} />
                    </div>

                    {/* quick filters */}
                    {(presets.length > 0 || wards.length > 0 || localities.length > 0) && (
                        <div className="space-y-1.5">
                            <p className="text-[10px] leading-snug text-[var(--text-muted)]">
                                Tap filters from different groups to combine them - e.g. Non-residential + 4+ floors + a ward.
                            </p>
                            {[...new Set(counted.map((x) => x.group))].map((g) => (
                                <div key={g}>
                                    <div className="text-[9.5px] uppercase tracking-[0.08em] text-[var(--text-muted)] mb-0.5">{g}</div>
                                    <div className="flex flex-wrap gap-1">
                                        {counted.filter((x) => x.group === g).map((x) => (
                                            <button key={x.label} onClick={() => applyQuick(x.label)} title={x.title}
                                                className="rounded-full border px-2 py-0.5 text-[10.5px]"
                                                style={{ borderColor: picked[g] === x.label ? "var(--accent)" : "var(--border-default)",
                                                         background: picked[g] === x.label ? "var(--accent)" : "var(--surface-2)",
                                                         color: picked[g] === x.label ? "#04201C" : "var(--text-secondary)" }}>
                                                {x.label} <span className="opacity-70">{x.n.toLocaleString()}</span>
                                            </button>
                                        ))}
                                    </div>
                                </div>
                            ))}
                            <div className="flex flex-wrap items-center gap-2">
                                {wards.length > 0 && (
                                    <label className="flex items-center gap-1.5 text-[10.5px] text-[var(--text-muted)]">
                                        Ward
                                        <select value={ward} onChange={(e) => applyWard(e.target.value)} className={box} style={{ width: "auto" }}>
                                            <option value="">all</option>
                                            {wards.map((w) => <option key={w} value={w}>{w}</option>)}
                                        </select>
                                    </label>
                                )}
                                {localities.length > 0 && (
                                    <label className="flex min-w-0 flex-1 items-center gap-1.5 text-[10.5px] text-[var(--text-muted)]">
                                        Locality
                                        <select value={place} onChange={(e) => applyPlace(e.target.value)} className={box}>
                                            <option value="">all</option>
                                            {localities.map((l) => <option key={l} value={l}>{l}</option>)}
                                        </select>
                                    </label>
                                )}
                            </div>
                        </div>
                    )}

                    {/* conditions */}
                    {conds.map((c, i) => {
                        const f = byName[c.field];
                        const ops = f?.numeric ? OPS_NUM : OPS_TXT;
                        const set = (patch) => setConds((cs) => cs.map((x, j) => (j === i ? { ...x, ...patch } : x)));
                        return (
                            <div key={i} className="grid grid-cols-[1fr_74px_1fr_18px] gap-1 items-center">
                                <select value={c.field} onChange={(e) => set({ field: e.target.value, op: byName[e.target.value]?.numeric ? ">" : "=", value: "" })} className={box}>
                                    {[...schema].sort((a, b) => (FIELD_LABELS[a.name] ? 0 : 1) - (FIELD_LABELS[b.name] ? 0 : 1)
                                        || fieldLabel(a.name).localeCompare(fieldLabel(b.name)))
                                        .map((s) => <option key={s.name} value={s.name}>{fieldLabel(s.name)}</option>)}
                                </select>
                                <select value={c.op} onChange={(e) => set({ op: e.target.value })} className={box}>
                                    {ops.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
                                </select>
                                {["empty", "notempty"].includes(c.op) ? <span /> : f && !f.numeric && f.distinct <= 60 && c.op !== "contains" && c.op !== "in" ? (
                                    <select value={c.value ?? ""} onChange={(e) => set({ value: e.target.value })} className={box}>
                                        <option value="">—</option>
                                        {f.values.map((v) => <option key={v} value={v}>{v}</option>)}
                                    </select>
                                ) : (
                                    <input value={c.value ?? ""} onChange={(e) => set({ value: e.target.value })}
                                        placeholder={f?.numeric ? `${fmt(f.min)} – ${fmt(f.max)}` : "value"} className={box} />
                                )}
                                <button onClick={() => {
                                        // A quick filter's row takes its chip (and its other rows) with it.
                                        if (c.pick) {
                                            setPicked((pk) => Object.fromEntries(Object.entries(pk).filter(([, l]) => l !== c.pick)));
                                            setConds((cs) => cs.filter((x) => x.pick !== c.pick));
                                        } else setConds((cs) => cs.filter((_, j) => j !== i));
                                    }} title="Remove"
                                    className="text-[var(--text-muted)] hover:text-[var(--critical)]"><X size={13} /></button>
                            </div>
                        );
                    })}
                    <div className="flex items-center gap-2 flex-wrap">
                        <button onClick={() => setConds((cs) => [...cs, { field: schema[0]?.name, op: schema[0]?.numeric ? ">" : "=", value: "" }])}
                            className="inline-flex items-center gap-1 text-[11px] text-[var(--accent)]"><Plus size={12} /> Add condition</button>
                        {conds.length > 1 && (
                            <select value={match} onChange={(e) => setMatch(e.target.value)} className={box} style={{ width: "auto" }}>
                                <option value="all">all must match</option>
                                <option value="any">any may match</option>
                            </select>
                        )}
                        <select value={sort.field} onChange={(e) => setSort((s) => ({ ...s, field: e.target.value }))} className={box} style={{ width: "auto" }} title="Sort by">
                            <option value="">no sort</option>
                            {numericFields.map((f) => <option key={f.name} value={f.name}>sort: {fieldLabel(f.name)}</option>)}
                        </select>
                        {sort.field && (
                            <>
                                <select value={sort.order} onChange={(e) => setSort((s) => ({ ...s, order: e.target.value }))} className={box} style={{ width: "auto" }}>
                                    <option value="desc">largest first</option>
                                    <option value="asc">smallest first</option>
                                </select>
                                <input type="number" min="0" value={limit || ""} onChange={(e) => setLimit(Math.max(0, parseInt(e.target.value || "0", 10)))}
                                    placeholder="top N" className={box} style={{ width: 64 }} />
                            </>
                        )}
                        {(active || conds.length > 0) && (
                            <button onClick={() => { setConds([]); setText(""); setSort({ field: "", order: "desc" }); setLimit(0); setSaid(""); setPicked({}); setWard(""); setPlace(""); }}
                                className="text-[11px] text-[var(--text-muted)] hover:text-[var(--critical)] ml-auto">Clear</button>
                        )}
                    </div>

                    {/* summary */}
                    <div className="flex items-center gap-2 flex-wrap text-[11px] text-[var(--text-secondary)]">
                        <span><strong className="text-[var(--text-primary)]">{shown.toLocaleString()}</strong> of {total.toLocaleString()} match</span>
                        {numericFields.length > 0 && (
                            <select value={sumField} onChange={(e) => setSumField(e.target.value)} className={box} style={{ width: "auto" }}>
                                {numericFields.map((f) => <option key={f.name} value={f.name}>{fieldLabel(f.name)}</option>)}
                            </select>
                        )}
                        {sum && <span>total {fmt(sum.s)} · mean {fmt(sum.mean)} · {fmt(sum.mn)}–{fmt(sum.mx)}</span>}
                    </div>
                    {active && (
                        <div className="flex items-center gap-2 text-[11px]">
                            <label className="inline-flex items-center gap-1 text-[var(--text-secondary)]">
                                <input type="checkbox" checked={mode === "dim"} onChange={(e) => setMode(e.target.checked ? "dim" : "hide")} />
                                dim the rest instead of hiding
                            </label>
                            <span className="ml-auto inline-flex gap-1.5">
                                <button onClick={() => download("geojson")} disabled={!shown} className="inline-flex items-center gap-1 text-[var(--accent)] disabled:opacity-40"><Download size={11} /> GeoJSON</button>
                                <button onClick={() => download("csv")} disabled={!shown} className="inline-flex items-center gap-1 text-[var(--accent)] disabled:opacity-40"><Download size={11} /> CSV</button>
                            </span>
                        </div>
                    )}

                    {/* matches */}
                    {active && result && result.length > 0 && (
                        <div className="max-h-[220px] overflow-auto rounded-[5px] border border-[var(--border-default)]">
                            <table className="w-full text-[10.5px]">
                                <thead className="sticky top-0 bg-[var(--surface-2)]">
                                    <tr>{cols.map((c) => <th key={c} className="px-1.5 py-1 text-left font-medium text-[var(--text-muted)] whitespace-nowrap">{c}</th>)}</tr>
                                </thead>
                                <tbody>
                                    {result.slice(0, 300).map((f, i) => (
                                        <tr key={i} onClick={() => fly(f)} className="cursor-pointer hover:bg-[var(--accent)]/10 border-t border-[var(--border-default)]">
                                            {cols.map((c) => <td key={c} className="px-1.5 py-1 whitespace-nowrap max-w-[140px] truncate">{fmt(f.properties?.[c])}</td>)}
                                        </tr>
                                    ))}
                                </tbody>
                            </table>
                            {result.length > 300 && <p className="px-1.5 py-1 text-[10px] text-[var(--text-muted)]">first 300 of {result.length.toLocaleString()} shown - download for all</p>}
                        </div>
                    )}
                </div>
            )}
        </div>
    );
}

function clean(p) {
    const o = {};
    for (const [k, v] of Object.entries(p || {})) if (!INTERNAL.has(k) && !k.startsWith("_")) o[k] = v;
    return o;
}
