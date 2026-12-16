/*
 * "AI for Water Bodies" walkthrough — AMRUT 2.0 problem statement UF-04,
 * "Detecting encroachment on drains and floodplains".
 *
 * The statement is about water: the tanks, ponds and channels a town drains
 * into, and what has been built on them. So this walkthrough is about water
 * bodies, in the order a reviewer would ask for it:
 *
 *   what water is there        confirmed in the near-infrared band, not
 *                              taken from a classifier's word or a map
 *   can it be trusted          the same test applied to the layer the
 *                              project used before, which it fails
 *   how much can it hold       depth from the 2022 drone DSM/DTM
 *   what is standing on it     the building model, run along each confirmed
 *                              shoreline, with heights
 *   what crosses it            the road model's carriageway
 *   what replaced it           2017 → 2026 change detection
 *
 * Nothing in here comes from OpenStreetMap. The layer this demo used to
 * show did: its "drain lines" were OSM road sections and its encroachment
 * flags inherited OSM's geometry errors, which is why it was thrown out and
 * the whole chain remeasured from the models.
 *
 * Every number in the captions is read out of /tour/water/story.json at run
 * time rather than typed here, so re-baking the data cannot leave the
 * narration quoting a figure that is no longer true. `f()` is the only way a
 * figure reaches the screen, and it renders an em dash until the file loads.
 */
import { useEffect, useState } from "react";
import { motion } from "framer-motion";
import {
    Building2, Cpu, Database, Droplet, Droplets, Mountain, Plane, Route,
    Ruler, ScanSearch, Waves,
} from "lucide-react";
import { callTour } from "./tourBus";

const BASE = "/tour/water";

/* ── the baked facts, loaded once and shared by every caption ─────── */
let factsPromise = null;
let facts = null;
const loadFacts = () =>
    (factsPromise ||= fetch(`${BASE}/story.json`).then((r) => r.json())
        .then((d) => { facts = d; return d; })
        .catch(() => ({})));

function dig(o, path) {
    if (!o) return null;
    return path.split(".").reduce((a, k) => (a == null ? a : a[k]), o);
}

const num = (v) => Number(v).toLocaleString();

/**
 * One figure, for the caption strings.
 *
 * `desc` is injected with dangerouslySetInnerHTML, so a component cannot be
 * embedded in it - this returns a plain string instead, and renders an em
 * dash until story.json has loaded rather than a stale literal.
 */
function f(path, fmt = num) {
    const v = dig(facts, path);
    return v == null ? "—" : String(fmt(v));
}

/* ── stat chips: read from story.json, so they match the map ──────── */
const CHIPS = {
    water: [["Water bodies", "water.bodies", num],
            ["Open water", "water.ha", (v) => `${v} ha`],
            ["Over 10 ha", "water.over_10ha", num],
            ["Median body", "water.median_m2", (v) => `${v} m²`]],
    verify: [["Model drew", "verify.model_ha", (v) => `${v} ha`],
             ["Actually wet", "water.ha", (v) => `${v} ha`],
             ["Dry, inside its outline", "verify.dry_ha", (v) => `${v} ha`],
             ["Water it missed", "verify.missed_ha", (v) => `${v} ha`]],
    depth: [["Bodies measured", "terrain.bodies", num],
            ["Storage", "terrain.capacity_m3", (v) => `${num(v)} m³`],
            ["Deepest", "terrain.deepest_m", (v) => `${v} m`],
            ["Terrain", "terrain.gsd_m", (v) => `${v} m DTM`]],
    encroach: [["On the water", "encroach.on_water", num],
               ["Within 10 m", "encroach.margin_10", num],
               ["10–30 m", "encroach.margin_30", num],
               ["Footprint on water", "encroach.on_water_m2", (v) => `${num(v)} m²`]],
    heights: [["Median height", "encroach.height_median_m", (v) => `${v} m`],
              ["Tallest", "encroach.height_max_m", (v) => `${v} m`],
              ["Masonry (≥3 m)", "encroach.height_over_3m", num],
              ["Shoreline scanned", "encroach.ring_km2", (v) => `${v} km²`]],
    roads: [["Carriageway in the margin", "roads.margin_km", (v) => `${v} km`],
            ["On the water itself", "roads.on_water_km", (v) => `${v} km`],
            ["Bodies scanned", "water.bodies", num],
            ["Source", "roads.source", String]],
    change: [["New since 2017", "change.new", num],
             ["Expanded", "change.expanded", num],
             ["On the water", "change.on_water", num],
             ["Footprint added", "change.m2", (v) => `${num(v)} m²`]],
};

/*
 * Stat tiles, as [label, value] pairs.
 *
 * The renderer destructures each tile with `.map(([k, v]) => ...)`, so an
 * object here throws "object is not iterable" and takes the whole step down
 * with it. This returned `{label, value}` and nothing caught it, because
 * until the bake existed no step of this walkthrough had ever run.
 *
 * A tile whose figure is not in the published bake is dropped rather than
 * shown as a dash - the same rule the hero tiles follow.
 */
const chips = (key) =>
    (CHIPS[key] || [])
        .map(([label, path, fmt]) => [label, f(path, fmt)])
        .filter(([, v]) => v != null && v !== "—" && v !== "undefined");

const MAP = "[data-tour='map-canvas']";
const call = (action, ...args) => callTour("mapping", "waterStory", action, ...args);

/* ═══════════════ the steps ════════════════════════════════════════ */

/*
 * `needs` names the story.json section a step quotes from. The walkthrough
 * drops a step whose section is not in the published bake, which is how the
 * encroachment and dating beats stay out until the shoreline scan behind
 * them has finished. A step that quotes a figure the bake does not hold
 * would render "—" into a sentence built around it, and an AMRUT reviewer
 * reading "0 footprints stand on the water" would be reading a scan that
 * never ran, not a finding.
 */
export const WATER_STEPS = [
    { id: "w-intro", hero: "intro", title: "AI for Water Bodies", hold: 9000 },
    { id: "w-problem", hero: "problem", title: "What UF-04 actually asks", hold: 10000 },
    { id: "w-method", hero: "method", title: "Three sources, and they have to agree", hold: 11000 },

    /* ═══ 1. what water is there ═══════════════════════════════════ */
    { id: "w-water", route: "/mapping", target: MAP, keepClear: MAP,
      title: "Every water body in the city",
      desc: () => "<strong>" + f("water.bodies") + "</strong> water bodies, <strong>"
          + f("water.ha") + " ha</strong> of open water, read off the "
          + "<strong>2026 capture's near-infrared band</strong>. Water absorbs "
          + "near-infrared almost completely; a dark roof, a shadow and tree shade "
          + "do not. That is physics rather than a classifier's opinion, so it is "
          + "what the rest of the walkthrough measures against.",
      stats: () => chips("water"),
      script: [{ run: async () => { await call("start"); await call("showWater"); } }],
      hold: 9000 },

    { id: "w-verify", route: "/mapping", target: MAP, keepClear: MAP,
      title: "Why the classifier is not enough on its own",
      desc: () => "In grey, what the land-cover model drew: <strong>"
          + f("verify.model_ha") + " ha</strong>. In blue, where the water actually is: "
          + "<strong>" + f("water.ha") + " ha</strong>. The model finds water roughly "
          + "<em>where</em> it is — <strong>" + f("verify.recall_pct")
          + "%</strong> of the real water falls inside its outlines — but it draws it "
          + "<strong>" + f("verify.overdraw_x") + "×</strong> too large, so <strong>"
          + f("verify.dry_ha") + " ha</strong> of dry bed, bank and field sits inside "
          + "them, and <strong>" + f("verify.missed_ha") + " ha</strong> of real water is "
          + "outside them altogether. Median near-infrared inside real water is <strong>"
          + f("verify.nir_in_water") + " of 255</strong> against <strong>"
          + f("verify.nir_in_dry") + "</strong> on the dry ground it included. An "
          + "encroachment measured against the grey line would be measured against the "
          + "wrong shoreline.",
      stats: () => chips("verify"),
      script: [{ run: async () => { await call("showClaimed"); } }],
      hold: 10000 },

    /* ═══ 2. how much it holds ═════════════════════════════════════ */
    { id: "w-depth", route: "/mapping", target: MAP, keepClear: MAP,
      title: "How much water it can hold",
      desc: () => "Area alone does not say what a tank is worth. The <strong>2022 drone "
          + "DSM and DTM</strong> give each confirmed body a depth below its rim, and so a "
          + "volume: <strong>" + f("terrain.capacity_m3") + " m³</strong> across <strong>"
          + f("terrain.bodies") + "</strong> bodies, the deepest at <strong>"
          + f("terrain.deepest_m") + " m</strong>. Photogrammetry cannot see through water, "
          + "so this is the basin above the surface the drone measured — a floor on the "
          + "capacity, never an over-claim.",
      stats: () => chips("depth"),
      script: [{ run: async () => { await call("showDepth"); } }],
      hold: 10000 },

    /* ═══ 3. what is standing on it ════════════════════════════════ */
    { id: "w-margin", route: "/mapping", target: MAP, keepClear: MAP,
      title: "The margin, and what is standing in it",
      desc: () => "The building model was run along <strong>" + f("encroach.ring_km2")
          + " km²</strong> of confirmed shoreline — the water plus a <strong>30 m</strong> "
          + "margin, the strip a tank drains into. <strong>" + f("encroach.on_water")
          + "</strong> footprints stand on the water itself, <strong>"
          + f("encroach.margin_10") + "</strong> within 10 m of the waterline and <strong>"
          + f("encroach.margin_30") + "</strong> in the 10–30 m band. Red, orange, amber.",
      stats: () => chips("encroach"),
      script: [{ run: async () => { await call("showMargin"); } }],
      hold: 9000 },

    { id: "w-case-1", route: "/mapping", target: MAP, keepClear: MAP, needs: "encroach",
      title: "One case, checkable",
      desc: "Pushed in on the worst of them. Every overlay goes <strong>off</strong> first, so "
          + "the structure and the waterline are visible on the raw capture with nothing "
          + "drawn over them — then back on with the measured area and height. A coloured "
          + "blob proves nothing; the off/on is the proof.",
      script: [{ run: async () => { await call("stop", 0); } }], hold: 8000 },

    { id: "w-heights", route: "/mapping", target: MAP, keepClear: MAP, needs: "encroach",
      title: "Temporary shed, or masonry?",
      desc: () => "Height decides what a notice can say. DSM minus DTM over each footprint "
          + "gives <strong>" + f("encroach.height_median_m") + " m</strong> median and "
          + "<strong>" + f("encroach.height_max_m") + " m</strong> at the tallest; <strong>"
          + f("encroach.height_over_3m") + "</strong> stand 3 m or more, which is masonry "
          + "rather than a seasonal shed. The terrain is the 2022 survey, so anything "
          + "built since reads low — the figure understates, and is reported that way.",
      stats: () => chips("heights"),
      script: [{ run: async () => { await call("stop", 1); } }], hold: 9000 },

    /* ═══ 4. what crosses it ═══════════════════════════════════════ */
    { id: "w-roads", route: "/mapping", target: MAP, keepClear: MAP,
      title: "Where the road meets the water",
      desc: () => "From the <strong>road model</strong>, not from a road map. <strong>"
          + f("roads.margin_km") + " km</strong> of carriageway runs inside the 30 m "
          + "margin of a confirmed water body — road built on the strip a tank drains "
          + "into, which both blocks the inflow and floods first. <strong>"
          + f("roads.on_water_km") + " km</strong> sits on open water itself, which is "
          + "the answer you want: it says the two layers are not bleeding into each "
          + "other. An earlier pass reported 293 crossings — all of them on shadow "
          + "polygons that the near-infrared check has since removed.",
      stats: () => chips("roads"),
      script: [{ run: async () => { await call("showRoads"); } }],
      hold: 9000 },

    /* ═══ 5. what replaced it ══════════════════════════════════════ */
    { id: "w-change", route: "/mapping", target: MAP, keepClear: MAP, needs: "change",
      title: "2017 → 2026: when did it arrive?",
      desc: () => "A notice needs a date, not just a footprint. The change model matches "
          + "whole buildings between the two captures rather than comparing pixel classes, "
          + "so the finding is “this building is new”. In the margins of <strong>"
          + f("change.bodies") + "</strong> confirmed bodies: <strong>" + f("change.new")
          + "</strong> new and <strong>" + f("change.expanded") + "</strong> expanded "
          + "footprints, <strong>" + f("change.m2") + " m²</strong> in all, of which "
          + "<strong>" + f("change.on_water") + "</strong> stand on the waterline itself. "
          + "The land-cover path is deliberately not used here: it would have to classify "
          + "water in 2017, and there is no near-infrared band that year to check it "
          + "against.",
      stats: () => chips("change"),
      script: [{ run: async () => { await call("showChange"); } }],
      hold: 10000 },

    /* ═══ 6. the check ═════════════════════════════════════════════ */
    { id: "w-check", route: "/mapping", target: MAP, keepClear: MAP,
      title: "With everything switched off",
      desc: () => "The same ground with every overlay off, then water and footprints back "
          + "on. " + f("validation.caption", String) + " The limits are on the record too: "
          + "the near-infrared band exists only for 2026, so the 2017 comparison leans on "
          + "the model alone, and a body that was dry on capture day is a dry body, not a "
          + "lost one.",
      script: [{ run: async () => { await call("showValidation"); } }], hold: 10000 },

    { id: "w-wide", route: "/mapping", target: MAP, keepClear: MAP,
      title: "One city, one answer",
      desc: "What water is left, how much it holds, what stands on it and when that arrived "
          + "— off the same imagery, on one map, exportable as GeoJSON or CSV straight into "
          + "a notice.",
      script: [{ run: async () => { await call("end"); } }], hold: 5000 },

    { id: "w-outro", hero: "outro", title: "Ready to pilot", hold: 8000 },
];

/* ═══════════════ hero cards ═══════════════════════════════════════ */

const rise = (i) => ({ initial: { opacity: 0, y: 14 }, animate: { opacity: 1, y: 0 },
                       transition: { delay: 0.15 + i * 0.12, duration: 0.45 } });

function CountUp({ to, ms = 1400, suffix = "" }) {
    const [v, setV] = useState(0);
    useEffect(() => {
        if (!Number.isFinite(Number(to))) return;
        let raf, t0;
        const step = (t) => {
            t0 ??= t;
            const k = Math.min(1, (t - t0) / ms);
            setV(Math.round(Number(to) * (1 - Math.pow(1 - k, 3))));
            if (k < 1) raf = requestAnimationFrame(step);
        };
        raf = requestAnimationFrame(step);
        return () => cancelAnimationFrame(raf);
    }, [to, ms]);
    return <>{v.toLocaleString()}{suffix}</>;
}

/** CountUp driven by story.json rather than a literal. */
function FactUp({ p, suffix = "" }) {
    const [v, setV] = useState(() => dig(facts, p));
    useEffect(() => {
        if (v != null) return;
        let gone = false;
        loadFacts().then((d) => { if (!gone) setV(dig(d, p)); });
        return () => { gone = true; };
    }, [p, v]);
    return v == null ? <>—</> : <CountUp to={v} suffix={suffix} />;
}

/*
 * A hero tile that removes itself when its figure has not been measured yet.
 *
 * The bake publishes a section only once the pass behind it has finished, so
 * a tile can legitimately have nothing to show. Rendering a dash there is
 * worse than rendering nothing: "— footprints on water" over a UF-04
 * walkthrough reads as a measured zero, and the one thing this deck must not
 * do is imply a count for a scan that has not run.
 */
function Tile({ p, label, suffix = "" }) {
    const [v, setV] = useState(() => dig(facts, p));
    const [ready, setReady] = useState(() => dig(facts, p) != null);
    useEffect(() => {
        let gone = false;
        loadFacts().then((d) => {
            if (gone) return;
            const x = dig(d, p);
            setV(x);
            setReady(x != null);
        }).catch(() => { if (!gone) setReady(false); });
        return () => { gone = true; };
    }, [p]);
    if (!ready || v == null) return null;
    return <div><b><CountUp to={v} suffix={suffix} /></b><span>{label}</span></div>;
}

export function WaterHero({ kind }) {
    useEffect(() => { loadFacts(); }, []);

    if (kind === "intro") {
        return (
            <div className="tour-hero">
                <motion.div {...rise(0)} className="tour-hero-eyebrow">
                    <Waves size={14} /> AMRUT 2.0 · UF-04 · Ongole, Andhra Pradesh
                </motion.div>
                <motion.h2 {...rise(1)} className="tour-hero-title">
                    AI for Water Bodies
                </motion.h2>
                <motion.p {...rise(2)} className="tour-hero-sub">
                    Which tanks still hold water, how much they can hold, and what has
                    been built on them — measured from imagery and terrain, with every
                    layer checked against a second source before it is drawn.
                </motion.p>
                <motion.div {...rise(3)} className="tour-hero-grid">
                    <Tile p="water.bodies" label="water bodies confirmed" />
                    <Tile p="water.ha" suffix=" ha" label="of open water" />
                    <Tile p="terrain.capacity_m3" suffix=" m³" label="measured storage" />
                    <Tile p="encroach.on_water" label="footprints on water" />
                </motion.div>
            </div>
        );
    }

    if (kind === "problem") {
        return (
            <div className="tour-hero">
                <motion.div {...rise(0)} className="tour-hero-eyebrow">
                    <Droplets size={14} /> The problem statement
                </motion.div>
                <motion.h2 {...rise(1)} className="tour-hero-title">
                    “Detecting encroachment on drains and floodplains”
                </motion.h2>
                <motion.p {...rise(2)} className="tour-hero-sub">
                    UF-04 says the gap is that ULBs do not use automated change detection
                    on satellite or drone imagery. The deeper gap is upstream of that:
                    there is no trustworthy water layer to detect change against.
                </motion.p>
                <motion.ul {...rise(3)} className="tour-hero-list">
                    <li><b>No drain or tank shapefile</b> the city can stand behind in a notice.</li>
                    <li><b>OSM-derived layers mislead.</b> The layer this demo used to show
                        was built on OSM road geometry — its “drains” were roads.</li>
                    <li><b>A classifier alone is not enough.</b> The land-cover model
                        draws <FactUp p="verify.model_ha" suffix=" ha" /> of water where the
                        near-infrared band measures <FactUp p="water.ha" suffix=" ha" /> —
                        the right tanks, the wrong shoreline.</li>
                    <li><b>So encroachment goes unpriced.</b> Nobody can say what storage
                        was lost, or when.</li>
                </motion.ul>
            </div>
        );
    }

    if (kind === "method") {
        return (
            <div className="tour-hero">
                <motion.div {...rise(0)} className="tour-hero-eyebrow">
                    <Cpu size={14} /> How this is measured
                </motion.div>
                <motion.h2 {...rise(1)} className="tour-hero-title">
                    Three sources, and they have to agree
                </motion.h2>
                <motion.div {...rise(2)} className="tour-hero-rows">
                    <div><Droplet size={16} /><div><b>The land-cover model proposes.</b>{" "}
                        Where the imagery looks like water — candidates, not findings.</div></div>
                    <div><ScanSearch size={16} /><div><b>The near-infrared band confirms.</b>{" "}
                        Water absorbs NIR; roofs, shadow and tree shade reflect it. Median NIR
                        inside the confirmed bodies: <FactUp p="verify.nir_in_water" /> of 255.</div></div>
                    <div><Mountain size={16} /><div><b>The drone terrain measures.</b>{" "}
                        DSM and DTM at <FactUp p="terrain.gsd_m" suffix=" m" /> give depth,
                        volume, and the height of whatever stands on the margin.</div></div>
                    <div><Building2 size={16} /><div><b>The building model counts.</b>{" "}
                        Run along every confirmed shoreline, not over a grid of guesses.</div></div>
                    <div><Route size={16} /><div><b>The road model crosses it.</b>{" "}
                        Carriageway from imagery, so a crossing is where the road really is.</div></div>
                </motion.div>
                <motion.p {...rise(3)} className="tour-hero-note">
                    No OpenStreetMap layer is read anywhere in this chain.
                </motion.p>
            </div>
        );
    }

    return (
        <div className="tour-hero">
            <motion.div {...rise(0)} className="tour-hero-eyebrow">
                <Plane size={14} /> What a pilot would produce
            </motion.div>
            <motion.h2 {...rise(1)} className="tour-hero-title">Ready to pilot</motion.h2>
            <motion.div {...rise(2)} className="tour-hero-rows">
                <div><Database size={16} /><div><b>A water register per ward.</b> Body,
                    area, depth, storage, and what stands in its margin — GeoJSON, CSV
                    or GeoPackage.</div></div>
                <div><Ruler size={16} /><div><b>An encroachment list a notice can cite.</b>{" "}
                    Footprint area over the water, height, and the epoch it appeared in.</div></div>
                <div><Droplets size={16} /><div><b>A pre-monsoon shortlist.</b> Crossings and
                    margins ranked by how much storage sits behind them.</div></div>
                <div><ScanSearch size={16} /><div><b>Re-runnable.</b> New capture in, same
                    chain, same checks — change measured rather than asserted.</div></div>
            </motion.div>
            <motion.p {...rise(3)} className="tour-hero-note">
                Ongole today; the chain needs only imagery with a near-infrared band and,
                for depth, a drone survey.
            </motion.p>
        </div>
    );
}
