/*
 * "AI for Drains & Floodplains" walkthrough — AMRUT 2.0 problem statement
 * UF-04, "Detecting encroachment on drains and floodplains".
 *
 * That statement's own gap is that automated change detection from satellite
 * or drone imagery is not used by ULBs. This walkthrough does not propose
 * building that; it plays what the Ongole survey has already produced, in the
 * order a reviewer would ask for it:
 *
 *   where a drain has to be  (terrain, not a shapefile the city does not have)
 *   where water stands       (terrain)
 *   what is standing in it   (surveyed, with measured height and volume)
 *   when it arrived          (2017 -> 2026 change detection)
 *   does it agree            (the two layers checked against each other)
 *
 * Every number in the captions is read out of /tour/drains/story.json at run
 * time rather than typed here, so re-baking the data cannot leave the
 * narration quoting a figure that is no longer true. `n()` is the only way a
 * figure reaches the screen, and it renders an em dash until the file loads.
 */
import { useEffect, useState } from "react";
import { motion } from "framer-motion";
import {
    Building2, Cpu, Database, Droplets, Plane, Route, Ruler, ScanSearch, Waves,
} from "lucide-react";
import { callTour } from "./tourBus";

const BASE = "/tour/drains";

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
    network: [["Road scored", "survey.road_km_scored", (v) => `${v} km`],
              ["Drain lines", "drain.sections", num],
              ["Of that", "drain.km", (v) => `${v} km`],
              ["Cut a channel", "drain.crosses_channel", num]],
    flood: [["Depressions", "flood.depressions", num],
            ["Surface", "flood.area_m2", (v) => `${num(v)} m²`],
            ["Water held", "flood.volume_m3", (v) => `${num(v)} m³`],
            ["Deepest", "flood.deepest_m", (v) => `${Math.round(v * 100)} cm`]],
    standing: [["Structures", "standing.structures_in_zone", num],
               ["Obstructions", "standing.obstructions_in_zone", num],
               ["Median height", "standing.structures_zone_height_median_m", (v) => `${v} m`],
               ["Tallest", "standing.structures_zone_height_max_m", (v) => `${v} m`]],
    highrisk: [["On HIGH risk", "standing.structures_high_risk", num],
               ["High sections", "survey.risk_high", num],
               ["Medium", "survey.risk_medium", num],
               ["Surveyed total", "survey.encroachment_all", num]],
    change: [["Footprints", "change.footprints", num],
             ["New", "change.new", num],
             ["Expanded", "change.expanded", num],
             ["On the network", "change.in_zone", num]],
    changeZone: [["New", "change.in_zone_new", num],
                 ["Expanded", "change.in_zone_expanded", num],
                 ["Footprint", "change.in_zone_area_m2", (v) => `${num(v)} m²`],
                 ["Largest", "change.in_zone_largest_m2", (v) => `${num(v)} m²`]],
    check: [["Surveyed here", "validation.surveyed_in_change_ground", num],
            ["Also detected", "validation.covered_by_a_change_footprint", num],
            ["Agreement", "validation.agreement_pct", (v) => `${v} %`],
            ["Flow cut-off", "method.flow_acc_p90", num]],
};

/** Resolve a chip set against story.json; the tour renderer wants [k, v] pairs. */
function chips(key) {
    return (CHIPS[key] || []).map(([label, path, fmt]) => {
        const raw = dig(facts, path);
        return [label, raw == null ? "—" : String(fmt ? fmt(raw) : raw)];
    });
}

const MAP = '[data-tour="map-canvas"]';
const call = (action, ...a) => callTour("mapping", "drainsStory", action, ...a);

export const DRAINS_STEPS = [
    { id: "d-intro", hero: "intro", title: "AI for Drains & Floodplains", hold: 6000 },
    { id: "d-problem", hero: "problem", title: "The gap this closes", hold: 7500 },
    { id: "d-method", hero: "method", title: "How a drain is found without a drain map", hold: 8000 },

    /* ═══ 1. the network, off the terrain ═══════════════════════════ */
    { id: "d-start", route: "/mapping", target: MAP, keepClear: MAP,
      title: "Ongole, flown at 3 cm",
      desc: "The city we surveyed. What follows is read off its own <strong>surface and terrain models</strong> — not off a drain map, because the city does not have one.",
      script: [{ run: async () => {
          await callTour("mapping", "setBaseMap", "satellite-streets-v12");
          await callTour("mapping", "waitIdle");
          await call("start");
      } }], hold: 3500 },

    { id: "d-network", route: "/mapping", target: MAP, keepClear: MAP,
      title: "Where a drain has to be",
      desc: () => "Flow accumulation from the DSM and DTM says where runoff concentrates. The road sections in its <strong>top decile</strong>, plus those cutting a natural channel, are the drainage network — <strong>" + f("drain.km") + " km</strong> of it. Colour is the survey's own waterlogging verdict for that section: dark blue is <strong>high risk</strong>.",
      stats: () => chips("network"),
      script: [{ run: async () => { await call("showDrains"); } }], hold: 7000 },

    { id: "d-flood", route: "/mapping", target: MAP, keepClear: MAP,
      title: "Where water stands",
      desc: () => "Depressions found by filling the ground in from its edges and subtracting — what is left is a basin. Kept here only where the terrain says at least <strong>20 cm</strong> stands: <strong>" + f("flood.depressions") + "</strong> of them, holding <strong>" + f("flood.volume_m3") + " m³</strong>. This is the floodplain, measured rather than drawn.",
      stats: () => chips("flood"),
      script: [{ run: async () => { await call("showFlood"); } }], hold: 7000 },

    /* ═══ 2. what is standing in it ════════════════════════════════ */
    { id: "d-standing", route: "/mapping", target: MAP, keepClear: MAP,
      title: "What is standing in it",
      desc: () => "The surveyed encroachment layer, filtered to the network: <strong>" + f("standing.obstructions_in_zone") + "</strong> obstructions in orange and <strong>" + f("standing.structures_in_zone") + "</strong> permanent <strong>structures</strong> in red. The grey outlines are the rest of the surveyed structures — the finding is a subset of a bigger layer, not a hand-picked list.",
      stats: () => chips("standing"),
      script: [{ run: async () => { await call("showStanding"); } }], hold: 7500 },

    /* Three cases, each checked against the raw ortho. A coloured polygon is
     * an assertion; switching it off and leaving the object visible is
     * evidence, and it is the beat that survives a sceptical reviewer. */
    ...[0, 1, 2].map((i) => ({
        id: `d-case-${i}`, route: "/mapping", target: MAP, keepClear: MAP,
        title: `Case ${i + 1} — on the drain line`,
        desc: "Pushed in, then <strong>every layer switched off</strong> so the structure is visible on the raw 3 cm ortho, and back on with what the terrain measured: footprint, height and volume. Check it yourself — that is the point of the off/on.",
        script: [{ run: async () => { await call("stop", i); } }], hold: 2000,
    })),

    { id: "d-highrisk", route: "/mapping", target: MAP, keepClear: MAP,
      title: "The ones that matter most",
      desc: () => "Of the <strong>" + f("survey.encroachment_all") + "</strong> surveyed objects, <strong>" + f("standing.structures_high_risk") + "</strong> permanent structures sit on a section the survey independently scored <strong>HIGH</strong> for waterlogging. Two different tests — what blocks the flow, and where water already collects — landing on the same places. That intersection is the enforcement list.",
      stats: () => chips("highrisk"),
      hold: 7500 },

    /* ═══ 3. when it arrived ═══════════════════════════════════════ */
    { id: "d-change", route: "/mapping", target: MAP, keepClear: MAP,
      title: "When did it arrive?",
      desc: () => "The surveyed layer says what stands there now. Change detection says <strong>when it appeared</strong> — which is the difference between a notice and an argument. <strong>" + f("change.footprints") + "</strong> footprints changed between <strong>2017 and 2026</strong> over this ground, in grey.",
      stats: () => chips("change"),
      script: [{ run: async () => { await call("showChange"); } }], hold: 7000 },

    { id: "d-change-zone", route: "/mapping", target: MAP, keepClear: MAP,
      title: "Built on the drainage since 2017",
      desc: () => "Of those, <strong>" + f("change.in_zone") + "</strong> stand on a drain line or inside a flood depression — <strong>" + f("change.in_zone_new") + "</strong> newly built and <strong>" + f("change.in_zone_expanded") + "</strong> expanded, <strong>" + f("change.in_zone_area_m2") + " m²</strong> in all. Red is new, amber is expanded. Each resolves to a ward and a street from the 2017 survey record it stands on.",
      stats: () => chips("changeZone"),
      hold: 7000 },

    { id: "d-change-case", route: "/mapping", target: MAP, keepClear: MAP,
      title: "The largest one, on the ortho",
      desc: "The biggest new footprint on the network, pushed in and validated the same way: layers off — <strong>this ground was open in 2017</strong> — then back on with its area, which line it sits on, and the ward it belongs to.",
      script: [{ run: async () => { await call("changeStop"); } }], hold: 2500 },

    /* ═══ 4. the check ═════════════════════════════════════════════ */
    { id: "d-check", route: "/mapping", target: MAP, keepClear: MAP,
      title: "Do the two agree?",
      desc: () => "Both layers drawn together over the change run's own ground. <strong>" + f("validation.covered_by_a_change_footprint") + " of " + f("validation.surveyed_in_change_ground") + "</strong> independently surveyed obstructions here are also covered by a change footprint. A small sample, and stated as one — but the two methods are not seeing different towns.",
      stats: () => chips("check"),
      script: [{ run: async () => { await call("showValidation"); } }], hold: 8000 },

    { id: "d-wide", route: "/mapping", target: MAP, keepClear: MAP,
      title: "One area, three answers",
      desc: "Who encroached, where it floods, and when it was built — off the same imagery, on one map, exportable as GeoJSON or CSV straight into a notice.",
      script: [{ run: async () => { await call("end"); } }], hold: 5000 },

    { id: "d-outro", hero: "outro", title: "Ready to pilot", hold: 8000 },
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

function Intro() {
    const pillars = [
        [Waves, "Drainage network", "Read off the terrain, not a drain map", "live"],
        [Droplets, "Flood depressions", "Depth and volume measured per basin", "live"],
        [Building2, "Encroachment", "Footprint, height and volume per object", "live"],
        [ScanSearch, "2017 → 2026 change", "What appeared, and where it appeared", "live"],
    ];
    return (
        <div className="rh-intro">
            <motion.div {...rise(0)} className="rh-kicker">AMRUT 2.0 · UF-04 · Urban flooding</motion.div>
            <motion.h1 {...rise(1)} className="rh-title">AI for Drains <span>&amp; Floodplains</span></motion.h1>
            <motion.p {...rise(2)} className="rh-sub">
                Encroachment on drains and floodplains, found automatically from drone and
                satellite imagery over Ongole — <FactUp p="survey.road_km_scored" suffix=" km" /> of
                road scored against its own terrain model, every object in the way measured, and
                every one of them dated against 2017.
            </motion.p>
            <div className="rh-pillars">
                {pillars.map(([Icon, t, d, s], i) => (
                    <motion.div key={t} {...rise(3 + i)} className={`rh-pillar ${s}`}>
                        <Icon size={20} />
                        <div className="rh-pillar-t">{t}</div>
                        <div className="rh-pillar-d">{d}</div>
                        <span className="rh-pillar-s">Live in this demo</span>
                    </motion.div>
                ))}
            </div>
        </div>
    );
}

function Problem() {
    const gaps = [
        ["What ULBs have", "A complaint register, and a drain network that exists mostly in institutional memory"],
        ["What the statement says", "“Automated change detection using satellite or drone imagery is not used by ULBs”"],
        ["What is missing", "Not the imagery — the join. Nobody connects a new building to the drain it was built on"],
        ["What this does", "Makes that join, and dates it, so an encroachment resolves to a ward, a street and a year"],
    ];
    return (
        <div className="rh-impact">
            <motion.div {...rise(0)} className="rh-kicker">Problem statement UF-04</motion.div>
            <motion.h2 {...rise(1)} className="rh-h2">Detecting encroachment on drains and floodplains</motion.h2>
            <div className="rh-out">
                {gaps.map(([t, d], i) => (
                    <motion.div key={t} {...rise(2 + i)} className="rh-out-item"><b>{t}</b><span>{d}</span></motion.div>
                ))}
            </div>
        </div>
    );
}

function Method() {
    const nodes = [
        [Plane, "Capture", "3 cm drone ortho + DSM/DTM; 28–30 cm satellite for 2017 and 2026"],
        [Ruler, "Terrain", "Flow accumulation and fill-minus-ground: the drain line and the basin"],
        [Cpu, "Detection", "Footprints from imagery, then 2017 → 2026 change over the same ground"],
        [Route, "The join", "What stands within 6 m of a drain line, or inside a depression"],
        [Database, "The record", "Ward, street and land use from the 2017 survey it stands on"],
    ];
    return (
        <div className="rh-pipe">
            <motion.div {...rise(0)} className="rh-kicker">Method</motion.div>
            <motion.h2 {...rise(1)} className="rh-h2">How a drain is found without a drain map</motion.h2>
            <div className="rh-flow">
                {nodes.map(([Icon, t, d], i) => (
                    <div key={t} className="rh-flow-item">
                        <motion.div className="rh-node" initial={{ opacity: 0, scale: 0.7 }}
                            animate={{ opacity: 1, scale: 1 }}
                            transition={{ delay: 0.35 + i * 0.4, type: "spring", stiffness: 220, damping: 18 }}>
                            <div className="rh-node-icon"><Icon size={22} /></div>
                            <div className="rh-node-t">{t}</div>
                            <div className="rh-node-d">{d}</div>
                        </motion.div>
                        {i < nodes.length - 1 && (
                            <motion.div className="rh-link" initial={{ scaleX: 0 }} animate={{ scaleX: 1 }}
                                transition={{ delay: 0.6 + i * 0.4, duration: 0.4 }}><span className="rh-packet" /></motion.div>
                        )}
                    </div>
                ))}
            </div>
        </div>
    );
}

function Outro() {
    const nums = [
        ["drain.km", "km of drainage network, from terrain", " km"],
        ["flood.depressions", "flood depressions measured", ""],
        ["standing.structures_high_risk", "structures on high-risk sections", ""],
        ["change.in_zone", "built on the network since 2017", ""],
    ];
    const out = [
        ["Pilot scope", "One ULB, one flight, one satellite pair — the whole chain already runs end to end"],
        ["What a ULB gets", "A dated encroachment list per ward, with footprint, height and the drain line it blocks"],
        ["Honest limits", "The terrain model is the 2022 Ongole flight; the validation sample here is small and stated as such"],
        ["Next", "Sentinel-2 for continuous city-wide water extent and quality, between flights"],
    ];
    return (
        <div className="rh-impact">
            <motion.div {...rise(0)} className="rh-kicker">Ongole · delivered, not proposed</motion.div>
            <div className="rh-nums">
                {nums.map(([p, l, s], i) => (
                    <motion.div key={p} {...rise(1 + i)} className="rh-num">
                        <div className="rh-num-v"><FactUp p={p} suffix={s} /></div>
                        <div className="rh-num-l">{l}</div>
                    </motion.div>
                ))}
            </div>
            <div className="rh-out">
                {out.map(([t, d], i) => (
                    <motion.div key={t} {...rise(5 + i)} className="rh-out-item"><b>{t}</b><span>{d}</span></motion.div>
                ))}
            </div>
        </div>
    );
}

export function DrainsHero({ kind }) {
    return { intro: <Intro />, problem: <Problem />, method: <Method />, outro: <Outro /> }[kind] || null;
}

// Warm the facts as soon as the module is imported: the first caption is on
// screen within a second of the tour opening, and an em dash in a headline
// figure is the one thing a demo cannot afford.
loadFacts();
