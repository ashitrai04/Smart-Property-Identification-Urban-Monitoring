import { useState, useEffect, useLayoutEffect, useRef, useCallback } from "react";
import { useNavigate, useLocation } from "react-router-dom";
import { motion, AnimatePresence } from "framer-motion";
import { Play, Pause, ChevronRight, Compass, Fish, MapPin, Upload as UploadIcon, BarChart2, Layers, Database, Waves, Droplets } from "lucide-react";
import { callTour, fetchFile, sleep, waitForEl } from "../tour/tourBus";
import { ROADS_STEPS, RoadsHero } from "../tour/roadsTour";
import { WATER_STEPS, WaterHero } from "../tour/waterTour";
// Only to ask whether the walkthrough's data is published; the story
// itself is driven through callTour, like every other tour here.
import { available as waterAvailable, sections as waterSections } from "../tour/waterStory";
import { DRAINS_STEPS, DrainsHero } from "../tour/drainsTour";
import { PLATFORM_STEPS, loadBaked, loadLegends } from "../tour/platformSteps";
import { INLAND_STEPS, InlandWaterHero } from "../tour/inlandWaterTour";
import "./PlatformTour.css";

// Set a React-controlled <select>/<input> the way a real user would —
// through the native setter so React's onChange fires.
function setNativeValue(el, value) {
    if (!el) return;
    const proto = el instanceof HTMLSelectElement ? HTMLSelectElement.prototype
        : el instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype
            : HTMLInputElement.prototype;
    const setter = Object.getOwnPropertyDescriptor(proto, "value")?.set;
    if (setter) setter.call(el, value); else el.value = value;
    el.dispatchEvent(new Event("input", { bubbles: true }));
    el.dispatchEvent(new Event("change", { bubbles: true }));
}

// Poll an arbitrary condition (used to wait for real task completion).
async function waitUntil(fn, timeout = 30000, interval = 400) {
    const t0 = Date.now();
    while (Date.now() - t0 < timeout) {
        try { if (fn()) return true; } catch (_) { /* keep polling */ }
        await sleep(interval);
    }
    return false;
}

/*
 * Each step: spotlight `target`, show guidance copy, then run `script` —
 * a sequence of sub-actions where the cursor GLIDES to the actual control,
 * presses it (ripple), and the real click / real select-change happens.
 *   { sel, click:true }          → glide + real el.click()
 *   { sel, select:"v" }          → glide + set a real <select> value
 *   { sel, input:"v" }           → glide + type a real <input> value
 *   { sel, run: fn }             → glide + ripple, then run fn (for file "uploads")
 *   { wait: ms }                 → pause so the result can be watched
 * `waitFor` polls until the real task finishes (AI runs, stats, reports).
 */
/*
 * Tours: the platform walkthrough and the themed ones.
 *
 * `water` answers AMRUT 2.0's UF-04 (encroachment on drains and
 * floodplains). It is a sibling of `roads`, not a change to it: its own step
 * list, its own hero cards and its own baked data under /tour/water, so
 * adding it cannot move anything the roads walkthrough shows.
 */
// `water` is the rebuilt UF-04 walkthrough: the old drain lines turned out to
// be OSM road geometry, so the whole chain was remeasured from the models.
// `drains` still points at the old one until /tour/water is baked - the
// published UF-04 link uses that name, and a tour whose data is missing is
// worse than an outdated one. Flip it to WATER_STEPS with the bake.
/*
 * `inland` is the Inland Water walkthrough. Unlike the others it bakes
 * nothing: every step drives the live page against live Sentinel-2 data, so
 * there is no /tour directory to publish and no way for its narration to go
 * stale against the data it describes.
 */
const TOURS = { platform: PLATFORM_STEPS, roads: ROADS_STEPS,
                water: WATER_STEPS, drains: DRAINS_STEPS,
                inland: INLAND_STEPS };
const HEROES = { roads: RoadsHero, water: WaterHero, drains: DrainsHero,
                 inland: InlandWaterHero };

/** The hero card set belonging to this tour. */
function HeroFor({ tour, kind }) {
    const H = HEROES[tour] || RoadsHero;
    return <H kind={kind} />;
}

const CursorSvg = () => (
    <svg viewBox="0 0 24 24" fill="none"><path d="M5.65 2.92L19.08 12.03C19.56 12.35 19.36 13.1 18.79 13.13L12.48 13.46L9.8 19.23C9.56 19.75 8.8 19.67 8.68 19.12L5.05 3.61C4.94 3.12 5.28 2.67 5.65 2.92Z" fill="#2dd4bf" stroke="#0d9488" strokeWidth="0.8" /></svg>
);

function TourWelcome({ onStart, onDismiss, tour, onSwitch, waterReady, waterHas }) {
    // What the water bake actually holds, so the card promises only the
    // beats that will play. The long GPU passes land hours apart.
    const hasEnc = !!waterHas?.has?.("encroach");
    const hasChg = !!waterHas?.has?.("change");
    if (tour === "water") return (
        <div className="tour-welcome">
            <div className="tour-welcome-card">
                <div className="tour-welcome-icon"><Waves size={26} /></div>
                <div className="tour-welcome-title">AI for Water Bodies</div>
                <div className="tour-welcome-subtitle">Encroachment on water bodies and floodplains over <strong>Ongole</strong>, measured rather than mapped: which tanks still hold water, confirmed in the near-infrared band before anything is drawn; how much each can hold, from the drone terrain; and where the road network runs inside their margin.{hasEnc ? " What is built on the water and its margin comes from the building model, with heights." : ""}{hasChg ? " The 2017 to 2026 comparison dates it." : ""} Every figure is the models' real output. {hasEnc && hasChg ? "About 4 minutes." : "About 3 minutes — the encroachment and dating beats are still being measured and will appear here when their passes finish."}</div>
                <div className="tour-welcome-features">
                    <div className="tour-welcome-feature"><Waves size={13} /> Water confirmed in NIR</div>
                    <div className="tour-welcome-feature"><Droplets size={13} /> Depth and storage</div>
                    <div className="tour-welcome-feature"><Layers size={13} /> Encroachment, measured</div>
                    <div className="tour-welcome-feature"><Compass size={13} /> 2017 → 2026 change</div>
                </div>
                <div className="tour-welcome-actions">
                    <button className="tour-btn-dismiss" onClick={() => onSwitch("platform")}>Platform tour instead</button>
                    <button className="tour-btn-start" onClick={onStart}><Play size={15} /> Start the walkthrough</button>
                </div>
            </div>
        </div>
    );
    if (tour === "inland") return (
        <div className="tour-welcome">
            <div className="tour-welcome-card">
                <div className="tour-welcome-icon"><Fish size={26} /></div>
                <div className="tour-welcome-title">Inland Water — Productivity &amp; Quality</div>
                <div className="tour-welcome-subtitle">A guided tour of the Inland Water section over <strong>Ahmedabad district</strong>, where <strong>1,678 standing water bodies</strong> are mapped. It explains what every colour, panel and number on that screen represents — then measures <strong>Kankaria Lake</strong> live from Sentinel-2, shows why <strong>Pariag Reservoir</strong> at 12% of its mapped area is the argument for measuring repeatedly, and ends with a stocking shortlist. Every figure is live data, not a recording. About 5 minutes.</div>
                <div className="tour-welcome-features">
                    <div className="tour-welcome-feature"><Droplets size={13} /> What each colour means</div>
                    <div className="tour-welcome-feature"><Layers size={13} /> One lake, end to end</div>
                    <div className="tour-welcome-feature"><Fish size={13} /> Two routes to fish yield</div>
                    <div className="tour-welcome-feature"><BarChart2 size={13} /> Siting shortlist</div>
                </div>
                <div className="tour-welcome-actions">
                    <button className="tour-btn-dismiss" onClick={() => onSwitch("platform")}>Platform tour instead</button>
                    <button className="tour-btn-start" onClick={onStart}><Play size={15} /> Start the walkthrough</button>
                </div>
            </div>
        </div>
    );
    if (tour === "roads") return (
        <div className="tour-welcome">
            <div className="tour-welcome-card">
                <div className="tour-welcome-icon"><Compass size={26} /></div>
                <div className="tour-welcome-title">AI for Roads, Bridges &amp; Tunnels</div>
                <div className="tour-welcome-subtitle">A guided walkthrough of road asset condition from the air: all five damage classes, pothole depth measured against the terrain model, the repair bill that follows from it, ponding and encroachment over one surveyed block — then the survey vehicle and drone video feeds. About 6 minutes.</div>
                <div className="tour-welcome-actions">
                    <button className="tour-btn-dismiss" onClick={() => onSwitch("platform")}>Platform tour instead</button>
                    <button className="tour-btn-start" onClick={onStart}><Play size={15} /> Start the walkthrough</button>
                </div>
            </div>
        </div>
    );
    return (
        <div className="tour-welcome">
            <div className="tour-welcome-card">
                <div className="tour-welcome-icon"><Compass size={26} /></div>
                <div className="tour-welcome-title">See the Platform Drive Itself</div>
                <div className="tour-welcome-subtitle">A guided walkthrough operates Urbanly for you, on <strong>Ongole</strong> — the city we surveyed at 3 cm. It loads the survey area, turns on the drone imagery, draws a block, and runs <strong>all seven models</strong> on it, then asks the survey a question in plain English and ends with a signed report. Every result shown is the model's real output over that ground. About 7 minutes.</div>
                <div className="tour-welcome-features">
                    <div className="tour-welcome-feature"><BarChart2 size={13} /> State Dashboard</div>
                    <div className="tour-welcome-feature"><MapPin size={13} /> Ongole drone survey</div>
                    <div className="tour-welcome-feature"><Layers size={13} /> Seven models, one block</div>
                    <div className="tour-welcome-feature"><UploadIcon size={13} /> Your own imagery</div>
                    <div className="tour-welcome-feature"><Database size={13} /> Audit trail</div>
                    <div className="tour-welcome-feature"><Compass size={13} /> Reports</div>
                </div>
                <div className="tour-welcome-actions">
                    <button className="tour-btn-dismiss" onClick={onDismiss}>Explore on my own</button>
                    <button className="tour-btn-dismiss" onClick={() => onSwitch("roads")}>AI for Roads</button>
                    {/*
                      * Inland Water replaces the old "AI for Water Bodies"
                      * entry here.
                      *
                      * That one depended on a bake under /tour/water, so it
                      * was offered only when those files happened to be
                      * published and vanished from the menu when they were
                      * not. This walkthrough bakes nothing — it drives the
                      * live page against live Sentinel-2 data — so it is
                      * always available and can never go stale against the
                      * data it describes.
                      */}
                    <button className="tour-btn-dismiss" onClick={() => onSwitch("inland")}>Inland Water</button>
                    <button className="tour-btn-start" onClick={onStart}><Play size={15} /> Start the Tour</button>
                </div>
            </div>
        </div>
    );
}

export default function PlatformTour() {
    const navigate = useNavigate();
    const location = useLocation();
    const [phase, setPhase] = useState("idle"); // idle | welcome | running
    // ?tour=<name> opens a themed walkthrough directly, which is how they are
    // recorded and how a link in a pitch deck lands on the right one. Only a
    // name that exists is honoured, so a typo plays the platform tour rather
    // than an empty step list.
    const [tour, setTour] = useState(() => {
        const want = new URLSearchParams(window.location.search).get("tour");
        return want && TOURS[want] ? want : "platform";
    });
    // Is the water walkthrough's baked data published? Probed once.
    const [waterReady, setWaterReady] = useState(null);
    useEffect(() => {
        let live = true;
        waterAvailable().then((ok) => { if (live) setWaterReady(ok); })
            .catch(() => { if (live) setWaterReady(false); });
        return () => { live = false; };
    }, []);
    // A ?tour=water link that lands before the bake is published falls back
    // to the platform tour rather than opening an empty one.
    useEffect(() => {
        if (tour === "water" && waterReady === false) setTour("platform");
    }, [tour, waterReady]);
    // Which water beats are published. The long GPU passes behind the
    // encroachment and dating steps finish hours after the rest, so the
    // walkthrough is assembled from what the bake actually holds rather
    // than from the full step list.
    const [waterHas, setWaterHas] = useState(null);
    useEffect(() => {
        let live = true;
        waterSections().then((set) => { if (live) setWaterHas(set); })
            .catch(() => { if (live) setWaterHas(new Set()); });
        return () => { live = false; };
    }, []);
    const STEPS = (tour === "water" && waterHas)
        ? TOURS[tour].filter((st) => !st.needs || waterHas.has(st.needs))
        : TOURS[tour];
    const stepsRef = useRef(STEPS); stepsRef.current = STEPS;
    const [si, setSi] = useState(0);
    const [paused, setPaused] = useState(false);
    const [sr, setSr] = useState(null);                 // spotlight rect
    // A second, non-dimming outline — the class key beside a result. The
    // colours on the map mean nothing until the reader is shown what each
    // one is, so the legend is lit at the same time as the map.
    const [xr, setXr] = useState(null);
    const [tp, setTp] = useState({ x: 0, y: 0 });        // tooltip pos
    const [cur, setCur] = useState({ x: window.innerWidth / 2, y: window.innerHeight / 2 });
    const [clicking, setClicking] = useState(false);
    const [ripple, setRipple] = useState(null);
    const [ttVis, setTtVis] = useState(false);
    const [working, setWorking] = useState(false);       // long AI wait in progress
    const timer = useRef(null);
    const ttRef = useRef(null);
    const siRef = useRef(0); siRef.current = si;
    const pausedRef = useRef(false); pausedRef.current = paused;
    const locRef = useRef(location.pathname); locRef.current = location.pathname;
    const step = STEPS[si] || null;

    // Keep the caption card fully on screen whatever its height (stat chips make it taller).
    useLayoutEffect(() => {
        const el = ttRef.current;
        if (!el || !ttVis) return;
        const r = el.getBoundingClientRect(), m = 14;
        const y = Math.max(m, Math.min(tp.y, window.innerHeight - r.height - m));
        if (Math.abs(y - tp.y) > 1) setTp((p) => ({ ...p, y }));
    });

    // Auto-show the welcome popup on first load
    useEffect(() => {
        if (new URLSearchParams(window.location.search).get("tour")) {     // ?tour=roads opens it directly (for recording)
            const t = setTimeout(() => setPhase("welcome"), 900);
            return () => clearTimeout(t);
        }
        if (!localStorage.getItem("sp_tour_seen")) {
            const t = setTimeout(() => setPhase((p) => (p === "idle" ? "welcome" : p)), 900);
            return () => clearTimeout(t);
        }
    }, []);

    // The command bar's Guide button opens the welcome card.
    useEffect(() => {
        const open = (e) => { if (e?.detail?.tour) setTour(e.detail.tour); setSi(0); setPaused(false); setPhase("welcome"); };
        window.addEventListener("sp:tour", open);
        return () => window.removeEventListener("sp:tour", open);
    }, []);

    useEffect(() => () => { if (timer.current) clearTimeout(timer.current); }, []);
    useEffect(() => {
        const h = (e) => { if (e.key === "Escape") exit(); };
        if (phase === "running" || phase === "welcome") window.addEventListener("keydown", h);
        return () => window.removeEventListener("keydown", h);
    }, [phase]);

    const exit = useCallback(() => {
        if (timer.current) clearTimeout(timer.current);
        localStorage.setItem("sp_tour_seen", "true");
        // Leave the map as the walkthrough found it. Skipping out of the
        // water tour mid-flight otherwise strands its water, footprint
        // and encroachment layers on the map, where they look like a result
        // the user asked for. Best effort: the tour must close either way.
        if (tour === "water") callTour("mapping", "waterStory", "reset").catch(() => {});
        if (tour === "drains") callTour("mapping", "drainsStory", "reset").catch(() => {});
        // The platform tour hides the map's panels while it shows the data;
        // they come back however the tour is left.
        callTour("mapping", "bare", false).catch(() => {});
        setPhase("idle"); setSi(0); setPaused(false); setTtVis(false); setSr(null); setXr(null); setWorking(false);
    }, [tour]);

    /*
     * Where to put the caption card.
     *
     * The old rule was only "do not cover the highlighted element", which on
     * the Mapping page put the card straight over the map: the spotlight is
     * the panel on the right, so "to its left" wins, and to the left of that
     * panel is the result the step is describing. The card ended up hiding
     * the only thing worth looking at.
     *
     * So there are now two things to stay off - the spotlight, and whatever
     * the step says must stay visible (`keepClear`, the map canvas on the
     * Mapping page). Candidates are scored by how much they cover of each
     * instead of being accepted or rejected, because on a 1280 px screen with
     * a 275 px rail and a 300 px panel there is no position that covers
     * nothing. Scoring picks the least bad - which is the rail, a list of
     * switches nobody is reading during a result - rather than the first that
     * happens to fit.
     */
    const posTT = useCallback((rect, keepClear, dock) => {
        const el = ttRef.current;
        const tw = el?.offsetWidth || 410;
        const th = el?.offsetHeight || 250;
        const m = 14, vw = window.innerWidth, vh = window.innerHeight;

        /*
         * An explicit berth, for pages where scoring cannot win.
         *
         * The scorer picks the least-bad spot among positions relative to
         * the target. On a workspace with a rail on the left and a panel on
         * the right, every such spot lands in the middle — which on a map
         * page is precisely the thing the viewer is supposed to be looking
         * at. A step that knows where its page keeps its furniture can say
         * so, and nothing that omits `dock` changes behaviour.
         */
        if (dock) {
            const y = dock.startsWith("bottom") ? Math.max(76, vh - th - m) : 76;
            const x = dock.endsWith("right") ? Math.max(m, vw - tw - m) : m;
            setTp({ x, y });
            return;
        }
        const fit = (c) => ({
            x: Math.min(Math.max(c.x, m), Math.max(m, vw - tw - m)),
            y: Math.min(Math.max(c.y, m), Math.max(m, vh - th - m)),
        });
        const overlap = (c, r) => {
            if (!r) return 0;
            const w = Math.min(c.x + tw, r.left + r.width) - Math.max(c.x, r.left);
            const h = Math.min(c.y + th, r.top + r.height) - Math.max(c.y, r.top);
            return w > 0 && h > 0 ? w * h : 0;
        };

        const candidates = [];
        if (rect) {
            candidates.push(
                { x: rect.left + rect.width + m, y: rect.top },          // right of it
                { x: rect.left - tw - m, y: rect.top },                  // left of it
                { x: rect.left, y: rect.top + rect.height + m },         // below it
                { x: rect.left, y: rect.top - th - m },                  // above it
            );
        }
        // The four corners, always, so there is somewhere to go when the
        // element is large or sits against an edge.
        candidates.push(
            { x: m, y: vh - th - m }, { x: m, y: 76 },
            { x: vw - tw - m, y: vh - th - m }, { x: vw - tw - m, y: 76 },
        );

        let best = null;
        for (const raw of candidates) {
            const c = fit(raw);
            // Covering the subject of the step is the worst outcome; covering
            // the spotlight is nearly as bad. Both are weighted well above
            // the small preference for staying near the element.
            const score = overlap(c, keepClear) * 3 + overlap(c, rect) * 2;
            if (!best || score < best.score) best = { ...c, score };
            if (score === 0) break;        // nothing better exists
        }
        setTp({ x: best.x, y: best.y });
    }, []);

    /** The region a step says must stay visible, as a rect, or null. */
    const keepClearRect = useCallback((sel) => {
        if (!sel) return null;
        const el = document.querySelector(sel);
        if (!el) return null;
        const r = el.getBoundingClientRect();
        return r.width && r.height ? { top: r.top, left: r.left, width: r.width, height: r.height } : null;
    }, []);

    // Spotlight an element + glide the cursor to it. Returns its rect.
    const focus = useCallback(async (sel, { moveCursor = true, pad = 8, keepClear = null, dock = null } = {}) => {
        const clear = keepClearRect(keepClear);
        const el = await waitForEl(sel, 4000);
        if (!el) { setSr(null); posTT(null, clear, dock); return null; }
        const r0 = el.getBoundingClientRect();
        if (r0.top < 60 || r0.bottom > window.innerHeight - 20) {
            el.scrollIntoView({ behavior: "smooth", block: "center" });
            await sleep(650);
        }
        const r = el.getBoundingClientRect();
        const s = { top: r.top - pad, left: r.left - pad, width: r.width + pad * 2, height: r.height + pad * 2 };
        setSr(s); posTT(s, clear, dock);
        if (moveCursor) { setCur({ x: r.left + r.width / 2, y: r.top + r.height / 2 }); await sleep(480); } // glide time
        return r;
    }, [posTT, keepClearRect]);

    // Press animation + click ripple at the current cursor target.
    const press = useCallback(async (r) => {
        if (r) setRipple({ x: r.left + r.width / 2, y: r.top + r.height / 2, id: Date.now() });
        setClicking(true); await sleep(230); setClicking(false); await sleep(120);
    }, []);

    // Navigate like a person: click the real navbar link.
    const goRoute = useCallback(async (route) => {
        if (locRef.current === route) return;
        const link = document.querySelector(`nav a[href="${route}"], .app-layout a[href="${route}"], a[href="${route}"]`);
        if (link) {
            const r = await focus(`a[href="${route}"]`, { pad: 6 });
            await press(r);
            link.click();
        } else {
            navigate(route);
        }
        await sleep(550);
    }, [focus, press, navigate]);

    const goNext = useCallback(() => {
        if (timer.current) clearTimeout(timer.current);
        const n = siRef.current + 1;
        if (n >= stepsRef.current.length) { exit(); return; }
        setSi(n);
    }, [exit]);

    // Execute one step: route → spotlight + copy → scripted sub-actions → completion wait → hold.
    useEffect(() => {
        if (phase !== "running") return;
        let cancelled = false;
        const s = stepsRef.current[si]; if (!s) { exit(); return; }
        setTtVis(false); setWorking(false);
        (async () => {
            if (s.route) await goRoute(s.route);
            if (cancelled) return;
            setXr(null);
            if (s.target) await focus(s.target, { keepClear: s.keepClear, dock: s.dock });
            else { setSr(null); posTT(null, keepClearRect(s.keepClear), s.dock); }
            setTtVis(true);
            await sleep(1100);                        // brief pause before acting
            if (cancelled) return;

            for (const item of (s.script || [])) {
                if (cancelled) return;
                let r = null;
                // The step's keep-clear region applies to its sub-actions too.
                // Without it, glancing at a control inside the Area of
                // Interest panel re-placed the card "to the left of that
                // panel" - which is the middle of the map, over the result.
                if (item.sel) r = await focus(item.sel, { pad: 6, keepClear: s.keepClear, dock: s.dock });
                if (cancelled) return;
                if (!item.silent && (item.click || item.select !== undefined || item.input !== undefined || item.run)) await press(r);
                const el = item.sel ? document.querySelector(item.sel) : null;
                try {
                    if (item.click && el) el.click();
                    if (item.select !== undefined && el) setNativeValue(el, item.select);
                    if (item.input !== undefined && el) setNativeValue(el, item.input);
                    if (item.run) await item.run();
                } catch (e) { console.warn("tour sub-action failed:", e); }
                if (item.silent && item.sel) el?.scrollIntoView({ behavior: "smooth", block: "center" });
                if (item.wait) await sleep(item.wait);
            }
            if (cancelled) return;

            if (s.waitFor) {                          // wait for the real task to finish
                setWorking(true);
                if (s.waitFor.sel) await waitForEl(s.waitFor.sel, s.waitFor.timeout || 60000);
                else if (s.waitFor.check) await waitUntil(s.waitFor.check, s.waitFor.timeout || 60000);
                setWorking(false);
            }
            if (cancelled) return;

            // Re-anchor on the outcome: by now the result is drawn, so the
            // card is placed against what is actually on screen rather than
            // against the empty map it started from.
            if (s.postTarget || s.target) await focus(s.postTarget || s.target, { keepClear: s.keepClear, dock: s.dock });
            // The class key lives at the bottom of a scrolling panel and is
            // routinely below the fold, so outlining it where it sits lights
            // a box half off the screen. Bring it into view, then measure.
            if (s.extraTarget) {
                const ex = document.querySelector(s.extraTarget);
                if (ex) {
                    const r = ex.getBoundingClientRect();
                    if (r.bottom > window.innerHeight - 8 || r.top < 60) {
                        ex.scrollIntoView({ behavior: "smooth", block: "nearest" });
                        await sleep(600);
                    }
                }
                setXr(keepClearRect(s.extraTarget));
            } else setXr(null);
            if (!pausedRef.current) timer.current = setTimeout(() => { if (siRef.current === si) goNext(); }, s.hold || 5000);
        })();
        return () => { cancelled = true; if (timer.current) clearTimeout(timer.current); };
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [si, phase]);

    const togglePause = () => {
        setPaused((p) => {
            const np = !p;
            if (np) { if (timer.current) clearTimeout(timer.current); }
            else { const s = stepsRef.current[siRef.current]; timer.current = setTimeout(() => goNext(), (s?.hold || 5000) / 2); }
            return np;
        });
    };

    // Launched from the command bar's Guide button.
    if (phase === "idle") return null;

    return (
        <AnimatePresence>
            {phase === "welcome" && (
                <motion.div key="w" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={{ duration: 0.3 }}>
                    <TourWelcome tour={tour} onSwitch={setTour} onDismiss={exit}
                        waterReady={waterReady === true} waterHas={waterHas}
                        onStart={async () => {
                            // Read the saved runs before the first step, so the
                            // model beats quote the figures those runs actually
                            // produced rather than a placeholder.
                            if (tour === "platform") { await loadBaked(); await loadLegends(); }
                            setSi(0); setPhase("running");
                        }} />
                </motion.div>
            )}
            {phase === "running" && step && (
                <motion.div key="t" className="tour-overlay" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={{ duration: 0.3 }}>
                    {step.hero ? <div className="tour-backdrop active rh-backdrop" />
                        : (step.noDim || step.target === '[data-tour="map-canvas"]')
                            /* The subject of these steps is something you have to
                               WATCH — a map drawing a result, a video playing.
                               Dimming it by 42 % to light a logo in the corner
                               defeats the step, so these keep full brightness and
                               take the outline alone to say where to look. */
                            ? (sr && <div className="tour-spotlight tour-spotlight--nodim"
                                          style={{ top: sr.top, left: sr.left, width: sr.width, height: sr.height }} />)
                        : sr ? <div className="tour-spotlight" style={{ top: sr.top, left: sr.left, width: sr.width, height: sr.height }} />
                        : <div className="tour-backdrop active" />}
                    {xr && <div className="tour-spotlight tour-spotlight--nodim"
                                style={{ top: xr.top, left: xr.left, width: xr.width, height: xr.height }} />}
                    {step.hero && (
                        <motion.div key={`hero${si}`} className="rh-stage" initial={{ opacity: 0, scale: 0.97 }} animate={{ opacity: 1, scale: 1 }} transition={{ duration: 0.5 }}>
                            <HeroFor tour={tour} kind={step.hero} />
                            <div className="rh-controls">
                                <div className="tour-tooltip-progress">
                                    <div className="tour-tooltip-progress-bar"><div className="tour-tooltip-progress-fill" style={{ width: `${((si + 1) / STEPS.length) * 100}%` }} /></div>
                                    <span>{si + 1}/{STEPS.length}</span>
                                </div>
                                <div className="tour-tooltip-actions">
                                    <button className="tour-btn tour-btn-skip" onClick={exit}>Skip</button>
                                    <button className="tour-btn tour-btn-pause" onClick={togglePause}>{paused ? <Play size={12} /> : <Pause size={12} />}</button>
                                    <button className="tour-btn tour-btn-next" onClick={goNext}>{si + 1 >= STEPS.length ? "Finish" : "Next"} <ChevronRight size={13} /></button>
                                </div>
                            </div>
                        </motion.div>
                    )}
                    <div className={`tour-cursor ${clicking ? "clicking" : ""}`} style={{ left: cur.x, top: cur.y, opacity: step.hero ? 0 : 1 }}><CursorSvg /></div>
                    <AnimatePresence>
                        {ripple && <motion.div key={ripple.id} className="tour-cursor-ripple" style={{ left: ripple.x, top: ripple.y }}
                            initial={{ opacity: 1 }} animate={{ opacity: 0 }} transition={{ duration: 0.6 }} onAnimationComplete={() => setRipple(null)} />}
                    </AnimatePresence>
                    <AnimatePresence>
                        {ttVis && !step.hero && (
                            <motion.div key={`tt${si}`} ref={ttRef} className="tour-tooltip" style={{ left: tp.x, top: tp.y }}
                                initial={{ opacity: 0, y: 8, scale: 0.96 }} animate={{ opacity: 1, y: 0, scale: 1 }} exit={{ opacity: 0, scale: 0.96 }} transition={{ duration: 0.2 }}>
                                <div className="tour-tooltip-glow" />
                                <div className="tour-tooltip-header">
                                    <span className="tour-tooltip-badge">{si + 1}</span>
                                    <span className="tour-tooltip-title">{step.title}</span>
                                </div>
                                {/* `desc` may be a function, like `stats` already
                                    could be. The water walkthrough quotes every
                                    figure out of its baked story.json rather than
                                    typing it here, so re-baking the data cannot
                                    leave the narration citing a number that is no
                                    longer true — and that file loads after the
                                    step list is built, so the copy has to be
                                    produced at render time. */}
                                <p className="tour-tooltip-desc"
                                   dangerouslySetInnerHTML={{ __html: typeof step.desc === "function" ? step.desc() : step.desc }} />
                                {step.stats && (
                                    <div className="rh-stats">
                                        {(typeof step.stats === "function" ? step.stats() : step.stats).map(([k, v], i) => (
                                            <motion.div key={k} className="rh-stat" initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.25 + i * 0.1 }}>
                                                <b>{v}</b><span>{k}</span>
                                            </motion.div>
                                        ))}
                                    </div>
                                )}
                                {working && (
                                    <div className="tour-working"><span className="tour-working-spinner" /> Working — waiting for this to finish…</div>
                                )}
                                <div className="tour-tooltip-footer">
                                    <div className="tour-tooltip-progress">
                                        <div className="tour-tooltip-progress-bar"><div className="tour-tooltip-progress-fill" style={{ width: `${((si + 1) / STEPS.length) * 100}%` }} /></div>
                                        <span>{si + 1}/{STEPS.length}</span>
                                    </div>
                                    <div className="tour-tooltip-actions">
                                        <button className="tour-btn tour-btn-skip" onClick={exit}>Skip</button>
                                        <button className="tour-btn tour-btn-pause" onClick={togglePause}>{paused ? <Play size={12} /> : <Pause size={12} />}</button>
                                        <button className="tour-btn tour-btn-next" onClick={goNext}>{si + 1 >= STEPS.length ? "Finish" : "Next"} <ChevronRight size={13} /></button>
                                    </div>
                                </div>
                            </motion.div>
                        )}
                    </AnimatePresence>
                </motion.div>
            )}
        </AnimatePresence>
    );
}
