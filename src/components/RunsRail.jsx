import { useEffect, useState } from "react";
import { Building2, Droplets, GitCompareArrows, LandPlot, Layers, Route, Car, Trees } from "lucide-react";
import { gpuBase, probeGpu, useGpuStatus } from "../lib/modelApi";
import { syncRuns } from "../lib/recentRuns";
import { Empty, ToggleRow } from "./ui";
import { RailGroup } from "./DroneLayers";
import { registerTour, unregisterTour } from "../tour/tourBus";

/*
 * Every finished model run, in the left rail, named the way a department
 * reads it - what was found, when, and from what - rather than by model:
 *
 *     Buildings · 2022 · Drone
 *     Building change · 2017 → 2026 · Satellite
 *
 * Ticking a row draws that run on the map through the area panel's own replay
 * (the same drawing, key and attribute table as a live run); ticking it again
 * takes it off. One run is on the map at a time, as in the panel.
 */
const CATEGORY = {
    hisup: ["Buildings", Building2, "#FF4FD8"],
    roadnet: ["Roads", Route, "#22D3EE"],
    roadnet_v2: ["Roads", Route, "#22D3EE"],
    parking: ["Parking lots", Car, "#F472B6"],
    openplot: ["Open plots", LandPlot, "#FBBF24"],
    landcover: ["Land use", Layers, "#4BB549"],
    water: ["Water bodies", Droplets, "#38BDF8"],
    waterquality: ["Water quality", Droplets, "#0EA5E9"],
    waterchange: ["Water change", GitCompareArrows, "#0045FF"],
    buildingchange: ["Building change", GitCompareArrows, "#D500F9"],
    roadchange: ["Road change", GitCompareArrows, "#22C55E"],
    vegchange: ["Green cover change", Trees, "#1F9D55"],
    floorchange: ["Floor change", GitCompareArrows, "#F43F5E"],
};
const TWO_DATE = new Set(["waterchange", "buildingchange", "roadchange", "vegchange"]);

// Categories in the order the models are listed on the Mapping page's model
// picker, so the two lists read the same way.
const MODEL_ORDER = ["hisup", "roadnet", "roadnet_v2", "parking", "openplot", "landcover", "water",
                     "waterquality", "waterchange", "buildingchange", "roadchange", "floorchange", "vegchange"];
// Newest runs shown per category; older ones wait behind "+N older".
const SHOW = 3;
const rank = (task) => { const i = MODEL_ORDER.indexOf(task); return i < 0 ? MODEL_ORDER.length : i; };

/** "2022 · Drone", "2017 → 2026 · Satellite", "2017 survey → 2026" - or "" when unknown. */
export function runWhen(run) {
    const t = run.task || "";
    if (t === "floorchange") return "2017 survey → 2026";
    if (TWO_DATE.has(t)) return "2017 → 2026 · Satellite";
    const name = String(run.imageryName || "");
    const year = (name.match(/(19|20)\d\d/) || [])[0];
    const src = /drone/i.test(name) ? "Drone" : /satellite/i.test(name) ? "Satellite" : "";
    return [year, src].filter(Boolean).join(" · ");
}

/*
 * Which image a run should be looked at over: its own image when the record
 * names it, otherwise the year and platform. A comparison of two dates (and
 * floor change, 2017 survey against 2026 heights) is shown over the later
 * picture, the one the changes are claimed in.
 */
export function runImage(run) {
    const t = run.task || "";
    const name = String(run.imageryName || "");
    const district = ((name.match(/ongole|guntur/i) || [])[0] || "ongole").toLowerCase();
    if (TWO_DATE.has(t) || t === "floorchange") return { jobId: run.jobId, district, kind: "satellite", year: "2026" };
    return {
        id: run.imageryId || null,
        jobId: run.jobId,
        district,
        year: (name.match(/(19|20)\d\d/) || [])[0] || null,
        kind: /drone/i.test(name) ? "drone" : /satellite/i.test(name) ? "satellite" : null,
    };
}

export function runLabel(run) {
    const cat = (CATEGORY[run.task] || [run.taskLabel || run.task || "Run"])[0];
    const when = runWhen(run);
    return when ? `${cat} · ${when}` : cat;
}

function finished(r) {
    return r.status === "done" || (r.status == null && r.count != null);
}

export default function RunsRail() {
    const gpu = useGpuStatus();
    const [runs, setRuns] = useState([]);
    const [shown, setShown] = useState(null);
    const [openCats, setOpenCats] = useState({});
    const [allIn, setAllIn] = useState({});            // categories showing their older runs too

    useEffect(() => {
        let live = true, timer;
        // Asked again until the server answers - the rail mounts before the
        // connection is up, and a single early miss left it empty for good -
        // then once a minute, so a run finished elsewhere turns up here.
        const load = async () => {
            let ok = false;
            try {
                if (await probeGpu() && gpuBase()) {
                    const rows = await syncRuns(gpuBase());
                    if (live) setRuns((rows || []).filter(finished));
                    ok = true;
                }
            } catch { /* tried again below */ }
            if (live) timer = setTimeout(load, ok ? 60_000 : 4_000);
        };
        load();
        const onShown = (e) => setShown(e.detail || null);
        window.addEventListener("urbanly:run-shown", onShown);
        return () => { live = false; clearTimeout(timer); window.removeEventListener("urbanly:run-shown", onShown); };
    }, [gpu.base]);

    // The guided tour opens a category and shows one run, the way a person would.
    useEffect(() => {
        registerTour("runsRail", {
            open: (cat) => setOpenCats((p) => ({ ...p, [cat]: true })),
            show: (task, match = "") => {
                const r = runs.find((x) => x.task === task && runLabel(x).toLowerCase().includes(String(match).toLowerCase()));
                if (r) window.dispatchEvent(new CustomEvent("urbanly:show-run", { detail: r }));
                return !!r;
            },
            hide: () => window.dispatchEvent(new CustomEvent("urbanly:hide-run")),
            count: () => runs.length,
        });
        return () => unregisterTour("runsRail");
    }, [runs]);

    if (!gpu.base) return null;
    if (!runs.length) return <Empty>No finished runs on the GPU server yet.</Empty>;

    const toggle = (r) => {
        if (shown === r.jobId) { window.dispatchEvent(new CustomEvent("urbanly:hide-run")); return; }
        window.dispatchEvent(new CustomEvent("urbanly:show-run", { detail: r }));
        // The imagery the run was made from goes on and every other image goes
        // off, so a result is checked against its own picture, not a different year's.
        window.dispatchEvent(new CustomEvent("urbanly:show-imagery", { detail: runImage(r) }));
    };

    // One category per kind of result, in model-picker order, newest run first
    // inside each, each closed until tapped. The run on the map keeps its category
    // open so its tick stays in view.
    const cats = [];
    const byCat = {};
    const catRank = {};
    for (const r of runs) {
        const c = (CATEGORY[r.task] || [r.taskLabel || r.task || "Other"])[0];
        if (!byCat[c]) { byCat[c] = []; cats.push(c); catRank[c] = rank(r.task); }
        byCat[c].push(r);
    }
    cats.sort((a, b) => catRank[a] - catRank[b]);
    return (
        <div className="px-1.5 pb-1" data-tour="runs-rail">
            {cats.map((c) => (
                <RailGroup key={c} title={c} count={byCat[c].length} indent={false}
                           open={!!openCats[c] || byCat[c].some((r) => r.jobId === shown)}
                           onToggle={() => setOpenCats((p) => ({ ...p, [c]: !(p[c] || byCat[c].some((r) => r.jobId === shown)) }))}>
                    {byCat[c].filter((r, i) => i < SHOW || allIn[c] || r.jobId === shown).map((r) => {
                        const [, Icon = Layers, colour = "#94A3B8"] = CATEGORY[r.task] || [];
                        const n = r.kind !== "raster" && typeof r.count === "number" ? r.count.toLocaleString() : "";
                        const day = r.when ? new Date(r.when).toLocaleDateString("en-IN", { day: "numeric", month: "short" }) : "";
                        return (
                            <ToggleRow key={r.jobId} on={shown === r.jobId} onClick={() => toggle(r)} colour={colour}
                                label={runWhen(r) || runLabel(r)}
                                sub={[n && `${n} features`, day && `run ${day}`].filter(Boolean).join(" · ")}
                                icon={<Icon size={12} style={{ color: colour }} />} />
                        );
                    })}
                    {byCat[c].length > SHOW && (
                        <button type="button" onClick={() => setAllIn((p) => ({ ...p, [c]: !p[c] }))}
                                className="ml-8 rounded-[5px] px-2 py-1 text-[10.5px] hover:bg-[var(--surface-2)]"
                                style={{ color: "var(--text-mute)" }}>
                            {allIn[c] ? "Show only the newest" : `+${byCat[c].length - SHOW} older`}
                        </button>
                    )}
                </RailGroup>
            ))}
        </div>
    );
}
