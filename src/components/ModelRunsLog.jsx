import { useCallback, useEffect, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import { MapPin, RefreshCw, Search } from "lucide-react";
import { gpuBase, probeGpu } from "../lib/modelApi";
import { listRuns, openRunOnMap, syncRuns } from "../lib/recentRuns";

/*
 * Every model run, as Recent runs on the map keeps them - the same shared
 * list (stored by the serving host, mirrored in this browser), so the audit
 * trail and the map can never disagree about what was run.
 *
 * "Show on map" hands the run to the Mapping page, which replays it exactly
 * as Recent runs does there: the real result, its attributes on click, and
 * the map flown to the area it was run over.
 */
const STATUS_STYLE = {
    done: "bg-[var(--ok-dim)] text-[var(--ok)] border border-[var(--ok)]/30",
    failed: "bg-[var(--critical-dim)] text-[var(--critical)] border border-[var(--critical)]/30",
    cancelled: "bg-[var(--alert-dim)] text-[var(--alert)] border border-[var(--alert)]/30",
    running: "bg-[var(--accent)]/10 text-[var(--accent)] border border-[var(--accent)]/30",
};
const STATUS_TEXT = { done: "Completed", failed: "Failed", cancelled: "Cancelled", running: "Running" };

const statusOf = (r) => r.status || (r.count != null ? "done" : "running");

/* Area of the drawn outline (spherical excess on a 6371 km sphere), for runs
   recorded without one. */
function outlineKm2(aoi) {
    const R = 6371.0088, rad = Math.PI / 180;
    let total = 0;
    const ringArea = (ring) => {
        let s = 0;
        for (let i = 0; i < ring.length - 1; i += 1) {
            const [x1, y1] = ring[i], [x2, y2] = ring[i + 1];
            s += (x2 - x1) * rad * (2 + Math.sin(y1 * rad) + Math.sin(y2 * rad));
        }
        return Math.abs(s * R * R / 2);
    };
    for (const f of aoi?.features || (aoi?.geometry ? [aoi] : [])) {
        const g = f.geometry || {};
        const polys = g.type === "MultiPolygon" ? g.coordinates : g.type === "Polygon" ? [g.coordinates] : [];
        for (const p of polys) {
            total += ringArea(p[0] || []);
            for (const hole of p.slice(1)) total -= ringArea(hole);
        }
    }
    return total > 0 ? total : null;
}

function areaOf(r) {
    const a = Number.isFinite(r.areaKm2) ? r.areaKm2 : outlineKm2(r.aoi);
    return a ? `${a.toFixed(2)} km²` : "—";
}

export default function ModelRunsLog() {
    const navigate = useNavigate();
    const [runs, setRuns] = useState(() => listRuns());
    const [loading, setLoading] = useState(false);
    const [model, setModel] = useState("All");
    const [image, setImage] = useState("All");
    const [status, setStatus] = useState("All");
    const [text, setText] = useState("");
    const [from, setFrom] = useState("");
    const [to, setTo] = useState("");
    const [page, setPage] = useState(0);
    const perPage = 15;

    const load = useCallback(async () => {
        setLoading(true);
        try {
            await probeGpu();
            setRuns(await syncRuns(gpuBase()));
        } finally {
            setLoading(false);
        }
    }, []);

    useEffect(() => { load(); }, [load]);

    const models = useMemo(() => ["All", ...new Set(runs.map((r) => r.taskLabel || r.task).filter(Boolean))], [runs]);
    const images = useMemo(() => ["All", ...new Set(runs.map((r) => r.imageryName).filter(Boolean))], [runs]);

    const filtered = useMemo(() => {
        const q = text.trim().toLowerCase();
        const t0 = from ? new Date(from).getTime() : null;
        const t1 = to ? new Date(to).getTime() + 86400000 : null;
        return runs.filter((r) => {
            if (model !== "All" && (r.taskLabel || r.task) !== model) return false;
            if (image !== "All" && r.imageryName !== image) return false;
            if (status !== "All" && statusOf(r) !== status) return false;
            if (t0 && (r.when || 0) < t0) return false;
            if (t1 && (r.when || 0) >= t1) return false;
            if (q) {
                const hay = [r.jobId, r.taskLabel, r.task, r.imageryName, r.publishedAs, r.why]
                    .filter(Boolean).join(" ").toLowerCase();
                if (!hay.includes(q)) return false;
            }
            return true;
        });
    }, [runs, model, image, status, text, from, to]);

    useEffect(() => { setPage(0); }, [model, image, status, text, from, to]);

    const paged = filtered.slice(page * perPage, (page + 1) * perPage);
    const totalPages = Math.max(1, Math.ceil(filtered.length / perPage));
    const counts = useMemo(() => {
        const c = { done: 0, running: 0, failed: 0, features: 0 };
        for (const r of filtered) {
            const s = statusOf(r);
            if (s === "done") c.done += 1;
            else if (s === "running") c.running += 1;
            else c.failed += 1;
            if (s === "done" && Number.isFinite(r.count)) c.features += r.count;
        }
        return c;
    }, [filtered]);

    const show = (r) => {
        openRunOnMap(r);
        navigate("/mapping");
    };

    const exportCSV = () => {
        const esc = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
        const head = ["When", "Model", "Image", "Area km2", "Features", "Status", "Run id", "Note"];
        const lines = filtered.map((r) => [new Date(r.when || 0).toISOString(), r.taskLabel || r.task,
            r.imageryName || "", Number.isFinite(r.areaKm2) ? r.areaKm2.toFixed(3) : "", r.count ?? "",
            STATUS_TEXT[statusOf(r)] || statusOf(r), r.jobId, r.why || ""].map(esc).join(","));
        const blob = new Blob([[head.join(","), ...lines].join("\n")], { type: "text/csv" });
        const a = document.createElement("a");
        a.href = URL.createObjectURL(blob);
        a.download = `model_runs_${new Date().toISOString().slice(0, 10)}.csv`;
        a.click();
    };

    const field = "dark-select";
    return (
        <div className="space-y-3">
            <div className="flex items-end justify-between gap-3 flex-wrap">
                <div>
                    <h2 className="text-[15px] font-semibold text-[var(--text-primary)]">Model runs</h2>
                    <p className="text-[12px] text-[var(--text-muted)]">
                        Every run from Recent runs on the map, on every device. Open one to see it on the map with its attributes.
                    </p>
                </div>
                <div className="flex items-center gap-2">
                    <button onClick={load} disabled={loading}
                        className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-[12px] font-medium border border-[var(--border-default)] rounded-[6px] text-[var(--text-secondary)] hover:bg-[var(--surface-2)] disabled:opacity-50">
                        <RefreshCw size={12} className={loading ? "animate-spin" : ""} /> Refresh
                    </button>
                    <button onClick={exportCSV} disabled={!filtered.length}
                        className="px-2.5 py-1.5 bg-[var(--accent)] text-[#04201C] text-[12px] font-semibold rounded-[6px] hover:brightness-110 disabled:opacity-40">
                        Export CSV
                    </button>
                </div>
            </div>

            <div className="flex flex-wrap gap-2 items-center">
                <label className="relative">
                    <Search size={13} className="absolute left-2 top-1/2 -translate-y-1/2 text-[var(--text-muted)]" />
                    <input value={text} onChange={(e) => setText(e.target.value)} placeholder="Search model, image, run id…"
                        className={field} style={{ width: 220, paddingLeft: 26 }} />
                </label>
                <select value={model} onChange={(e) => setModel(e.target.value)} className={field} style={{ width: "auto", minWidth: 150 }}>
                    {models.map((m) => <option key={m} value={m}>{m === "All" ? "All models" : m}</option>)}
                </select>
                <select value={image} onChange={(e) => setImage(e.target.value)} className={field} style={{ width: "auto", minWidth: 150 }}>
                    {images.map((m) => <option key={m} value={m}>{m === "All" ? "All images" : m}</option>)}
                </select>
                <select value={status} onChange={(e) => setStatus(e.target.value)} className={field} style={{ width: "auto", minWidth: 120 }}>
                    {["All", "done", "running", "failed", "cancelled"].map((s) =>
                        <option key={s} value={s}>{s === "All" ? "Any status" : STATUS_TEXT[s]}</option>)}
                </select>
                <input type="date" value={from} onChange={(e) => setFrom(e.target.value)} className={field} style={{ width: "auto" }} title="From" />
                <input type="date" value={to} onChange={(e) => setTo(e.target.value)} className={field} style={{ width: "auto" }} title="To" />
                <span className="text-xs text-[var(--text-muted)]">
                    {filtered.length} runs · {counts.done} completed · {counts.running} running · {counts.failed} failed or cancelled · {counts.features.toLocaleString()} features
                </span>
            </div>

            <div className="bg-[var(--surface)] rounded-[8px] border border-[var(--border-default)] shadow-sm overflow-hidden">
                {!filtered.length ? (
                    <div className="p-8 text-center text-sm text-[var(--text-muted)]">
                        {loading ? "Loading runs…" : runs.length ? "No run matches these filters." : "No model runs yet - run a model from the Mapping page."}
                    </div>
                ) : (
                    <div className="overflow-x-auto">
                        <table className="data-table">
                            <thead>
                                <tr>
                                    <th className="py-2.5 px-4 text-left font-medium">When</th>
                                    <th className="py-2.5 px-4 text-left font-medium">Model</th>
                                    <th className="py-2.5 px-4 text-left font-medium">Image</th>
                                    <th className="py-2.5 px-4 text-right font-medium">Area</th>
                                    <th className="py-2.5 px-4 text-right font-medium">Features</th>
                                    <th className="py-2.5 px-4 text-center font-medium">Status</th>
                                    <th className="py-2.5 px-4 text-center font-medium">Map</th>
                                </tr>
                            </thead>
                            <tbody>
                                {paged.map((r) => {
                                    const s = statusOf(r);
                                    return (
                                        <tr key={r.jobId}>
                                            <td className="mono text-[11px] text-[var(--text-muted)] whitespace-nowrap">
                                                {new Date(r.when || 0).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" })}
                                            </td>
                                            <td className="py-2.5 px-4 text-xs font-medium text-[var(--text-primary)] whitespace-nowrap">
                                                {r.taskLabel || r.task}
                                                <div className="mono text-[10px] text-[var(--text-muted)] font-normal">{r.jobId}</div>
                                            </td>
                                            <td className="py-2.5 px-4 text-xs max-w-[220px] truncate" title={r.imageryName || ""}>{r.imageryName || "—"}</td>
                                            <td className="py-2.5 px-4 text-xs text-right whitespace-nowrap">{areaOf(r)}</td>
                                            <td className="py-2.5 px-4 text-xs text-right">{Number.isFinite(r.count) ? r.count.toLocaleString() : "—"}</td>
                                            <td className="py-2.5 px-4 text-center">
                                                <span title={r.why || ""}
                                                    className={`inline-flex items-center gap-1 px-1.5 py-[2px] rounded-[4px] text-[10px] font-medium ${STATUS_STYLE[s] || "bg-[var(--bg-secondary)] text-[var(--text-muted)]"}`}>
                                                    ● {STATUS_TEXT[s] || s}
                                                </span>
                                            </td>
                                            <td className="py-2.5 px-4 text-center">
                                                <button onClick={() => show(r)}
                                                    className="inline-flex items-center gap-1 px-2 py-1 text-[11px] font-medium rounded-[5px] border border-[var(--accent)]/40 text-[var(--accent)] hover:bg-[var(--accent)]/10">
                                                    <MapPin size={11} /> Show on map
                                                </button>
                                            </td>
                                        </tr>
                                    );
                                })}
                            </tbody>
                        </table>
                    </div>
                )}
                {totalPages > 1 && (
                    <div className="flex items-center justify-between px-4 py-3 border-t border-[var(--border-default)]">
                        <button onClick={() => setPage((p) => Math.max(0, p - 1))} disabled={page === 0} className="text-xs text-[var(--accent)] disabled:opacity-40">← Previous</button>
                        <span className="text-xs text-[var(--text-muted)]">Page {page + 1} of {totalPages}</span>
                        <button onClick={() => setPage((p) => Math.min(totalPages - 1, p + 1))} disabled={page >= totalPages - 1} className="text-xs text-[var(--accent)] disabled:opacity-40">Next →</button>
                    </div>
                )}
            </div>
        </div>
    );
}
