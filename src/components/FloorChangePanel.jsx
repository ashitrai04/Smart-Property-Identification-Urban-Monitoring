import { useCallback, useEffect, useRef, useState } from "react";
import { Building2, Download, Play, Upload as UploadIcon, X } from "lucide-react";
import { Button, Card, Pill, SectionHeader, Spinner } from "./ui";
import { gpuOnlyFetch, probeGpu, useGpuStatus } from "../lib/modelApi";
import { computeTotalAreaKm2, parseAOIFile, unionGeometry } from "../utils/aoiUtils";
import { logActivity } from "../lib/activityLog";

/*
 * Floor change between the 2017 municipal survey and the 2022 drone DSM,
 * over a boundary you upload.
 *
 * Every other panel on this page answers "what is in this image". This one
 * cannot: the model reads no imagery at all. Its two inputs are the city's
 * own survey records and the surface model already on the height server, so
 * the only thing it needs from you is *where* - a ward boundary, a zone, any
 * polygon. That is why this panel takes a boundary file and not a picture.
 *
 * Mapping has the same model behind a drawn polygon, and draws its pins. This
 * one is deliberately the table instead, because the table is the part that
 * holds up: 2017 floors were counted by a surveyor and 2022 floors are
 * estimated from a surface model, so a single building's disagreement carries
 * measurement error that a ward of several hundred averages out.
 */

// Matches the verdict colours in AreaModelPanel, so a result read here and the
// same result drawn on the map are the same four colours.
const VERDICT = [
    { id: "vertical-growth", label: "Vertical growth", colour: "#F43F5E",
      note: "measured taller in 2022 than its recorded 2017 class supports" },
    { id: "possible-removal", label: "Possible removal", colour: "#A855F7",
      note: "measured far shorter than its recorded class, or nothing found" },
    { id: "consistent", label: "Consistent", colour: "#4ADE80",
      note: "2022 height sits inside the range for its recorded 2017 class" },
    { id: "unassessed", label: "Unassessed", colour: "#94A3B8",
      note: "no 2017 floor count, or no usable 2022 measurement" },
];

const ACCEPT = ".geojson,.json,.shp,.zip,.kml,.gpkg";

function saveGeoJSON(fc, name) {
    const blob = new Blob([JSON.stringify(fc)], { type: "application/geo+json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `${name}.geojson`;
    a.click();
    URL.revokeObjectURL(a.href);
}

export default function FloorChangePanel() {
    const [aoi, setAoi] = useState(null);        // { name, feature, km2 }
    const [job, setJob] = useState(null);        // the server's own status payload
    const [err, setErr] = useState("");
    const [busy, setBusy] = useState(false);
    const pollRef = useRef(null);
    const gpu = useGpuStatus();

    useEffect(() => { probeGpu(true); }, []);
    useEffect(() => () => { if (pollRef.current) clearInterval(pollRef.current); }, []);

    const pick = useCallback(async (fileList) => {
        const file = Array.from(fileList || [])[0];
        if (!file) return;
        setErr(""); setJob(null);
        try {
            const feats = await parseAOIFile(file);
            if (!feats?.length) throw new Error("no polygons in that file");
            setAoi({
                name: file.name,
                km2: computeTotalAreaKm2(feats),
                feature: { type: "Feature", properties: {}, geometry: unionGeometry(feats) },
            });
        } catch (e) {
            setAoi(null);
            setErr(`Could not read that boundary — ${e.message}`);
        }
    }, []);

    const poll = useCallback((id) => {
        if (pollRef.current) clearInterval(pollRef.current);
        pollRef.current = setInterval(async () => {
            try {
                const r = await gpuOnlyFetch(`/area/${id}`);
                if (!r.ok) return;
                const d = await r.json();
                setJob(d);
                if (["done", "failed", "cancelled"].includes(d.status)) {
                    clearInterval(pollRef.current); pollRef.current = null;
                    setBusy(false);
                    if (d.status === "failed") setErr(d.message || "The run failed.");
                    if (d.status === "done") {
                        logActivity?.({ kind: "model",
                                        label: `Floor change — ${d.stats?.assessed ?? 0} buildings assessed` });
                    }
                }
            } catch { /* transient; the next tick retries */ }
        }, 1200);
    }, []);

    const run = async () => {
        if (!aoi) return;
        setBusy(true); setErr(""); setJob(null);
        try {
            const r = await gpuOnlyFetch("/area", {
                method: "POST", headers: { "content-type": "application/json" },
                // No imagery_id and no scales: this task reads neither.
                body: JSON.stringify({ task: "floorchange", aoi: aoi.feature }),
            });
            const d = await r.json();
            if (!r.ok) throw new Error(d.detail || `HTTP ${r.status}`);
            setJob({ id: d.id, status: "queued", percent: 0 });
            poll(d.id);
        } catch (e) {
            setBusy(false);
            setErr(e.message === "GPU_OFFLINE"
                ? "The GPU server is offline. Start it with start_everything.bat."
                : e.message);
        }
    };

    const exportResult = async () => {
        try {
            const r = await gpuOnlyFetch(`/area/${job.id}/result.geojson`);
            if (!r.ok) throw new Error(`HTTP ${r.status}`);
            saveGeoJSON(await r.json(), `floor_change_${job.id}`);
        } catch (e) {
            setErr(`Export failed — ${e.message}`);
        }
    };

    const s = job?.status === "done" ? job.stats : null;
    const wards = Object.entries(s?.by_ward || {});
    const uses = Object.entries(s?.by_land_use || {});
    const baseline = s?.calibration?.baseline_flag_rate_pct ?? 15;

    return (
        <Card>
            <SectionHeader
                title="Building floor change"
                sub="Floors recorded in the 2017 municipal survey against height measured from the 2022 drone DSM"
                right={
                    <div className="flex items-center gap-1.5">
                        <Pill tone={gpu.ok ? "ok" : "warn"}>{gpu.ok ? "GPU online" : "GPU offline"}</Pill>
                        <Pill>2017 → 2022</Pill>
                    </div>
                }
            />

            <p className="mt-2 text-[11px] leading-relaxed text-[var(--text-muted)]">
                No imagery to upload and no epochs to choose — a surveyed floor count and a
                measured surface model are the only two floor records that exist for this city.
                Give it a boundary and it compares them inside it, carrying the survey's land
                use, ward and locality through to every building.
            </p>

            {!aoi ? (
                <div
                    onDrop={(e) => { e.preventDefault(); pick(e.dataTransfer.files); }}
                    onDragOver={(e) => e.preventDefault()}
                    onClick={() => document.getElementById("fc-input").click()}
                    className="mt-3 cursor-pointer rounded-lg border-2 border-dashed border-[var(--border-default)] p-6 text-center transition-colors hover:border-[var(--accent)] hover:bg-[var(--accent-dim)]"
                >
                    <UploadIcon className="mx-auto mb-2 h-7 w-7 text-[var(--text-muted)]" />
                    <p className="text-xs font-medium text-[var(--text-primary)]">
                        Drop a boundary here, or click to choose
                    </p>
                    <p className="mt-1 text-[10px] text-[var(--text-muted)]">
                        A ward, a zone, any polygon · GeoJSON · zipped Shapefile · KML · GeoPackage
                    </p>
                    <input id="fc-input" type="file" className="hidden" accept={ACCEPT}
                           onChange={(e) => { pick(e.target.files); e.target.value = ""; }} />
                </div>
            ) : (
                <div className="mt-3 flex items-center gap-2 rounded-md border border-[var(--line)] bg-[var(--surface-2)] px-3 py-2">
                    <Building2 className="h-3.5 w-3.5 shrink-0 text-[var(--text-muted)]" />
                    <span className="truncate text-[11px] text-[var(--text-primary)]">{aoi.name}</span>
                    <span className="mono ml-auto shrink-0 text-[10px] text-[var(--text-muted)]">
                        {aoi.km2 < 0.01 ? "<0.01" : aoi.km2.toFixed(2)} km²
                    </span>
                    {!busy && (
                        <button onClick={() => { setAoi(null); setJob(null); setErr(""); }}
                                title="Remove this boundary"
                                className="shrink-0 rounded p-0.5 text-[var(--text-muted)] hover:text-[var(--text-primary)]">
                            <X className="h-3 w-3" />
                        </button>
                    )}
                </div>
            )}

            {err && (
                <p className="mt-3 rounded-md border border-[var(--danger)] bg-[var(--danger-dim)] px-3 py-2 text-[11px] text-[var(--danger)]">
                    {err}
                </p>
            )}

            {aoi && (
                <div className="mt-3 flex flex-wrap items-center gap-2">
                    <Button onClick={run} disabled={busy || !gpu.ok}>
                        {busy ? <Spinner size={14} /> : <Play className="h-3.5 w-3.5" />}
                        {busy ? "Comparing…" : job?.status === "done" ? "Run again" : "Compare 2017 → 2022"}
                    </Button>
                    {job?.status === "done" && (
                        <Button variant="ghost" onClick={exportResult}>
                            <Download className="h-3.5 w-3.5" /> GeoJSON
                        </Button>
                    )}
                    {busy && job && (
                        <span className="mono text-[10px] text-[var(--text-muted)]">
                            {job.status} · {Math.round(job.percent || 0)}%
                        </span>
                    )}
                </div>
            )}

            {s && (
                <div className="mt-4 space-y-4">
                    {/* Counts per verdict. Zero-count classes are dropped rather
                        than printed as 0 — a class the AOI simply has none of is
                        not a finding. */}
                    <div>
                        <div className="mb-1.5 text-[10px] uppercase tracking-wide text-[var(--text-muted)]">
                            {s.surveyed_in_aoi} surveyed buildings · {s.assessed} assessable
                        </div>
                        <div className="space-y-1">
                            {VERDICT.filter((v) => s.classes?.[v.id]).map((v) => (
                                <div key={v.id} className="flex items-center gap-2 text-[11px]">
                                    <span className="inline-block h-2.5 w-4 shrink-0 rounded-[2px]"
                                          style={{ background: v.colour, border: "1px solid var(--line)" }} />
                                    <span className="text-[var(--text-primary)]">{v.label}</span>
                                    <span className="truncate text-[10px] text-[var(--text-muted)]">{v.note}</span>
                                    <span className="mono ml-auto shrink-0 text-[var(--text-dim)]">
                                        {s.classes[v.id].count}
                                    </span>
                                </div>
                            ))}
                        </div>
                    </div>

                    {/* The reading the model argues for. The bar is calibrated so
                        about `baseline`% of any class clears it, so the number to
                        look at is the distance from that, not the percentage. */}
                    {wards.length > 0 && (
                        <div>
                            <div className="mb-1.5 text-[10px] uppercase tracking-wide text-[var(--text-muted)]">
                                By ward · flagged against a {baseline}% baseline
                            </div>
                            <div className="space-y-1">
                                {wards.map(([ward, w]) => (
                                    <div key={ward} className="flex items-center gap-2 text-[11px]">
                                        <span className="mono w-14 shrink-0 text-[var(--text-dim)]">Ward {ward}</span>
                                        <div className="relative h-1.5 flex-1 overflow-hidden rounded-full bg-[var(--surface-2)]">
                                            <div className="absolute inset-y-0 left-0 rounded-full"
                                                 style={{ width: `${Math.min(100, w.pct)}%`,
                                                          background: w.pct > baseline ? "#F43F5E" : "#4ADE80" }} />
                                            <div className="absolute inset-y-0 w-px bg-[var(--text-muted)]"
                                                 style={{ left: `${baseline}%` }} />
                                        </div>
                                        <span className="mono w-10 shrink-0 text-right text-[var(--text-dim)]">
                                            {w.pct}%
                                        </span>
                                        <span className="mono w-14 shrink-0 text-right text-[10px] text-[var(--text-muted)]">
                                            {w.growth_flagged}/{w.assessed}
                                        </span>
                                    </div>
                                ))}
                            </div>
                        </div>
                    )}

                    {uses.length > 0 && (
                        <div>
                            <div className="mb-1.5 text-[10px] uppercase tracking-wide text-[var(--text-muted)]">
                                By recorded land use
                                {s.in_industrial_zone > 0 && (
                                    <span className="ml-1 normal-case">
                                        · {s.in_industrial_zone} inside a mapped industrial zone
                                    </span>
                                )}
                            </div>
                            <div className="space-y-1">
                                {uses.map(([use, u]) => (
                                    <div key={use} className="flex items-center gap-2 text-[11px]">
                                        <span className="text-[var(--text-primary)]">{use}</span>
                                        <span className="mono ml-auto text-[var(--text-dim)]">{u.pct}%</span>
                                        <span className="mono w-14 shrink-0 text-right text-[10px] text-[var(--text-muted)]">
                                            {u.growth_flagged}/{u.assessed}
                                        </span>
                                    </div>
                                ))}
                            </div>
                        </div>
                    )}

                    {/* Printed, not hidden behind a tooltip: it is the one thing a
                        reader has to carry away with the numbers. */}
                    <p className="rounded-md border border-[var(--line)] bg-[var(--surface-2)] px-3 py-2 text-[10px] leading-relaxed text-[var(--text-muted)]">
                        {s.caveat} Agreement between the two systems is about{" "}
                        {s.calibration?.exact_agreement_pct}% even where nothing changed.
                        {s.height_server?.state && s.height_server.state !== "ok" && (
                            <> Height measurement came back <strong>{s.height_server.state}</strong> for this area.</>
                        )}
                    </p>
                </div>
            )}

            {job?.status === "done" && !s?.surveyed_in_aoi && (
                <p className="mt-3 text-[11px] text-[var(--text-muted)]">
                    Finished — the 2017 survey has no buildings inside that boundary.
                </p>
            )}
        </Card>
    );
}
