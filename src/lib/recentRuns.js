/*
 * The last dozen model runs, kept so one click puts a finished result back
 * on the map exactly as it came out.
 *
 * A run already survives on the node that produced it: the job keeps its
 * result GeoJSON and can be fetched by id for as long as that server is up.
 * What was missing is the LIST - nothing on the page remembered which jobs
 * had been run, so a result that scrolled away was gone even though the
 * bytes were still sitting on the server.
 *
 * So this stores the handle, not the data: job id, which server ran it, the
 * area that was drawn, and enough description to recognise it in a list. The
 * geometry is re-fetched on click, which means a replot is the real result
 * and not a stale copy that has drifted from it.
 *
 * localStorage, because it has to survive a reload and be there instantly.
 * The activity log already writes to the cloud and is the cross-device
 * record; this is the per-browser index that makes one click work.
 */
const KEY = "urbanly.recentRuns.v1";

// Twelve. Enough to cover a working session, few enough that the list stays
// readable without a scrollbar of its own.
export const MAX_RUNS = 12;

function read() {
    try {
        const raw = localStorage.getItem(KEY);
        const rows = raw ? JSON.parse(raw) : [];
        return Array.isArray(rows) ? rows : [];
    } catch {
        return [];
    }
}

function write(rows) {
    try {
        localStorage.setItem(KEY, JSON.stringify(rows.slice(0, MAX_RUNS)));
    } catch { /* a full or disabled store is not worth failing a run over */ }
}

export function listRuns() {
    return read();
}

/**
 * Remember a finished run.
 *
 * Keyed on jobId: re-recording the same job (a re-render, a second poll tick
 * that arrives after `done`) updates the entry in place instead of filling
 * the list with one run twelve times.
 */
export function rememberRun(run) {
    if (!run || !run.jobId) return read();
    const rows = read().filter((r) => r.jobId !== run.jobId);
    rows.unshift({
        jobId: run.jobId,
        task: run.task || null,
        taskLabel: run.taskLabel || run.task || "run",
        server: run.server || null,
        imageryId: run.imageryId || null,
        imageryName: run.imageryName || null,
        aoi: run.aoi || null,          // the drawn polygon, in WGS84
        bbox: run.bbox || null,
        count: Number.isFinite(run.count) ? run.count : null,
        areaKm2: Number.isFinite(run.areaKm2) ? run.areaKm2 : null,
        kind: run.kind || null,        // "raster" | "vector", for the icon
        when: run.when || Date.now(),
    });
    write(rows);
    return rows.slice(0, MAX_RUNS);
}

export function forgetRun(jobId) {
    const rows = read().filter((r) => r.jobId !== jobId);
    write(rows);
    return rows;
}

export function clearRuns() {
    write([]);
    return [];
}

/** "2 min ago", "3 h ago", "Dec 19" - short enough for a narrow list. */
export function whenLabel(ts) {
    if (!ts) return "";
    const s = Math.max(0, (Date.now() - ts) / 1000);
    if (s < 60) return "just now";
    if (s < 3600) return `${Math.floor(s / 60)} min ago`;
    if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
    const d = new Date(ts);
    return d.toLocaleDateString(undefined, { month: "short", day: "numeric" });
}
