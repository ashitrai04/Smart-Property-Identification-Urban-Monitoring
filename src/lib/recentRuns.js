/*
 * Every model run - nothing is dropped automatically, only by Delete - kept so one click puts a finished result back
 * on the map exactly as it came out - and the same list on every device.
 *
 * A run already survives on the node that produced it: the job keeps its
 * result and can be fetched by id for as long as that server is up. What was
 * missing first was the LIST, and then that the list lived in one browser's
 * localStorage, so two devices each saw only their own runs.
 *
 * So the list is stored by the serving host (in R2, see
 * local-server/run_publish.py) and mirrored here. localStorage stays as the
 * instant copy shown before the server answers, and as the record while no
 * server is reachable; whatever was remembered offline is sent up on the next
 * sync.
 *
 * This stores the handle, not the data: job id, the area drawn, and enough
 * description to recognise it. The geometry is re-fetched on click, so a
 * replot is the real result and not a stale copy.
 */
const KEY = "urbanly.recentRuns.v1";

// No limit: every run is kept until it is deleted by hand.
export const MAX_RUNS = Infinity;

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
        localStorage.setItem(KEY, JSON.stringify(rows));
        return;
    } catch { /* full: keep every run, but lighter - see below */ }
    // A browser gives a site a few megabytes. When the list outgrows that,
    // the older runs are kept here without their drawn outline (the shared
    // list on the server still has it), rather than any run being dropped.
    try {
        localStorage.setItem(KEY, JSON.stringify(
            rows.map((r, i) => (i < 100 ? r : { ...r, aoi: null }))));
    } catch { /* a disabled store is not worth failing a run over */ }
}

const newestFirst = (a, b) => (b.when || 0) - (a.when || 0);

export function listRuns() {
    return read();
}

/**
 * Remember a finished run locally. Keyed on jobId, so re-recording the same
 * job updates it in place. Send it to the shared list with pushRun.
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
        kind: run.kind || null,        // "raster" | "vector", for the exports offered
        publishedAs: run.publishedAs || null,
        status: run.status || null,    // "running" while a batch job is in progress
        when: run.when || Date.now(),
    });
    rows.sort(newestFirst);
    write(rows);
    return rows;
}

/** Patch one run in the local copy (e.g. after publishing it). */
export function patchRun(jobId, fields) {
    const rows = read().map((r) => (r.jobId === jobId ? { ...r, ...fields } : r));
    write(rows);
    return rows;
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

async function call(base, path, init) {
    const r = await fetch(`${base}${path}`, init);
    if (!r.ok) {
        let why = `HTTP ${r.status}`;
        try { why = (await r.json()).detail || why; } catch { /* not JSON */ }
        const e = new Error(why);
        e.status = r.status;          // callers branch on it - 409 is "still running"
        throw e;
    }
    return r.json();
}

/** Send one run to the shared list. Never throws: the local copy is kept. */
export async function pushRun(base, run) {
    if (!base || !run?.jobId) return null;
    try {
        return (await call(base, "/runs", {
            method: "POST", headers: { "content-type": "application/json" },
            body: JSON.stringify(run),
        })).runs;
    } catch {
        return null;
    }
}

/**
 * Merge the shared list with this browser's copy, send up anything only this
 * browser has, and return the merged list. Falls back to the local copy when
 * the host is unreachable or predates the shared list.
 */
export async function syncRuns(base) {
    const local = read();
    if (!base) return local;
    let shared;
    try {
        shared = (await call(base, "/runs")).runs || [];
    } catch {
        return local;
    }
    const byId = new Map(shared.map((r) => [r.jobId, r]));
    const onlyHere = local.filter((r) => !byId.has(r.jobId));
    for (const r of onlyHere) byId.set(r.jobId, r);
    const merged = [...byId.values()].sort(newestFirst);
    write(merged);
    for (const r of onlyHere) await pushRun(base, r);
    return merged;
}

/**
 * Settle runs still marked "running": ask the server how each is doing, and
 * record the finished ones (with their count) in the shared list. Any open
 * tab does this, so a run whose own tab was closed is still completed.
 */
export async function refreshRunning(base, rows) {
    if (!base) return rows;
    let changed = false;
    // Also any run with no count and no status: recorded before statuses
    // were kept, so it may have failed without the list knowing.
    for (const r of rows.filter((x) => x.status === "running" || (!x.status && x.count == null))) {
        let d;
        try { d = await call(base, `/area/${encodeURIComponent(r.jobId)}`); } catch { continue; }
        if (!d || d.status === "queued" || d.status === "running") continue;
        const feats = d.stats?.features;
        const n = d.buildings ?? (feats && typeof feats === "object"
            ? Object.values(feats).reduce((a, v) => a + (Number(v) || 0), 0) : null);
        const row = { ...r, status: d.status === "done" ? "done" : d.status, count: n ?? r.count,
                      why: d.status === "done" ? undefined : String(d.message || "").slice(0, 200) };
        patchRun(r.jobId, row);
        await pushRun(base, row);
        changed = true;
    }
    return changed ? read().sort(newestFirst) : rows;
}

/**
 * Delete a run everywhere, server first.
 *
 * Server first because forgetting it here only makes it invisible to this
 * browser: syncRuns sends up every run the shared list is missing, so until
 * the server knows it is gone, the next sync - from this tab, another tab, or
 * a phone left open - puts it straight back. The server keeps a tombstone so
 * a late push cannot undo the deletion.
 *
 * Throws when the server refused, AFTER dropping the local copy, so the list
 * still updates but the caller can say it did not stick. Swallowing that was
 * why a deleted run came back on refresh with nothing explaining it.
 */
export async function deleteRun(base, jobId) {
    let failed = null;
    if (base) {
        // The run itself first: its row in the model server's catalogue and
        // its result directory. Deleting used to mean only "drop it from this
        // list", so the GeoPackage stayed on the node for good and the run was
        // still in /area/tasks.
        try {
            await call(base, `/area/${encodeURIComponent(jobId)}`, { method: "DELETE" });
        } catch (e) {
            if (e.status === 409) {
                // Queued or running. The server has cancelled it; nothing is
                // removed, so the row stays and the next click finishes it.
                throw e;
            }
            // 404 is fine: already gone, or this run belongs to another node.
            if (e.status !== 404) failed = e;
        }
        // Then the shared list, which tombstones the id so no client puts
        // it back.
        try {
            await call(base, `/runs/${encodeURIComponent(jobId)}`, { method: "DELETE" });
        } catch (e) {
            failed = failed || e;
        }
    }
    const rows = forgetRun(jobId);
    if (failed) {
        failed.rows = rows;
        throw failed;
    }
    return rows;
}

/** List a run under the image it was run on. Returns the image's name. */
export async function publishRun(base, jobId) {
    const d = await call(base, `/runs/${encodeURIComponent(jobId)}/publish`, { method: "POST" });
    patchRun(jobId, { publishedAs: d.host_name });
    return d.host_name;
}

export async function unpublishRun(base, jobId) {
    await call(base, `/runs/${encodeURIComponent(jobId)}/publish`, { method: "DELETE" });
    patchRun(jobId, { publishedAs: null });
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

/*
 * Open one run on the map from another page (Data logs). Same mechanism as
 * mapHandoff: sessionStorage survives the route change and dies with the
 * tab, and take is destructive so returning to the map later does not
 * replay it again.
 */
const OPEN_KEY = "urbanly.map.openRun";

export function openRunOnMap(run) {
    try {
        sessionStorage.setItem(OPEN_KEY, JSON.stringify({ run, at: Date.now() }));
        return true;
    } catch {
        return false;
    }
}

export function takeRunForMap(maxAgeMs = 10 * 60 * 1000) {
    try {
        const raw = sessionStorage.getItem(OPEN_KEY);
        if (!raw) return null;
        sessionStorage.removeItem(OPEN_KEY);
        const d = JSON.parse(raw);
        if (!d?.run?.jobId || Date.now() - (d.at || 0) > maxAgeMs) return null;
        return d.run;
    } catch {
        return null;
    }
}
