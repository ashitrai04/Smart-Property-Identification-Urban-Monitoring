/*
 * "Give me everything known about this block, in one document, by email."
 *
 * The send panel on the Mapping page reports one run as it finishes. This
 * answers the other question a reviewer has — what does the platform know
 * about my block altogether — by collecting every finished run inside it and
 * merging them into a single report.
 *
 * Recipients work the same way as everywhere else: the block's reviewer is
 * resolved on the server from a block id, the admin is always copied, and
 * anyone extra is typed in here.
 */
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Download, FileText, Loader2, Mail, RefreshCw, Send } from "lucide-react";
import { Button, Pill } from "./ui";
import { ALL_CLIPS, clipLabel } from "../data/clipOwners";
import { useRoster } from "../lib/rosterClient";
import {
    buildAreaReport, describeJob, fetchJobs, loadLogo, runsForBlock,
} from "../lib/areaReport";
import { captureWhenReady } from "../lib/mapCapture";
import { hasLayer, hasSource } from "../lib/mapSafe";
import { useGpuStatus } from "../lib/modelApi";
import { logActivity } from "../lib/activityLog";

const SEND_URL = import.meta.env.VITE_REPORT_API
    || (import.meta.env.DEV
        ? "https://smart-property-identification-urban.vercel.app/api/send-report"
        : "/api/send-report");

const ADMIN_SHOWN = "contact@yantrikaran.com";
const SRC = "block-report-extent";
const kb = (n) => (n >= 1048576 ? `${(n / 1048576).toFixed(1)} MB` : `${Math.max(1, Math.round(n / 1024))} KB`);

const blobToB64 = (b) => new Promise((res, rej) => {
    const fr = new FileReader();
    fr.onload = () => res(String(fr.result).split(",")[1] || "");
    fr.onerror = () => rej(new Error("could not read the report"));
    fr.readAsDataURL(b);
});

export default function BlockReportPanel({ map }) {
    const [clip, setClip] = useState("clip_13");
    const [blocks, setBlocks] = useState(null);
    const [jobs, setJobs] = useState(null);
    const [scanning, setScanning] = useState(false);
    const [busy, setBusy] = useState("");
    const [extra, setExtra] = useState("");
    const [note, setNote] = useState("");
    const [err, setErr] = useState("");
    const [sent, setSent] = useState(null);
    const roster = useRoster();
    const alive = useRef(true);
    /* Set on mount as well as cleared on unmount. Clearing alone is a trap:
       StrictMode mounts, unmounts and mounts again, so a ref that is only
       ever set to false stays false for the rest of the component's life and
       every "if still mounted" guard silently swallows its update — here, the
       spinner never stopped. */
    useEffect(() => { alive.current = true; return () => { alive.current = false; }; }, []);

    /* Block outlines, once. */
    useEffect(() => {
        fetch("/data/ongole_clips.geojson")
            .then((r) => (r.ok ? r.json() : null))
            .then((j) => setBlocks(j?.features || []))
            .catch(() => setBlocks([]));
    }, []);

    const scan = useCallback(async () => {
        setScanning(true); setErr(""); setSent(null);
        try { setJobs(await fetchJobs(400)); }
        catch (e) { setErr(`Could not reach the model server: ${e.message}`); }
        finally { if (alive.current) setScanning(false); }
    }, []);

    /*
     * Scan once the model server's address is actually known.
     *
     * The address is discovered asynchronously — the server publishes its
     * current tunnel and the app looks it up — so a scan fired on mount asks
     * an empty base, gets nothing, and the panel settles on "no runs found"
     * for a block that has nine. Keying the scan on the discovered base means
     * it runs when there is somewhere to ask, and again if the server moves.
     */
    const gpu = useGpuStatus();
    useEffect(() => { if (gpu.base) scan(); }, [gpu.base, scan]);

    const block = useMemo(
        () => (blocks || []).find((f) => f.properties?.clip === clip) || null,
        [blocks, clip]);

    const runs = useMemo(
        () => (jobs && block ? runsForBlock(jobs, block.geometry) : []),
        [jobs, block]);

    /* Draw the chosen block on the map, and photograph it for the report. */
    useEffect(() => {
        if (!map || !block) return;
        const data = { type: "FeatureCollection", features: [block] };
        try {
            if (hasSource(map, SRC)) map.getSource(SRC).setData(data);
            else {
                map.addSource(SRC, { type: "geojson", data });
                map.addLayer({ id: `${SRC}-fill`, type: "fill", source: SRC,
                               paint: { "fill-color": "#2DD4BF", "fill-opacity": 0.1 } });
                map.addLayer({ id: `${SRC}-line`, type: "line", source: SRC,
                               paint: { "line-color": "#2DD4BF", "line-width": 2 } });
            }
            const b = block.geometry.coordinates[0].reduce(
                (a, [x, y]) => [Math.min(a[0], x), Math.min(a[1], y), Math.max(a[2], x), Math.max(a[3], y)],
                [180, 90, -180, -90]);
            map.fitBounds([[b[0], b[1]], [b[2], b[3]]], { padding: 40, duration: 900 });
        } catch { /* style swapping; the next change redraws */ }
        return () => {
            for (const id of [`${SRC}-fill`, `${SRC}-line`]) {
                try { if (hasLayer(map, id)) map.removeLayer(id); } catch { /* raced */ }
            }
            try { if (hasSource(map, SRC)) map.removeSource(SRC); } catch { /* raced */ }
        };
    }, [map, block]);

    /** Build the consolidated PDF for the chosen block. */
    const build = useCallback(async () => {
        if (!block) throw new Error("no block selected");
        setBusy("Reading the runs…");
        const sections = [];
        for (const j of runs) sections.push(await describeJob(j));

        setBusy("Photographing the block…");
        const locator = map ? await captureWhenReady(map, { timeout: 8000 }) : null;

        setBusy("Composing the report…");
        const logo = await loadLogo();
        return buildAreaReport({
            clip, owner: roster.ownerOf(clip),
            areaM2: (block.properties?.area_km2 || 0) * 1e6,
            sections, locator, logo,
        });
    }, [block, runs, map, clip]);

    const preview = async () => {
        setErr(""); setSent(null);
        try {
            const { blob, filename } = await build();
            const a = document.createElement("a");
            a.href = URL.createObjectURL(blob);
            a.download = filename;
            a.click();
            setTimeout(() => URL.revokeObjectURL(a.href), 4000);
        } catch (e) { setErr(e.message); }
        finally { if (alive.current) setBusy(""); }
    };

    const send = async () => {
        setErr(""); setSent(null);
        try {
            const { blob, filename, pages } = await build();
            setBusy("Sending…");
            const r = await fetch(SEND_URL, {
                method: "POST", headers: { "content-type": "application/json" },
                body: JSON.stringify({
                    clip, clipLabel: clipLabel(clip),
                    runId: `${clip}-block`,
                    model: "Block report — all models",
                    title: `${clipLabel(clip)} — survey block report`,
                    areaLabel: `${(block.properties?.area_km2 || 0).toFixed(2)} km²`,
                    when: new Date().toLocaleString("en-IN"),
                    note: note.trim(),
                    stats: runs.slice(0, 4).map((j) => ({
                        label: j.task, value: "1", unit: "run",
                    })),
                    to: extra.trim(),
                    reportFilename: filename,
                    files: [{
                        name: filename, kind: "report",
                        label: `Block report — ${pages} pages, ${runs.length} models`,
                        contentType: "application/pdf", base64: await blobToB64(blob),
                    }],
                }),
            });
            const j = await r.json().catch(() => ({}));
            if (!r.ok) throw new Error(j?.error || `server returned ${r.status}`);
            setSent(j);
            logActivity({
                type: "Report Emailed", district: "Ongole", area: clipLabel(clip),
                status: "Completed",
                metrics: { models: runs.length, pages },
                meta: { kind: "block-report", clip },
            });
        } catch (e) { setErr(e.message); }
        finally { if (alive.current) setBusy(""); }
    };

    const owner = roster.ownerOf(clip);

    return (
        <div className="space-y-2.5 border-b p-4" style={{ borderColor: "var(--border-default)" }}>
            <div className="flex items-center justify-between">
                <span className="flex items-center gap-1.5 text-[11px] font-semibold"
                      style={{ color: "var(--text-primary)" }}>
                    <FileText size={13} style={{ color: "var(--signal)" }} /> Block report — all models
                </span>
                <button onClick={scan} title="rescan the model server"
                        className="rounded p-1 hover:bg-[var(--surface-2)]">
                    <RefreshCw size={12} className={scanning ? "animate-spin" : ""}
                               style={{ color: "var(--text-dim)" }} />
                </button>
            </div>
            <p className="text-[10px]" style={{ color: "var(--text-dim)" }}>
                Every finished run inside one survey block, merged into a single document —
                the most recent of each model.
            </p>

            <select value={clip} onChange={(e) => { setClip(e.target.value); setSent(null); }}
                    className="w-full rounded-md px-2 py-1.5 text-[11px]"
                    style={{ background: "var(--surface)", border: "1px solid var(--line)", color: "var(--text-primary)" }}>
                {ALL_CLIPS.map((c) => (
                    <option key={c} value={c}>
                        {clipLabel(c)}{roster.ownerOf(c) ? ` — ${roster.ownerOf(c)}` : " — unassigned"}
                    </option>
                ))}
            </select>

            {/* what was found */}
            <div className="rounded-md px-2 py-1.5 text-[10px]"
                 style={{ background: "var(--surface)", border: "1px solid var(--line)" }}>
                {jobs === null || scanning ? (
                    <span style={{ color: "var(--text-dim)" }}>
                        <Loader2 size={10} className="mr-1 inline animate-spin" />
                        {gpu.base ? " Reading the model server…" : " Finding the model server…"}
                    </span>
                ) : runs.length ? (
                    <>
                        <div className="mb-1 flex items-center justify-between">
                            <span style={{ color: "var(--text-primary)" }}>
                                <b>{runs.length}</b> model{runs.length > 1 ? "s" : ""} have run here
                            </span>
                            <Pill colour="var(--signal)" mono>{clipLabel(clip)}</Pill>
                        </div>
                        <div className="flex flex-wrap gap-1">
                            {runs.map((j) => (
                                <span key={j.id} className="rounded px-1.5 py-0.5 text-[9px]"
                                      style={{ background: "var(--surface-2)", color: "var(--text-dim)" }}>
                                    {j.task}
                                </span>
                            ))}
                        </div>
                    </>
                ) : (
                    <span style={{ color: "var(--warn)" }}>
                        No finished runs inside {clipLabel(clip)} yet. Run a model on it from Mapping first.
                    </span>
                )}
            </div>

            <div className="rounded-md px-2 py-1.5 text-[10px]"
                 style={{ background: "var(--surface)", border: "1px solid var(--line)", color: "var(--text-dim)" }}>
                {owner
                    ? <>Goes to <b style={{ color: "var(--text-primary)" }}>{owner}</b>, who monitors{" "}
                       {clipLabel(clip)}. Their address is held on the server.</>
                    : <span style={{ color: "var(--warn)" }}>
                        {clipLabel(clip)} has no reviewer assigned — assign one on the Admin page,
                        or type an address below.
                      </span>}
            </div>

            <label className="block">
                <span className="text-[10px]" style={{ color: "var(--text-dim)" }}>
                    Also send to (optional — comma separated)
                </span>
                <input value={extra} onChange={(e) => setExtra(e.target.value)}
                       placeholder="srinivas@example.com, someone@dept.gov.in"
                       className="mt-1 w-full rounded-md px-2 py-1.5 text-[11px]"
                       style={{ background: "var(--surface)", border: "1px solid var(--line)", color: "var(--text-primary)" }} />
            </label>

            <label className="block">
                <span className="text-[10px]" style={{ color: "var(--text-dim)" }}>Note (optional)</span>
                <textarea rows={2} value={note} onChange={(e) => setNote(e.target.value)}
                          placeholder="e.g. for the pre-monsoon review meeting"
                          className="mt-1 w-full resize-none rounded-md px-2 py-1.5 text-[11px]"
                          style={{ background: "var(--surface)", border: "1px solid var(--line)", color: "var(--text-primary)" }} />
            </label>

            <p className="text-[10px]" style={{ color: "var(--text-mute)" }}>
                Always copied to <span className="mono">{ADMIN_SHOWN}</span>.
            </p>

            <div className="flex gap-1.5">
                <Button className="flex-1" onClick={preview} disabled={!!busy || !runs.length}>
                    <Download size={12} /> Preview
                </Button>
                <Button variant="primary" className="flex-1" onClick={send} disabled={!!busy || !runs.length}>
                    {busy ? <Loader2 size={12} className="animate-spin" /> : <Send size={12} />}
                    {busy ? "Working…" : "Email report"}
                </Button>
            </div>

            {busy && <p className="mono text-[10px]" style={{ color: "var(--text-dim)" }}>{busy}</p>}

            {err && (
                <p className="rounded-md px-2 py-1.5 text-[10px]"
                   style={{ background: "var(--danger-dim)", border: "1px solid var(--danger)", color: "var(--danger)" }}>
                    {err}
                </p>
            )}

            {sent?.ok && (
                <div className="space-y-1 rounded-md px-2 py-1.5 text-[10px]"
                     style={{ background: "var(--ok-dim)", border: "1px solid var(--ok)" }}>
                    <div style={{ color: "var(--ok)" }}>
                        <Mail size={10} className="mr-1 inline" />
                        Sent to {(sent.to || []).join(", ")}
                        {sent.cc?.length ? ` · cc ${sent.cc.join(", ")}` : ""}
                    </div>
                    {sent.products?.[0] && (
                        <div style={{ color: "var(--text-dim)" }}>
                            {sent.products[0].name} · {kb(sent.products[0].bytes)}
                        </div>
                    )}
                    {sent.reportUrl && (
                        <a href={sent.reportUrl} target="_blank" rel="noreferrer"
                           className="underline" style={{ color: "var(--signal)" }}>
                            Open the hosted copy
                        </a>
                    )}
                </div>
            )}
        </div>
    );
}
