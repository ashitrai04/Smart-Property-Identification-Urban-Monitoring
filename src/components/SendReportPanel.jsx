/*
 * "This run is finished — send it to whoever is watching this block."
 *
 * Appears under the run button once a model has produced something. It
 * resolves the drawn area to a survey block, names the reviewer who owns it,
 * builds the two-page report from what is on screen, and mails it with the
 * vector and raster exports attached.
 *
 * The recipient's address is deliberately not known to this component. The
 * reviewers are named people with personal addresses and both this repository
 * and the compiled bundle are public, so the roster of addresses lives on the
 * server and only a block id is sent to it. What the operator sees is a name;
 * what they can do is override it with an address typed by hand, which is the
 * manual control the team asked for.
 */
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Download, Mail, Send } from "lucide-react";
import { Button, Pill } from "./ui";
import { clipLabel as fmtClip } from "../data/clipOwners";
import { useRoster } from "../lib/rosterClient";
import { clipForGeometry } from "../lib/clipLookup";
import { captureWhenReady } from "../lib/mapCapture";
import { buildRunReport, loadLogo } from "../lib/runReport";
import { dedupe, describeRun } from "../lib/reportData";
import { collectProducts } from "../lib/reportProducts";
import { hasLayer, hasSource } from "../lib/mapSafe";
import { imageryBeforeId } from "../lib/mapOrder";
import { gpuBase } from "../lib/modelApi";
import { logActivity } from "../lib/activityLog";

/* In development the Vite server has no serverless functions, so sends go to
   the deployed one. Its CORS allowlist includes the dev origins for exactly
   this reason. Set VITE_REPORT_API to point somewhere else. */
const SEND_URL = import.meta.env.VITE_REPORT_API
    || (import.meta.env.DEV
        ? "https://smart-property-identification-urban.vercel.app/api/send-report"
        : "/api/send-report");

const ADMIN_SHOWN = "contact@yantrikaran.com";
const CHANGE_TASKS = new Set(["waterchange", "buildingchange", "vegchange"]);

const kb = (n) => (n >= 1048576 ? `${(n / 1048576).toFixed(1)} MB` : `${Math.max(1, Math.round(n / 1024))} KB`);

export default function SendReportPanel({
    map, geometry, task, taskLabel, job, feats = [], legend = null,
    heights = null, imagery = [], imageryId = "", imageryIdB = "", isRaster = false,
}) {
    const [block, setBlock] = useState({ clip: null, owner: null, resolved: false });
    const roster = useRoster();
    const [to, setTo] = useState("");
    const [note, setNote] = useState("");
    const [busy, setBusy] = useState("");
    const [result, setResult] = useState(null);
    const [err, setErr] = useState("");
    const [open, setOpen] = useState(false);
    const alive = useRef(true);

    /* Set on mount as well as cleared on unmount. Clearing alone is a trap:
       StrictMode mounts, unmounts and mounts again, so a ref that is only
       ever set to false stays false for the rest of the component's life and
       every "if still mounted" guard silently swallows its update — here, the
       spinner never stopped. */
    useEffect(() => { alive.current = true; return () => { alive.current = false; }; }, []);

    /* Which block did they draw in? */
    useEffect(() => {
        let gone = false;
        if (!geometry) { setBlock({ clip: null, owner: null, resolved: false }); return; }
        clipForGeometry(geometry).then((r) => {
            if (!gone) setBlock({ clip: r.clip, owner: r.owner, resolved: true });
        });
        return () => { gone = true; };
    }, [geometry]);

    const epochs = useMemo(() => {
        const byId = (id) => imagery.find((im) => im.id === id);
        const a = byId(imageryId), b = byId(imageryIdB);
        if (a && b) return [{ label: a.name || a.id, role: "before" }, { label: b.name || b.id, role: "after" }];
        if (a) return [{ label: a.name || a.id, role: "single" }];
        return [];
    }, [imagery, imageryId, imageryIdB]);

    const isChange = CHANGE_TASKS.has(task);
    /* Both epochs were picked for the run, so both can be photographed —
       whether or not the operator happens to have their layers switched on.
       They are added for the capture and taken away again if they were not
       already there. */
    const canShowEpochs = isChange && !!imageryId && !!imageryIdB;

    /* Every server imagery raster currently on the map, not just the two
       epochs. Any of the others — the drone orthomosaic above all — draws on
       top of both epochs and would be what the camera actually sees. */
    const imageryLayerIds = useCallback(() => {
        try {
            return (map?.getStyle?.()?.layers || [])
                .filter((l) => l.type === "raster" && String(l.id).startsWith("srv-img-"))
                .map((l) => l.id);
        } catch { return []; }
    }, [map]);

    /*
     * Photograph the map.
     *
     * A change run wants the two dates side by side and the overlay after
     * them, which means driving the epoch rasters before each frame. That is
     * only possible when the operator has those layers switched on — if they
     * are not on the map there is nothing to photograph, and the report falls
     * back to a single frame of the result rather than inventing two.
     */
    const takeShots = useCallback(async () => {
        if (!map) return { shots: [], extraShot: null };

        const resultLayers = ["area-landcover-raster", "area-model-fill", "area-model-line"];
        const saved = resultLayers
            .filter((id) => hasLayer(map, id))
            .map((id) => {
                const prop = id.includes("landcover") ? "raster-opacity"
                    : id.endsWith("-fill") ? "fill-opacity" : "line-opacity";
                let was = null;
                try { was = map.getPaintProperty(id, prop); } catch { /* ignore */ }
                return { id, prop, was };
            });
        const setResultOpacity = (v) => saved.forEach(({ id, prop, was }) => {
            try { map.setPaintProperty(id, prop, v === null ? was : v); } catch { /* raced */ }
        });
        /*
         * Put the two epochs on the map if they are not already there.
         *
         * The report used to photograph only what the operator had switched
         * on, so a change run done without manually enabling both epoch
         * layers produced a single frame and no overlay — the comparison the
         * whole report exists for, missing, because of a sidebar checkbox.
         * The run itself names both epochs, so the report can fetch them.
         *
         * Anything added here is removed in the `finally` below; a layer the
         * operator already had stays, at the opacity they left it.
         */
        const borrowed = [];
        const ensureEpoch = (imgId) => {
            if (!imgId) return;
            const key = `srv-img-${imgId}`;
            if (hasLayer(map, key)) return;
            try {
                if (!hasSource(map, key)) {
                    map.addSource(key, {
                        type: "raster", tileSize: 512,
                        tiles: [`${gpuBase()}/imagery/${imgId}/tiles/{z}/{x}/{y}.webp?size=512`],
                    });
                }
                // Below the result overlay, so the detection still draws on top.
                map.addLayer({ id: key, type: "raster", source: key,
                               paint: { "raster-opacity": 0 } }, imageryBeforeId(map));
                borrowed.push(key);
            } catch { /* the epoch simply will not appear; handled below */ }
        };
        if (isChange && canShowEpochs) { ensureEpoch(imageryId); ensureEpoch(imageryIdB); }

        /* Show exactly one epoch and nothing else.
           Setting the wanted epoch to 1 is not enough on its own: the drone
           orthomosaic and any other server raster sit in the same stack and
           whichever is highest is what the camera sees. Both frames then come
           back identical — and identical frames captioned "before" and
           "after" are worse than no pictures at all, because they look like
           evidence of no change. */
        const allImagery = imageryLayerIds();
        const savedImagery = allImagery.map((id) => {
            let was = 1;
            try { was = map.getPaintProperty(id, "raster-opacity"); } catch { /* ignore */ }
            return { id, was };
        });
        const soloEpoch = (wantId) => {
            const key = wantId ? `srv-img-${wantId}` : null;
            for (const { id } of savedImagery) {
                try { map.setPaintProperty(id, "raster-opacity", id === key ? 1 : 0); } catch { /* raced */ }
            }
        };
        const restoreImagery = () => savedImagery.forEach(({ id, was }) => {
            try { map.setPaintProperty(id, "raster-opacity", was == null ? 1 : was); } catch { /* raced */ }
        });

        try {
            if (isChange && canShowEpochs) {
                setResultOpacity(0);

                soloEpoch(imageryId);
                const before = await captureWhenReady(map, { timeout: 9000 });

                soloEpoch(imageryIdB);
                const after = await captureWhenReady(map, { timeout: 9000 });

                // Overlay last, over the later date — the frame the finding
                // is actually read off.
                setResultOpacity(null);
                const overlay = await captureWhenReady(map, { timeout: 9000 });

                /* If the two dates came back byte-identical the epoch swap did
                   not take (a layer that refused to repaint, or two entries
                   pointing at one raster). Say so rather than print the same
                   picture twice under two different years. */
                const same = before && after && before === after;
                const shots = same
                    ? [{ caption: `${epochs[1]?.label || "later epoch"} — the two dates could not be`
                                  + ` shown separately; see the overlay`, dataUrl: after }]
                    : [
                        { caption: `Before — ${epochs[0]?.label || "earlier epoch"}`, dataUrl: before },
                        { caption: `After — ${epochs[1]?.label || "later epoch"}`, dataUrl: after },
                    ];

                return {
                    shots,
                    extraShot: overlay
                        ? { title: "Change overlay on the later image", dataUrl: overlay,
                            caption: "Detected change, drawn over the later date" }
                        : null,
                };
            }

            /* Not a change run, or the epochs are not on the map. Still give a
               change run its overlay frame — that is the result itself, and
               leaving it out was why a report could arrive with no overlay. */
            const one = await captureWhenReady(map, { timeout: 9000 });
            return {
                shots: [{ caption: `${taskLabel || task} result over the imagery`, dataUrl: one }],
                extraShot: null,
            };
        } finally {
            // Whatever happened, the map is left exactly as the operator had
            // it: this runs on their live view, not on a copy. Layers this
            // function borrowed go away; theirs keep the opacity they had.
            setResultOpacity(null);
            restoreImagery();
            for (const key of borrowed) {
                try { if (hasLayer(map, key)) map.removeLayer(key); } catch { /* raced */ }
                try { if (hasSource(map, key)) map.removeSource(key); } catch { /* raced */ }
            }
            try { map.triggerRepaint(); } catch { /* gone */ }
        }
    }, [map, isChange, canShowEpochs, imageryId, imageryIdB, epochs, task, taskLabel, imageryLayerIds]);

    /** Build the report object + PDF. Shared by preview and send. */
    const build = useCallback(async () => {
        setBusy("Photographing the map…");
        const { shots, extraShot } = await takeShots();
        setBusy("Composing the report…");
        const logo = await loadLogo();
        // Deduplicated once, here, so the figures in the report and the
        // features in the attached exports are the same set of objects.
        const clean = dedupe(feats);
        // The run's own statistics - which surface its heights came from, how
        // its outlines were corrected, which Sentinel-2 pass it read. The panel
        // holds only the job's id and status, so they are asked for here.
        let fullJob = job;
        if (job?.id && !job.stats) {
            try {
                const r = await fetch(`${gpuBase()}/area/${encodeURIComponent(job.id)}`);
                if (r.ok) fullJob = { ...job, ...(await r.json()) };
            } catch { /* the report is still written from what is on the map */ }
        }
        const desc = describeRun({
            task, taskLabel, job: fullJob, feats: clean, legend, heights, geometry,
            clip: block.clip, owner: block.owner, imagery: epochs,
            shots, extraShot, logo,
        });
        const { blob, filename } = buildRunReport(desc);
        return { desc, blob, filename, feats: clean };
    }, [takeShots, task, taskLabel, job, feats, legend, heights, geometry, block, epochs]);

    const preview = async () => {
        setErr(""); setResult(null);
        try {
            const { blob, filename } = await build();
            const a = document.createElement("a");
            a.href = URL.createObjectURL(blob);
            a.download = filename;
            a.click();
            setTimeout(() => URL.revokeObjectURL(a.href), 4000);
        } catch (e) {
            setErr(`Could not build the report: ${e.message}`);
        } finally {
            if (alive.current) setBusy("");
        }
    };

    const send = async () => {
        setErr(""); setResult(null);
        try {
            const { desc, blob, filename, feats: clean } = await build();

            const files = await collectProducts({
                reportBlob: blob, reportName: filename, feats: clean, job, isRaster,
                baseName: `${task}_${fmtClip(block.clip).replace(/\s+/g, "").toLowerCase()}`,
                onStep: (s) => alive.current && setBusy(s),
            });

            setBusy("Sending…");
            const r = await fetch(SEND_URL, {
                method: "POST", headers: { "content-type": "application/json" },
                body: JSON.stringify({
                    clip: block.clip, clipLabel: fmtClip(block.clip), runId: desc.runId,
                    model: desc.modelLabel, title: desc.title, areaLabel: desc.areaLabel,
                    when: new Date().toLocaleString("en-IN"), note: note.trim(),
                    stats: desc.emailStats, to: to.trim(), reportFilename: filename,
                    files: files.map(({ bytes, ...f }) => f),
                }),
            });
            const j = await r.json().catch(() => ({}));

            if (!r.ok) throw new Error(j?.error || `server returned ${r.status}`);

            setResult({ ...j, files });
            logActivity({
                type: "Report Emailed", district: "Ongole", area: fmtClip(block.clip),
                status: "Completed",
                metrics: { recipients: (j.to || []).length, products: files.length },
                meta: { task, runId: desc.runId, clip: block.clip },
            });
        } catch (e) {
            setErr(e.message || "send failed");
        } finally {
            if (alive.current) setBusy("");
        }
    };

    // The live roster wins: a block assigned on the admin console must read
    // as assigned here the moment it is saved, not at the next deploy.
    const ownerName = roster.ownerOf(block.clip) || block.owner;
    const unassigned = block.resolved && !ownerName;
    const outside = block.resolved && !block.clip;

    return (
        <div data-tour="send-report" className="space-y-2 rounded-md p-2"
             style={{ background: "var(--surface-2)", border: "1px solid var(--line)" }}>

            <button onClick={() => setOpen((v) => !v)}
                    className="flex w-full items-center justify-between text-[11px]">
                <span className="flex items-center gap-1.5" style={{ color: "var(--text-primary)" }}>
                    <Mail size={12} /> Send this result to the block reviewer
                </span>
                <Pill colour={outside ? "var(--warn)" : "var(--signal)"} mono>
                    {outside ? "no block" : fmtClip(block.clip)}
                </Pill>
            </button>

            {open && (
                <div className="space-y-2 border-t pt-2" style={{ borderColor: "var(--line)" }}>

                    {/* who it goes to */}
                    <div className="rounded-md px-2 py-1.5 text-[10px]"
                         style={{ background: "var(--surface)", border: "1px solid var(--line)" }}>
                        {outside ? (
                            <span style={{ color: "var(--warn)" }}>
                                This area falls outside the 24 Ongole survey blocks, so no reviewer is assigned.
                                Type an address below, or it goes to the admin alone.
                            </span>
                        ) : unassigned ? (
                            <span style={{ color: "var(--warn)" }}>
                                <b>{fmtClip(block.clip)}</b> has no reviewer assigned yet. Type an address
                                below, or it goes to the admin alone.
                            </span>
                        ) : (
                            <span style={{ color: "var(--text-dim)" }}>
                                Goes to <b style={{ color: "var(--text-primary)" }}>{ownerName}</b>, who monitors{" "}
                                <b style={{ color: "var(--text-primary)" }}>{fmtClip(block.clip)}</b>.
                                Their address is held on the server and is not shown here.
                            </span>
                        )}
                    </div>

                    <label className="block">
                        <span className="text-[10px]" style={{ color: "var(--text-dim)" }}>
                            Send to a different address (optional — overrides the assignment)
                        </span>
                        <input type="email" value={to} onChange={(e) => setTo(e.target.value)}
                               placeholder={ownerName ? `leave blank to use ${ownerName}'s address` : "name@example.com"}
                               className="mt-1 w-full rounded-md px-2 py-1.5 text-[11px]"
                               style={{ background: "var(--surface)", border: "1px solid var(--line)",
                                        color: "var(--text-primary)" }} />
                    </label>

                    <p className="text-[10px]" style={{ color: "var(--text-mute)" }}>
                        Always copied to <span className="mono">{ADMIN_SHOWN}</span>. Sent from a
                        no-reply address; replies route to the organisation inbox.
                    </p>

                    <label className="block">
                        <span className="text-[10px]" style={{ color: "var(--text-dim)" }}>Note for the reviewer (optional)</span>
                        <textarea rows={2} value={note} onChange={(e) => setNote(e.target.value)}
                                  placeholder="e.g. please verify the two cleared plots on the north edge"
                                  className="mt-1 w-full resize-none rounded-md px-2 py-1.5 text-[11px]"
                                  style={{ background: "var(--surface)", border: "1px solid var(--line)",
                                           color: "var(--text-primary)" }} />
                    </label>

                    {isChange && (
                        canShowEpochs ? (
                            <p className="rounded-md px-2 py-1.5 text-[10px]"
                               style={{ background: "var(--surface)", border: "1px solid var(--line)", color: "var(--text-dim)" }}>
                                The report carries three frames — both dates and the change
                                overlay. They are fetched for the report; you do not need the
                                epoch layers switched on.
                            </p>
                        ) : (
                            <p className="rounded-md px-2 py-1.5 text-[10px]"
                               style={{ background: "var(--warn-dim)", border: "1px solid var(--warn)", color: "var(--warn)" }}>
                                This run has no two epochs recorded, so the report carries one
                                frame of the result only.
                            </p>
                        )
                    )}

                    <div className="flex gap-1.5">
                        <Button className="flex-1" onClick={preview} disabled={!!busy}>
                            <Download size={12} /> Preview PDF
                        </Button>
                        <Button variant="primary" className="flex-1" onClick={send} disabled={!!busy}>
                            <Send size={12} /> {busy ? "Working…" : "Send report"}
                        </Button>
                    </div>

                    {busy && <p className="text-[10px] mono" style={{ color: "var(--text-dim)" }}>{busy}</p>}

                    {err && (
                        <p className="rounded-md px-2 py-1.5 text-[10px]"
                           style={{ background: "var(--danger-dim)", border: "1px solid var(--danger)", color: "var(--danger)" }}>
                            {err}
                        </p>
                    )}

                    {result?.ok && (
                        <div className="space-y-1 rounded-md px-2 py-1.5 text-[10px]"
                             style={{ background: "var(--ok-dim)", border: "1px solid var(--ok)" }}>
                            <div style={{ color: "var(--ok)" }}>
                                Sent to {(result.to || []).join(", ")}
                                {result.cc?.length ? ` · cc ${result.cc.join(", ")}` : ""}
                            </div>
                            <div style={{ color: "var(--text-dim)" }}>
                                {(result.files || []).map((f) => `${f.label.split("—")[0].trim()} ${kb(f.bytes)}`).join(" · ")}
                            </div>
                            {result.reportUrl && (
                                <a href={result.reportUrl} target="_blank" rel="noreferrer"
                                   className="underline" style={{ color: "var(--signal)" }}>
                                    Open the hosted copy
                                </a>
                            )}
                            {result.pruned && (
                                <div style={{ color: "var(--text-mute)" }}>
                                    Storage: {result.pruned.kept} reports kept
                                    {result.pruned.removed ? `, ${result.pruned.removed} older files removed` : ""}.
                                </div>
                            )}
                        </div>
                    )}
                </div>
            )}
        </div>
    );
}
