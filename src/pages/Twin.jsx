import React, { useEffect, useMemo, useRef, useState } from "react";
import { Box, ExternalLink, Maximize2, Minimize2, RefreshCw, AlertTriangle } from "lucide-react";
import { useGpuStatus, probeGpu } from "../lib/modelApi";

/*
 * The 3D digital twin, embedded.
 *
 * The twin is 2.3 GB of baked meshes, 0.12 m drone LOD tiles and DSM/DTM
 * textures. None of that can ship in the Vercel bundle, so it is served by
 * whichever laptop currently holds the serving slot - the same host this
 * page already talks to for imagery and models - and mounted there at
 * /twin. This page is the frame around it plus an honest account of what to
 * do when the host is not up, because a blank iframe is the least useful
 * thing a page can show.
 *
 * Three states, and the page says which one it is in rather than guessing:
 *
 *   no serving host      nothing published a tunnel, or the registry has
 *                        gone stale. The twin cannot be reached from
 *                        anywhere; start the stack on the serving laptop.
 *   host up, no twin     /api/health reports twin:false, so that machine is
 *                        serving imagery but does not hold the twin folder.
 *                        TWIN_DIR is what fixes it.
 *   mixed content        this page is https and the discovered base is a
 *                        plain-http address. A browser will not frame that,
 *                        and no amount of CORS changes it, so the page hands
 *                        over a direct link instead of a frame that would
 *                        silently stay empty.
 */

export default function Twin() {
    const gpu = useGpuStatus();
    const frame = useRef(null);
    const [full, setFull] = useState(false);
    const [nonce, setNonce] = useState(0);

    const base = (gpu.base || "").replace(/\/+$/, "");
    const twinUrl = base ? `${base}/twin/` : "";
    const mounted = gpu.info?.twin === true;
    const mixed =
        typeof window !== "undefined" &&
        window.location.protocol === "https:" &&
        base.startsWith("http://");

    // The twin is only advertised once /api/health has been read, so nudge a
    // probe on arrival rather than waiting out the 30 s recheck.
    useEffect(() => { probeGpu(true); }, []);

    useEffect(() => {
        const onKey = (e) => { if (e.key === "Escape") setFull(false); };
        window.addEventListener("keydown", onKey);
        return () => window.removeEventListener("keydown", onKey);
    }, []);

    const state = useMemo(() => {
        if (!base) return "nohost";
        if (mixed) return "mixed";
        if (gpu.info && !mounted) return "notmounted";
        if (!gpu.ok) return "probing";
        return "ready";
    }, [base, mixed, mounted, gpu.ok, gpu.info]);

    return (
        <div className={`twin-page${full ? " twin-full" : ""}`}>
            <header className="twin-bar">
                <div className="twin-title">
                    <Box size={16} />
                    <span>Ongole 3D Digital Twin</span>
                    <small>
                        15.23 × 15.39 km · 83,694 buildings · 45,252 trees · 112 confirmed water bodies
                    </small>
                </div>
                <div className="twin-actions">
                    <button
                        type="button"
                        onClick={() => setNonce((n) => n + 1)}
                        title="Reload the twin"
                    >
                        <RefreshCw size={14} /> Reload
                    </button>
                    <button
                        type="button"
                        onClick={() => setFull((f) => !f)}
                        title={full ? "Exit full screen (Esc)" : "Full screen"}
                    >
                        {full ? <Minimize2 size={14} /> : <Maximize2 size={14} />}
                        {full ? "Exit" : "Full screen"}
                    </button>
                    {twinUrl && (
                        <a href={twinUrl} target="_blank" rel="noopener noreferrer" title="Open in a new tab">
                            <ExternalLink size={14} /> New tab
                        </a>
                    )}
                </div>
            </header>

            {state === "ready" ? (
                <iframe
                    key={nonce}
                    ref={frame}
                    className="twin-frame"
                    src={twinUrl}
                    title="Ongole 3D Digital Twin"
                    allow="fullscreen; xr-spatial-tracking"
                    /* No sandbox: the twin is first-party content from our own
                       serving host, and sandboxing would cut off the WebGL
                       context and the fetches it makes for its own tiles. */
                />
            ) : (
                <div className="twin-msg">
                    <AlertTriangle size={30} />
                    {state === "nohost" && (
                        <>
                            <h3>No serving host is published right now</h3>
                            <p>
                                The twin is streamed from the laptop that holds it, not from this
                                site. Start the stack there with <code>start_everything.bat</code>{" "}
                                and this page will pick it up within a minute.
                            </p>
                        </>
                    )}
                    {state === "probing" && (
                        <>
                            <h3>Reaching the serving host…</h3>
                            <p>Discovered <code>{base}</code>. Waiting for it to answer a health check.</p>
                        </>
                    )}
                    {state === "notmounted" && (
                        <>
                            <h3>That host is up, but it does not hold the twin</h3>
                            <p>
                                <code>{base}</code> is serving imagery and models, and reports no
                                twin folder. Set <code>TWIN_DIR</code> on that machine to the
                                <code> Ongole_Drone_3D_Digital_Twin</code> directory and restart the
                                data server.
                            </p>
                        </>
                    )}
                    {state === "mixed" && (
                        <>
                            <h3>Cannot embed a plain-http host in an https page</h3>
                            <p>
                                The serving host is at <code>{base}</code>, which the browser will
                                not frame inside a secure page. Open it directly instead.
                            </p>
                            <p>
                                <a href={twinUrl} target="_blank" rel="noopener noreferrer">
                                    Open the twin in a new tab →
                                </a>
                            </p>
                        </>
                    )}
                </div>
            )}
        </div>
    );
}
