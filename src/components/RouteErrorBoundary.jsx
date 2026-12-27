/*
 * Catches anything thrown while a page renders, so a single bad component
 * degrades to a message instead of a white screen.
 *
 * Why this exists: the routed pages are lazy-loaded behind <Suspense>, and
 * Suspense has no error path. Two ordinary events therefore blanked the
 * entire application with nothing on screen to explain it —
 *
 *   1. A render error anywhere in a page. React unmounts the whole tree on
 *      an uncaught error by design, so one undefined property took out the
 *      navbar with it.
 *   2. A stale chunk. After a redeploy the hashed file a already-open tab
 *      asks for is gone, the dynamic import rejects, and the page is blank
 *      on the next navigation until someone thinks to hard-reload.
 *
 * The second is the common one in practice and is not a bug in the page at
 * all, so it gets its own message and a reload button rather than being
 * reported as a crash.
 */
import React from "react";
import { AlertTriangle, RefreshCw } from "lucide-react";

const CHUNK_HINTS = [
    "dynamically imported module",
    "Importing a module script failed",
    "Failed to fetch",
    "ChunkLoadError",
    "error loading dynamically imported module",
];

function looksLikeStaleChunk(err) {
    const m = `${err?.name || ""} ${err?.message || ""}`;
    return CHUNK_HINTS.some((h) => m.toLowerCase().includes(h.toLowerCase()));
}

export default class RouteErrorBoundary extends React.Component {
    constructor(props) {
        super(props);
        this.state = { err: null };
    }

    static getDerivedStateFromError(err) {
        return { err };
    }

    componentDidCatch(err, info) {
        // Keep the stack in the console; the panel stays readable.
        console.error("page error:", err, info?.componentStack);
    }

    componentDidUpdate(prev) {
        // A new route should get a clean slate, otherwise the message is
        // sticky and the rest of the app looks broken too.
        if (prev.routeKey !== this.props.routeKey && this.state.err) {
            this.setState({ err: null });
        }
    }

    render() {
        const { err } = this.state;
        if (!err) return this.props.children;

        const stale = looksLikeStaleChunk(err);
        return (
            <div style={{
                display: "flex", alignItems: "center", justifyContent: "center",
                height: "70vh", padding: 24,
            }}>
                <div style={{
                    maxWidth: 520, background: "var(--surface)",
                    border: "1px solid var(--line)", borderRadius: "var(--r-lg)",
                    boxShadow: "var(--sh-lg)", padding: 20,
                }}>
                    <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 10 }}>
                        <AlertTriangle size={18} style={{ color: stale ? "var(--alert)" : "var(--critical)" }} />
                        <span style={{ fontSize: 15, fontWeight: 600, color: "var(--text)" }}>
                            {stale ? "This page was updated" : "This page could not be displayed"}
                        </span>
                    </div>

                    <p style={{ fontSize: 12.5, lineHeight: 1.6, color: "var(--text-dim)", margin: 0 }}>
                        {stale
                            ? "A newer version of the application has been published since this tab was "
                              + "opened, so the file it asked for is no longer there. Reloading picks up "
                              + "the current version. Nothing is wrong with your data."
                            : "Something in this page failed to render. The rest of the platform is "
                              + "unaffected — you can switch to another section, or reload to try again."}
                    </p>

                    {!stale && (
                        <pre style={{
                            marginTop: 12, padding: 10, borderRadius: "var(--r-sm)",
                            background: "var(--ink)", border: "1px solid var(--line)",
                            color: "var(--text-mute)", fontSize: 11, whiteSpace: "pre-wrap",
                            fontFamily: "var(--font-mono)", maxHeight: 140, overflow: "auto",
                        }}>{String(err?.message || err)}</pre>
                    )}

                    <button
                        onClick={() => window.location.reload()}
                        style={{
                            marginTop: 14, display: "inline-flex", alignItems: "center", gap: 6,
                            padding: "7px 14px", borderRadius: "var(--r-sm)", border: "none",
                            background: "var(--signal)", color: "#04201C",
                            fontSize: 12.5, fontWeight: 600, cursor: "pointer",
                        }}>
                        <RefreshCw size={13} /> Reload
                    </button>
                </div>
            </div>
        );
    }
}
