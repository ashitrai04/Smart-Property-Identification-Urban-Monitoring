import { useCallback, useEffect, useState } from "react";
import { AlertTriangle, Check, ChevronDown, Cpu, Loader, Server, Wand2, XOctagon } from "lucide-react";
import { Button } from "./ui";
import {
    AUTO_NODE,
    cancelPendingJobs,
    pendingJobs,
    probeGpu,
    setGpuNode,
    useGpuStatus,
} from "../lib/modelApi";

/*
 * Which machine runs the models, and what is queued on it.
 *
 * Two things the bar could not say before. First, more than one machine
 * serves: the registry picks by card size, so turning on a bigger one moves
 * every run to it silently - correct by default, wrong when that card is
 * already busy with somebody else's job or when the operator wants the run
 * on the laptop in front of them. Second, the queue lives on the server, so
 * an area drawn here can sit behind work started in another browser
 * entirely, with nothing on screen to say why it has not begun.
 */

const fmtAgo = (sec) => {
    if (!sec) return null;
    const d = Math.max(0, Math.round(Date.now() / 1000 - sec));
    if (d < 90) return `${d}s ago`;
    if (d < 5400) return `${Math.round(d / 60)}m ago`;
    return `${Math.round(d / 3600)}h ago`;
};

function Row({ on, dim, onClick, icon: Icon, title, sub, right }) {
    return (
        <button
            onClick={onClick}
            className="flex w-full items-start gap-2 px-3 py-[7px] text-left hover:bg-[var(--surface-2)]"
            style={{ opacity: dim ? 0.55 : 1 }}
        >
            <Icon size={13} className="mt-[2px] shrink-0"
                  style={{ color: on ? "var(--signal)" : "var(--text-mute)" }} />
            <span className="min-w-0 flex-1">
                <span className="block truncate text-[12px]"
                      style={{ color: on ? "var(--signal)" : "var(--text)" }}>
                    {title}
                </span>
                {sub && (
                    <span className="mt-[1px] block text-[10px]" style={{ color: "var(--text-mute)" }}>
                        {sub}
                    </span>
                )}
            </span>
            {right}
            {on && <Check size={12} className="mt-[2px] shrink-0" style={{ color: "var(--signal)" }} />}
        </button>
    );
}

export default function GpuNodesMenu({ tight, tiny }) {
    const gpu = useGpuStatus();
    const [open, setOpen] = useState(false);
    // undefined = not looked yet, array = the queue, "error" = could not read it
    const [queue, setQueue] = useState(undefined);
    const [busy, setBusy] = useState(false);
    const [note, setNote] = useState("");

    const nodes = gpu.nodes || [];
    const live = nodes.filter((n) => n.online).length;
    const pinned = gpu.pin && gpu.pin !== AUTO_NODE ? gpu.pin : null;
    const servingHost = nodes.find((n) => n.url === gpu.base)?.host || null;
    const freeGb = gpu.info?.gpu?.free_gb;

    /* Only poll the queue while the menu is open: this goes through the
       tunnel, and a background poll on every page would compete with the
       tiles and the progress ticks of the very job it is reporting on. */
    const refresh = useCallback(async () => {
        try {
            setQueue(await pendingJobs());
        } catch {
            // A machine running an older build has no /area/queue and answers
            // 404. Say that, rather than sitting on "Checking..." for ever.
            setQueue("error");
        }
    }, []);

    useEffect(() => {
        if (!open) return undefined;
        refresh();
        const iv = setInterval(refresh, 5000);
        return () => clearInterval(iv);
    }, [open, refresh]);

    const choose = async (host) => {
        setNote("");
        await setGpuNode(host);
        refresh();
    };

    const cancelAll = async () => {
        setBusy(true);
        setNote("");
        try {
            const done = await cancelPendingJobs();
            const ok = done.filter((d) => d.ok).length;
            setNote(done.length === 0
                ? "Nothing was queued."
                : `Cancelled ${ok} of ${done.length}. A job inside a window stops after it.`);
            // Panels watching for this reset their own pending run.
            window.dispatchEvent(new CustomEvent("sp:jobs-cancelled", { detail: done }));
            await refresh();
        } catch {
            setNote("Could not reach the serving machine to cancel.");
        } finally {
            setBusy(false);
        }
    };

    if (!gpu.base && !nodes.length) return null;

    const label = gpu.ok
        ? `AI · ${servingHost || "GPU"}${freeGb != null ? ` ${freeGb} GB free` : ""}`
        : pinned ? `AI · ${pinned} not answering` : "AI · HF fallback";

    return (
        <div className="relative shrink-0">
            <Button
                onClick={() => setOpen((v) => !v)}
                aria-expanded={open}
                title={`Model serving${live ? ` · ${live} node${live === 1 ? "" : "s"} live` : ""}`}
            >
                <span className={`live-dot ${gpu.ok ? "" : "warn"}`} />
                {!tiny && !tight && label}
                {live > 1 && (
                    <span className="mono text-[10px] tabular-nums" style={{ color: "var(--text-mute)" }}>
                        {live}
                    </span>
                )}
                <ChevronDown size={11} style={{ opacity: 0.6, transform: open ? "rotate(180deg)" : "none", transition: "transform 150ms" }} />
            </Button>

            {open && (
                <>
                    <div className="fixed inset-0 z-40" onClick={() => setOpen(false)} />
                    <div
                        className="anim-fade-up absolute right-0 top-full z-50 mt-1 w-[290px] overflow-hidden rounded-[8px] py-1"
                        style={{ background: "var(--surface)", border: "1px solid var(--line)", boxShadow: "var(--sh-lg)" }}
                    >
                        <div className="px-3 pb-1 pt-1.5 text-[9px] uppercase tracking-[0.14em]"
                             style={{ color: "var(--text-mute)" }}>
                            Runs the models{live ? ` · ${live} live` : ""}
                        </div>

                        <Row
                            on={!pinned}
                            onClick={() => choose(AUTO_NODE)}
                            icon={Wand2}
                            title="Automatic"
                            sub="Biggest free card the registry knows about"
                        />

                        {nodes.map((n) => (
                            <Row
                                key={n.host}
                                on={pinned === n.host}
                                dim={!n.online}
                                onClick={() => choose(n.host)}
                                icon={Server}
                                title={n.host}
                                sub={[
                                    n.gpu_gb != null ? `${n.gpu_gb} GB` : null,
                                    n.online ? (n.host === servingHost ? "serving now" : "live") : "not heartbeating",
                                    fmtAgo(n.heartbeat),
                                ].filter(Boolean).join(" · ")}
                            />
                        ))}

                        {!nodes.length && (
                            <div className="px-3 py-2 text-[11px]" style={{ color: "var(--text-mute)" }}>
                                No machine has reported in. Running on the CPU fallback.
                            </div>
                        )}

                        {gpu.pinOffline && pinned && (
                            <div className="mx-3 my-1 flex items-start gap-1.5 rounded-[6px] px-2 py-1.5 text-[10px]"
                                 style={{ background: "var(--alert-dim, rgba(255,176,32,0.10))", color: "var(--alert)" }}>
                                <AlertTriangle size={12} className="mt-[1px] shrink-0" />
                                <span>
                                    <b>{pinned}</b> is pinned but not reporting in. Nothing has been
                                    moved — choose Automatic to let the registry pick.
                                </span>
                            </div>
                        )}

                        <div className="mx-3 my-1 h-px" style={{ background: "var(--line)" }} />

                        <div className="px-3 pb-1 pt-0.5 text-[9px] uppercase tracking-[0.14em]"
                             style={{ color: "var(--text-mute)" }}>
                            Queue on {servingHost || "the serving machine"}
                            {Array.isArray(queue) && queue.length > 0 ? ` · ${queue.length}` : ""}
                        </div>

                        {/* Scrolls: a large area runs as dozens of pieces, and
                            the list must not push the Cancel button off screen. */}
                        <div className="max-h-[260px] overflow-y-auto px-3 pb-1 text-[11px]" style={{ color: "var(--text-dim)" }}>
                            {queue === undefined
                                ? "Checking…"
                                : queue === "error"
                                ? "Could not read the queue from this machine."
                                : queue.length === 0
                                    ? "Nothing queued or running."
                                    : queue.map((j) => (
                                        <div key={j.id} className="flex items-center justify-between gap-2 py-[1px]">
                                            <span className="mono truncate text-[10px]">{j.task}</span>
                                            <span className="text-[10px]" style={{ color: "var(--text-mute)" }}>
                                                {j.status}{j.progress != null ? ` ${Math.round(100 * j.progress)}%` : ""}
                                            </span>
                                        </div>
                                    ))}
                        </div>

                        <div className="px-3 pb-2 pt-1">
                            <Button
                                variant="ghost"
                                onClick={cancelAll}
                                disabled={busy || (Array.isArray(queue) && queue.length === 0)}
                                className="w-full justify-center"
                                style={{ color: "var(--critical)", borderColor: "var(--line)" }}
                                title="Cancel everything queued or running on this machine"
                            >
                                {busy ? <Loader size={12} className="spin" /> : <XOctagon size={12} />}
                                {busy ? "Cancelling…" : "Cancel queued work"}
                            </Button>
                            {note && (
                                <div className="mt-1.5 text-[10px]" style={{ color: "var(--text-mute)" }}>
                                    {note}
                                </div>
                            )}
                        </div>

                        <div className="mx-3 my-1 h-px" style={{ background: "var(--line)" }} />
                        <button
                            onClick={() => { probeGpu(true); refresh(); }}
                            className="flex w-full items-center gap-2 px-3 py-[7px] text-left text-[11px] hover:bg-[var(--surface-2)]"
                            style={{ color: "var(--text-dim)" }}
                        >
                            <Cpu size={12} style={{ color: "var(--text-mute)" }} />
                            Re-check now
                        </button>
                    </div>
                </>
            )}
        </div>
    );
}
