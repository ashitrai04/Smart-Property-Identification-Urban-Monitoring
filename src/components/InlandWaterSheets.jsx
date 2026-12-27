/*
 * The three reference surfaces of the inland-water feature, as sheets over
 * the map rather than pages of their own.
 *
 *   reliability   which parameters this platform reports, which it derives,
 *                 and which it refuses outright.
 *   method        every algorithm, its citation, its equation and its caveat.
 *   calibration   fit local chlorophyll coefficients against field
 *                 measurements, and adopt them only if they earn it.
 *
 * They are one sheet over the map, not routes of their own. A reader reaches
 * for the reliability matrix in the middle of reading a number, and sending
 * them to another route would lose the water body they were looking at.
 *
 * The reliability matrix is the feature's central claim. GSH-FISH-01 asks
 * which parameters can reliably be estimated; answering that honestly means
 * publishing the refusals with the same prominence as the retrievals, which
 * is why the five not_retrievable rows are shown first and in full.
 */
import React, { useEffect, useState } from "react";
import { AlertTriangle, BookOpen, CheckCircle2, FlaskConical, Ruler, X } from "lucide-react";
import { Button, Empty, KV, Pill, Spinner } from "./ui";
import { OFFLINE, iwAdopt, iwCalibration, iwCitations, iwReliability } from "../lib/inlandWaterApi";

/*
 * One sheet, three tabs — not three sheets.
 *
 * They began as three independent overlays opened from three buttons in the
 * map's top bar, and the scrim then sat on top of those buttons: with the
 * reliability matrix open, clicking "Method" hit the scrim and merely closed
 * what was there. Switching reference material is a normal thing to want
 * halfway through reading, so the switch belongs inside the sheet.
 */
const TABS = [
    { key: "reliability", label: "Accuracy & scope", icon: CheckCircle2,
      title: "What this platform measures, and how accurately",
      sub: "Every parameter, its algorithm, its stated accuracy and its limits — and the ones that belong to field sampling instead." },
    { key: "method", label: "Method", icon: BookOpen,
      title: "Method & provenance",
      sub: "Every algorithm in this feature, with its source, its equation and the limits its authors stated." },
    { key: "calibration", label: "Calibration", icon: Ruler,
      title: "Chlorophyll calibration",
      sub: "Fit local NDCI coefficients against field chlorophyll, and adopt them only if they beat the published ones." },
];

export function ReferenceSheet({ tab, onTab, onClose }) {
    useEffect(() => {
        const esc = (e) => { if (e.key === "Escape") onClose(); };
        window.addEventListener("keydown", esc);
        return () => window.removeEventListener("keydown", esc);
    }, [onClose]);

    const meta = TABS.find((t) => t.key === tab) || TABS[0];
    const Icon = meta.icon;
    return (
        <div className="absolute inset-0 z-40 flex justify-end" style={{ background: "rgba(5, 9, 16, 0.55)" }}
             onClick={onClose}>
            <div className="flex h-full w-[560px] max-w-[96vw] flex-col"
                 style={{ background: "var(--surface)", borderLeft: "1px solid var(--line)", boxShadow: "var(--sh-lg)" }}
                 onClick={(e) => e.stopPropagation()}>
                <div className="flex items-start gap-2 px-4 pb-2 pt-3">
                    <Icon size={16} className="mt-[2px]" style={{ color: "var(--signal)" }} />
                    <div className="min-w-0 flex-1">
                        <div className="text-[14px] font-medium" style={{ color: "var(--text)" }}>{meta.title}</div>
                        <p className="mt-0.5 text-[11px] leading-relaxed" style={{ color: "var(--text-mute)" }}>{meta.sub}</p>
                    </div>
                    <Button variant="subtle" onClick={onClose} aria-label="Close"><X size={15} /></Button>
                </div>
                <div className="flex gap-1 px-4 pb-2" style={{ borderBottom: "1px solid var(--line)" }}>
                    {TABS.map((t) => (
                        <Button key={t.key} variant={t.key === tab ? "active" : "subtle"} onClick={() => onTab(t.key)}>
                            {t.label}
                        </Button>
                    ))}
                </div>
                <div className="min-h-0 flex-1 overflow-y-auto px-4 py-3">
                    {tab === "reliability" && <ReliabilityBody />}
                    {tab === "method" && <MethodBody />}
                    {tab === "calibration" && <CalibrationBody />}
                </div>
            </div>
        </div>
    );
}

/*
 * A labelled line of prose. KV truncates its value to one line, which is
 * right for "54.66 ha" and wrong for the paragraph explaining why dissolved
 * oxygen is refused — that paragraph IS the content, and clipping it to an
 * ellipsis removed the argument while keeping the heading.
 */
function Note({ k, v }) {
    if (!v) return null;
    return (
        <div className="mt-1.5">
            <div className="text-[10px] uppercase tracking-wide" style={{ color: "var(--text-mute)" }}>{k}</div>
            <p className="text-[10px] leading-relaxed" style={{ color: "var(--text-dim)" }}>{v}</p>
        </div>
    );
}

function useEndpoint(fn, deps = []) {
    const [data, setData] = useState(null);
    const [err, setErr] = useState("");
    useEffect(() => {
        let dead = false;
        fn().then((d) => { if (!dead) setData(d); })
            .catch((e) => { if (!dead) setErr(e?.message === OFFLINE ? "No processing node is online." : (e?.message || "failed")); });
        return () => { dead = true; };
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, deps);
    return [data, err];
}

/* ── reliability ────────────────────────────────────────────────── */

const STATUS = {
    retrievable: { tone: "ok", icon: CheckCircle2, label: "Measured directly",
                   blurb: "Read from surface reflectance against a published algorithm, with a stated accuracy." },
    derived: { tone: "info", icon: Ruler, label: "Calculated from a measurement",
               blurb: "Computed from a measured parameter above, using a published relationship. Reported with its parent so the chain is always visible." },
    proxy: { tone: "warn", icon: AlertTriangle, label: "Indicator",
             blurb: "A reliable indicator of the condition rather than a concentration. Used for ranking and alerting, which is what it is good at." },
    not_retrievable: { tone: "info", icon: FlaskConical, label: "Measured in the field, not from orbit",
                       blurb: "These have no optical signature at Sentinel-2's bands. The platform points to CPCB station data or a field meter for them, so that every number it does show is one the sensor genuinely supports." },
};

/* Capability first. The field-sampled parameters follow as scope, not as
 * an apology - they are the reason the rest can be trusted. */
const ORDER = ["retrievable", "derived", "proxy", "not_retrievable"];

function ReliabilityBody() {
    const [data, err] = useEndpoint(iwReliability);
    return (
        <>
            {err && <Empty>{err}</Empty>}
            {!data && !err && <div className="flex items-center gap-2 text-[12px]" style={{ color: "var(--text-dim)" }}><Spinner /> loading…</div>}
            {data && (
                <>
                    <p className="mb-3 rounded-[6px] px-3 py-2 text-[11px] leading-relaxed"
                       style={{ background: "var(--surface-2)", border: "1px solid var(--line)", color: "var(--text-dim)" }}>
                        {data.statement}
                    </p>
                    <div className="mb-3 flex flex-wrap gap-1.5">
                        {ORDER.map((s) => data.counts?.[s] != null && (
                            <Pill key={s} tone={STATUS[s].tone}>{data.counts[s]} {STATUS[s].label.toLowerCase()}</Pill>
                        ))}
                    </div>

                    {ORDER.map((status) => {
                        const rows = (data.parameters || []).filter((p) => p.status === status);
                        if (!rows.length) return null;
                        const S = STATUS[status];
                        return (
                            <section key={status} className="mb-4">
                                <div className="mb-1 flex items-center gap-1.5">
                                    <S.icon size={13} style={{ color: `var(--${S.tone === "danger" ? "critical" : S.tone === "warn" ? "alert" : S.tone === "ok" ? "ok" : "signal"})` }} />
                                    <span className="panel-title">{S.label}</span>
                                </div>
                                <p className="mb-2 text-[10px] leading-relaxed" style={{ color: "var(--text-mute)" }}>{S.blurb}</p>
                                {rows.map((p) => (
                                    <div key={p.parameter} className="mb-2 rounded-[6px] px-3 py-2"
                                         style={{ background: "var(--surface-2)", border: "1px solid var(--line)" }}>
                                        <div className="flex items-baseline justify-between gap-2">
                                            <span className="text-[12px] font-medium" style={{ color: "var(--text)" }}>{p.parameter}</span>
                                            {p.unit && <span className="mono text-[10px]" style={{ color: "var(--text-mute)" }}>{p.unit}</span>}
                                        </div>
                                        <p className="mt-1 text-[10px] leading-relaxed" style={{ color: "var(--text-dim)" }}>{p.basis}</p>
                                        <Note k="Accuracy" v={p.accuracy} />
                                        <Note k="Spatial limit" v={p.spatial_limit} />
                                        <Note k="Temporal limit" v={p.temporal_limit} />
                                        {p.caveats?.length > 0 && (
                                            <ul className="mt-1.5 list-disc space-y-1 pl-4 text-[10px] leading-relaxed" style={{ color: "var(--text-mute)" }}>
                                                {p.caveats.map((c, i) => <li key={i}>{c}</li>)}
                                            </ul>
                                        )}
                                        {p.fisheries_relevance && (
                                            <p className="mt-1.5 text-[10px] leading-relaxed" style={{ color: "var(--signal)" }}>
                                                {p.fisheries_relevance}
                                            </p>
                                        )}
                                    </div>
                                ))}
                            </section>
                        );
                    })}
                </>
            )}
        </>
    );
}

/* ── method & provenance ────────────────────────────────────────── */

function Citation({ c }) {
    return (
        <div className="mb-2 rounded-[6px] px-3 py-2" style={{ background: "var(--surface-2)", border: "1px solid var(--line)" }}>
            <div className="text-[12px] font-medium" style={{ color: "var(--text)" }}>{c.algorithm}</div>
            {c.equation && (
                <code className="mono mt-1 block rounded-[4px] px-2 py-1 text-[10px]"
                      style={{ background: "var(--ink)", color: "var(--signal)", border: "1px solid var(--line)" }}>
                    {c.equation}
                </code>
            )}
            <p className="mt-1.5 text-[10px] leading-relaxed" style={{ color: "var(--text-dim)" }}>{c.source}</p>
            {c.doi && <p className="mono mt-0.5 text-[10px]" style={{ color: "var(--text-mute)" }}>doi:{c.doi}</p>}
            <Note k="Fit" v={c.fit} />
            <Note k="Reported error" v={c.reported_error} />
            {c.calibration_range_mg_m3 && (
                <KV k="Calibration range" v={`${c.calibration_range_mg_m3[0]}–${c.calibration_range_mg_m3[1]} mg/m³`} mono />
            )}
            {c.mei_definition && <p className="mt-1 text-[10px] leading-relaxed" style={{ color: "var(--text-mute)" }}>{c.mei_definition}</p>}
            {c.range && <KV k="Range" v={String(c.range)} />}
            {c.caveat && (
                <p className="mt-1.5 text-[10px] leading-relaxed" style={{ color: "var(--alert)" }}>{c.caveat}</p>
            )}
        </div>
    );
}

function MethodBody() {
    const [data, err] = useEndpoint(iwCitations);
    return (
        <>
            {err && <Empty>{err}</Empty>}
            {!data && !err && <div className="flex items-center gap-2 text-[12px]" style={{ color: "var(--text-dim)" }}><Spinner /> loading…</div>}
            {data && (
                <>
                    <div className="panel-title mb-2">Retrieval</div>
                    {Object.entries(data.retrieval || {}).map(([k, c]) => <Citation key={k} c={c} />)}

                    <div className="panel-title mb-2 mt-4">Productivity & yield</div>
                    {Object.entries(data.productivity || {}).map(([k, c]) => <Citation key={k} c={c} />)}

                    {data.depth_note && (
                        <>
                            <div className="panel-title mb-2 mt-4">On mean depth</div>
                            <p className="rounded-[6px] px-3 py-2 text-[10px] leading-relaxed"
                               style={{ background: "var(--surface-2)", border: "1px solid var(--line)", color: "var(--text-dim)" }}>
                                {data.depth_note}
                            </p>
                        </>
                    )}

                    {data.interventions && (
                        <>
                            <div className="panel-title mb-2 mt-4">Interventions scored</div>
                            {Object.entries(data.interventions).map(([k, v]) => (
                                <div key={k} className="mb-2 rounded-[6px] px-3 py-2"
                                     style={{ background: "var(--surface-2)", border: "1px solid var(--line)" }}>
                                    <div className="text-[12px] font-medium" style={{ color: "var(--text)" }}>{v.label}</div>
                                    <p className="mt-1 text-[10px] leading-relaxed" style={{ color: "var(--text-dim)" }}>{v.description}</p>
                                </div>
                            ))}
                        </>
                    )}
                </>
            )}
        </>
    );
}

/* ── calibration workbench ──────────────────────────────────────── */

function CalibrationBody() {
    const [nonce, setNonce] = useState(0);
    const [data, err] = useEndpoint(iwCalibration, [nonce]);
    const [busy, setBusy] = useState(false);
    const [msg, setMsg] = useState("");

    const adopt = async (confirm) => {
        setBusy(true);
        setMsg("");
        try {
            await iwAdopt(confirm);
            setMsg("Adopted. Chlorophyll is now computed with the local coefficients.");
            setNonce((n) => n + 1);
        } catch (e) {
            setMsg(e?.message || "could not adopt the fit");
        } finally {
            setBusy(false);
        }
    };

    const fit = data?.fit;
    return (
        <>
            {err && <Empty>{err}</Empty>}
            {!data && !err && <div className="flex items-center gap-2 text-[12px]" style={{ color: "var(--text-dim)" }}><Spinner /> loading…</div>}
            {data && (
                <>
                    <div className="mb-3 rounded-[6px] px-3 py-2"
                         style={{ background: "var(--surface-2)", border: "1px solid var(--line)" }}>
                        <div className="panel-title mb-1">Active coefficients</div>
                        {data.active ? (
                            <>
                                <KV k="Source" v="local fit" />
                                <KV k="Coefficients" v={(data.active.coeffs || []).join(", ")} mono />
                                <KV k="Points" v={data.active.n_points} mono />
                                <KV k="Leave-one-out RMSE" v={data.active.rmse} mono />
                            </>
                        ) : (
                            <p className="text-[10px] leading-relaxed" style={{ color: "var(--text-dim)" }}>
                                Published — Mishra &amp; Mishra (2012): 212.61, 87.99, 13.55. No local fit has been adopted.
                            </p>
                        )}
                    </div>

                    <div className="panel-title mb-1">Matched pairs</div>
                    <p className="mb-2 text-[10px] leading-relaxed" style={{ color: "var(--text-mute)" }}>
                        A pair is a field chlorophyll measurement within a few days of a Sentinel-2 observation of
                        the same water body. Neither CPCB nor GPCB measures chlorophyll in Gujarat, so these have
                        to come from field work — which is exactly why the workbench exists and why it is empty.
                    </p>
                    {!data.pairs?.length && <Empty>No matched pairs yet. Record a field chlorophyll measurement against an observed date and it appears here.</Empty>}
                    {data.pairs?.length > 0 && (
                        <div className="mb-3">
                            {data.pairs.map((p, i) => (
                                <div key={i} className="flex items-center justify-between gap-2 py-1"
                                     style={{ borderBottom: "1px solid var(--line-soft)" }}>
                                    <span className="mono truncate text-[10px]" style={{ color: "var(--text-dim)" }}>
                                        {p.water_body_id} · {p.field_date}
                                    </span>
                                    <span className="mono text-[10px]" style={{ color: "var(--text)" }}>
                                        ndci {p.ndci} → field {p.chl_a_mg_m3}
                                    </span>
                                </div>
                            ))}
                        </div>
                    )}

                    {fit && (
                        <>
                            <div className="panel-title mb-1">Fit</div>
                            <div className="rounded-[6px] px-3 py-2" style={{ background: "var(--surface-2)", border: "1px solid var(--line)" }}>
                                <KV k="Status" v={fit.status} />
                                {fit.coeffs && <KV k="Coefficients" v={fit.coeffs.join(", ")} mono />}
                                {fit.n_points != null && <KV k="Points" v={fit.n_points} mono />}
                                {fit.leave_one_out_rmse != null && <KV k="Leave-one-out RMSE" v={fit.leave_one_out_rmse} mono />}
                                {fit.beats_published != null && (
                                    <KV k="Beats published" v={fit.beats_published ? "yes" : "no"} />
                                )}
                                {(fit.note || fit.recommendation) && (
                                    <p className="mt-1.5 text-[10px] leading-relaxed" style={{ color: "var(--text-mute)" }}>
                                        {fit.recommendation || fit.note}
                                    </p>
                                )}
                            </div>
                            {fit.status === "fitted" && (
                                <div className="mt-2 flex gap-2">
                                    <Button variant="primary" disabled={busy} onClick={() => adopt(false)}>
                                        {busy ? <Spinner size={12} /> : null} Adopt this fit
                                    </Button>
                                    {!fit.beats_published && (
                                        <Button variant="danger" disabled={busy} onClick={() => adopt(true)}>
                                            Adopt anyway
                                        </Button>
                                    )}
                                </div>
                            )}
                            {msg && <p className="mt-2 text-[10px] leading-relaxed" style={{ color: "var(--text-dim)" }}>{msg}</p>}
                        </>
                    )}
                </>
            )}
        </>
    );
}
