/*
 * The readout for one water body on one date.
 *
 * Two rules shape this panel, and both exist because an earlier version of
 * this work broke them.
 *
 * 1. A number is never shown without what qualifies it. Chlorophyll-a comes
 *    with its 1-sigma uncertainty and the share of the water that is beyond
 *    the calibration range; Secchi depth is labelled as derived from the
 *    chlorophyll retrieval rather than measured; the edaphic yield is
 *    suppressed outright when its own regression says it is out of range.
 *    Stripping those away would make the panel tidier and the platform
 *    dishonest.
 *
 * 2. Nothing here spends a Copernicus request without being asked. The
 *    stored history and, where one exists, the stored observation load
 *    immediately and cost nothing. A fresh retrieval is a button, because
 *    the free tier is shared with the rest of this platform.
 */
import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
    AlertTriangle, CheckCircle2, ChevronDown, ChevronRight, ExternalLink,
    FlaskConical, Image as ImageIcon, Info, MapPin, RefreshCw, X,
} from "lucide-react";
import {
    CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import { Button, Empty, KV, Pill, Spinner, inputCls } from "./ui";
import { registerTour, unregisterTour } from "../tour/tourBus";
import {
    GLOSSARY, OFFLINE, defaultWindow, iwDates, iwField, iwObserve, iwSeries,
    trophicColour, trophicMeaning, verdictTone,
} from "../lib/inlandWaterApi";

function Section({ title, sub, children, defaultOpen = true, tone, tour }) {
    const [open, setOpen] = useState(defaultOpen);
    /*
     * Register collapsed sections with the walkthrough so a step can open
     * the one it is about. Without this the tour spotlights a closed header
     * and narrates content nobody can see.
     */
    useEffect(() => {
        if (!tour) return;
        registerTour("iwSection:" + tour, { open: () => setOpen(true) });
        return () => unregisterTour("iwSection:" + tour);
    }, [tour]);
    return (
        <div data-tour={tour ? `iw-sec-${tour}` : undefined}
             style={{ borderBottom: "1px solid var(--line)" }}>
            <button onClick={() => setOpen((v) => !v)}
                    className="flex w-full items-center gap-2 px-3 py-2 text-left">
                {open ? <ChevronDown size={13} style={{ color: "var(--text-mute)" }} />
                      : <ChevronRight size={13} style={{ color: "var(--text-mute)" }} />}
                <span className="panel-title flex-1" style={tone ? { color: tone } : undefined}>{title}</span>
            </button>
            {open && (
                <div className="px-3 pb-3">
                    {sub && <p className="mb-2 text-[11px] leading-relaxed" style={{ color: "var(--text-mute)" }}>{sub}</p>}
                    {children}
                </div>
            )}
        </div>
    );
}

/* A measurement with everything that qualifies it, never without. */
function Measure({ label, value, unit, sigma, note, warning, extra, colour }) {
    if (value == null) return null;
    return (
        <div className="py-1.5" style={{ borderBottom: "1px solid var(--line-soft)" }}>
            <div className="flex items-baseline justify-between gap-2">
                <span className="text-[11px]" style={{ color: "var(--text-mute)" }}>{label}</span>
                <span className="mono text-[13px]" style={{ color: colour || "var(--text)" }}>
                    {value}
                    {sigma != null && <span style={{ color: "var(--text-mute)" }}> ± {sigma}</span>}
                    {unit && <span className="text-[10px]" style={{ color: "var(--text-mute)" }}> {unit}</span>}
                </span>
            </div>
            {extra && <div className="mono mt-0.5 text-[10px]" style={{ color: "var(--text-mute)" }}>{extra}</div>}
            {note && <p className="mt-1 text-[10px] leading-relaxed" style={{ color: "var(--text-mute)" }}>{note}</p>}
            {warning && (
                <p className="mt-1 text-[10px] leading-relaxed" style={{ color: "var(--alert)" }}>
                    {warning}
                </p>
            )}
        </div>
    );
}

/*
 * A measurement note.
 *
 * These were amber warning triangles, and a panel of them made a sound
 * measurement look like a list of problems. They are not problems: they are
 * the conditions under which the number was taken, which is what makes it
 * trustworthy rather than doubtful. So they read as information by default,
 * and only genuine failures get the alarm colour.
 */
function Note({ children, tone = "var(--text-dim)", icon: Icon = Info }) {
    if (!children) return null;
    const alarm = tone !== "var(--text-dim)";
    return (
        <div className="mb-2 flex gap-2 rounded-[6px] px-2 py-1.5 text-[10px] leading-relaxed"
             style={{
                 background: alarm ? `color-mix(in srgb, ${tone} 10%, transparent)` : "var(--surface-2)",
                 border: `1px solid ${alarm ? `color-mix(in srgb, ${tone} 30%, transparent)` : "var(--line)"}`,
                 color: alarm ? tone : "var(--text-dim)",
             }}>
            <Icon size={12} className="mt-[1px] shrink-0" />
            <span>{children}</span>
        </div>
    );
}

/* A short plain-English line under a technical heading. */
function Plain({ children }) {
    if (!children) return null;
    return (
        <p className="mb-2 text-[10px] leading-relaxed" style={{ color: "var(--text-mute)" }}>
            {children}
        </p>
    );
}

export default function InlandWaterReadout({ feature, district, onClose, onOverlay, onObserved }) {
    const props = feature.properties;
    const [series, setSeries] = useState([]);
    const [permanence, setPermanence] = useState(null);
    const [dates, setDates] = useState([]);
    const [date, setDate] = useState("");
    const [obs, setObs] = useState(null);
    const [busy, setBusy] = useState(false);
    const [err, setErr] = useState("");
    const [fieldOpen, setFieldOpen] = useState(false);

    /* Stored history first: local, instant, free. */
    useEffect(() => {
        let dead = false;
        iwSeries(props.id).then((d) => {
            if (dead) return;
            setSeries(d.series || []);
            setPermanence(d.permanence || null);
            /*
             * If this body already has a stored observation, show it at once
             * with overlay off. That path is served from SQLite and never
             * reaches Copernicus, so a reader gets the full readout for free
             * and the quota is only spent on genuinely new dates.
             */
            const last = [...(d.series || [])].reverse().find((r) => r.reportable);
            if (last) {
                setDate(last.date);
                iwObserve({ district, water_body_id: props.id, date: last.date, overlay: false })
                    .then((o) => { if (!dead) setObs(o); })
                    .catch(() => { /* the button is still there */ });
            }
        }).catch(() => { /* no history is a normal state */ });
        return () => { dead = true; };
    }, [props.id, district]);

    /* The catalogue search is a STAC query, not a processing request. */
    useEffect(() => {
        let dead = false;
        const { start, end } = defaultWindow(3);
        iwDates(district, props.id, start, end)
            .then((d) => {
                if (dead) return;
                setDates(d.dates || []);
                /*
                 * Functional update, not `if (!date)`. This effect closes
                 * over the date from its own render, so the plain check read
                 * a stale empty string and overwrote the stored date the
                 * history had just selected — leaving the picker claiming
                 * one date while the panel showed the reading for another.
                 */
                if (d.dates?.length) {
                    setDate((cur) => cur || d.dates[0].date || d.dates[0]);
                }
            })
            .catch(() => { /* reported by the retrieval attempt itself */ });
        return () => { dead = true; };
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [props.id, district]);

    const run = useCallback(async (withOverlay) => {
        if (!date) return;
        setBusy(true);
        setErr("");
        try {
            const o = await iwObserve({
                district, water_body_id: props.id, date,
                overlay: withOverlay, refresh: withOverlay,
            });
            setObs(o);
            if (withOverlay) onOverlay?.(o.overlay);
            onObserved?.();
            iwSeries(props.id).then((d) => {
                setSeries(d.series || []);
                setPermanence(d.permanence || null);
            }).catch(() => {});
        } catch (e) {
            setErr(e?.message === OFFLINE
                ? "No processing node is online."
                : (e?.message || "the retrieval failed"));
        } finally {
            setBusy(false);
        }
    }, [date, district, props.id, onOverlay, onObserved]);

    useEffect(() => {
        registerTour("iwReadout", {
            overlay: () => run(true),
            date: (d) => setDate(d),
            ready: () => !!obs,
        });
        return () => unregisterTour("iwReadout");
    }, [run, obs]);

    const chart = useMemo(
        () => series.filter((r) => r.chl_median != null)
            .map((r) => ({ date: r.date.slice(0, 7), chl: r.chl_median, tsi: r.tsi_median })),
        [series]);

    const m = obs?.measurements || {};
    const conf = obs?.confidence || {};
    const areas = obs?.areas || {};
    const prod = obs?.productivity || {};
    const chl = m.chlorophyll_a_mg_m3;

    return (
        <aside data-tour="iw-readout" className="absolute bottom-3 right-3 top-[60px] z-20 flex w-[400px] max-w-[92vw] flex-col overflow-hidden rounded-[8px]"
               style={{ background: "var(--surface)", border: "1px solid var(--line)", boxShadow: "var(--sh-lg)" }}>
            {/* header */}
            <div className="flex items-start gap-2 px-3 py-2" style={{ borderBottom: "1px solid var(--line)" }}>
                <div className="min-w-0 flex-1">
                    <div className="truncate text-[13px] font-medium" style={{ color: "var(--text)" }}>
                        {props.label || props.name || "Water body"}
                    </div>
                    <div className="mono text-[10px]" style={{ color: "var(--text-mute)" }}>
                        {props.kind_label || props.kind} · {(props.area_ha ?? 0).toFixed(2)} ha mapped
                        {props.locality && ` · ${props.locality} ${props.locality_km} km`}
                    </div>
                </div>
                <Button variant="subtle" onClick={onClose} aria-label="Close"><X size={14} /></Button>
            </div>

            {/* date + retrieval */}
            <div data-tour="iw-date" className="flex items-center gap-2 px-3 py-2" style={{ borderBottom: "1px solid var(--line)" }}>
                <select className={inputCls} value={date} onChange={(e) => setDate(e.target.value)}>
                    {/* The selected date is always offered, even when it
                        predates the catalogue window the picker searched —
                        otherwise a stored observation older than three
                        months would show a picker set to someone else. */}
                    {date && !dates.some((d) => (d.date || d) === date) && (
                        <option value={date}>{date} · stored</option>
                    )}
                    {dates.map((d) => {
                        const v = d.date || d;
                        return <option key={v} value={v}>{v}{d.cloud_pct != null ? ` · ${Math.round(d.cloud_pct)}% cloud` : ""}</option>;
                    })}
                </select>
                <Button variant="primary" disabled={busy || !date} onClick={() => run(true)} title="Fetch this date from Copernicus and draw the trophic overlay">
                    {busy ? <Spinner size={12} /> : <RefreshCw size={12} />} Retrieve
                </Button>
            </div>

            <div className="min-h-0 flex-1 overflow-y-auto">
                <SiteDetails props={props} />
                {err && <div className="px-3 py-2"><Note tone="var(--critical)" icon={AlertTriangle}>{err}</Note></div>}

                {!obs && !busy && (
                    <Empty>
                        Nothing stored for this water body yet. Pick a Sentinel-2 pass above and retrieve it —
                        that is one Copernicus request, and the result is kept.
                    </Empty>
                )}

                {obs && (
                    <>
                        {/* ── confidence, before any number ───────────── */}
                        <Section title="Measurement grade" defaultOpen tour="grade">
                            <div className="mb-2 flex flex-wrap items-center gap-1.5">
                                <Pill tone={verdictTone(conf.verdict)}>{conf.verdict || "—"}</Pill>
                                {obs.cached && <Pill tone="ok">on record</Pill>}
                                {conf.pixel_size_m && <Pill mono>{conf.pixel_size_m} m pixels</Pill>}
                            </div>
                            <Note>{conf.encroachment_warning}</Note>
                            <Note>{conf.shallow_warning}</Note>
                            <Note>{conf.floating_warning}</Note>
                            <Note>{conf.shadow_warning}</Note>
                            {conf.resolution_note && (
                                <p className="text-[10px] leading-relaxed" style={{ color: "var(--text-mute)" }}>{conf.resolution_note}</p>
                            )}
                            {!obs.reportable && (
                                <Note tone="var(--alert)" icon={AlertTriangle}>
                                    {obs.reason || "No open water on this date."}
                                </Note>
                            )}
                        </Section>

                        {obs.reportable && (
                            <>
                                {/* ── water extent ───────────────────── */}
                                <Section title="Water extent" defaultOpen tour="extent">
                                    <Plain>{GLOSSARY.water_extent}</Plain>
                                    <KV k="Readable water" v={`${areas.water_ha ?? "—"} ha`} mono />
                                    <KV k="Assessed (clean)" v={`${areas.assessed_ha ?? "—"} ha`} mono />
                                    <KV k="Of inventory area" v={areas.share_of_inventory != null
                                        ? `${Math.round(areas.share_of_inventory * 100)}%` : "—"} mono />
                                    {areas.floating_ha > 0 && <KV k="Floating mat" v={`${areas.floating_ha} ha`} mono />}
                                    {areas.dry_or_encroached_ha > 0 && <KV k="Dry / encroached" v={`${areas.dry_or_encroached_ha} ha`} mono />}
                                    <div className="mt-2">
                                        <Button variant="ghost" disabled={busy} onClick={() => run(true)}>
                                            <ImageIcon size={12} /> Draw trophic overlay on the map
                                        </Button>
                                    </div>
                                </Section>

                                {/* ── retrieved parameters ───────────── */}
                                <Section tour="measured" title="Measured from Sentinel-2"
                                         sub="Surface reflectance, 10–20 m, every 5 days. Each figure carries its own accuracy.">
                                    <Plain>{GLOSSARY.chlorophyll_a}</Plain>
                                    <Measure
                                        label="Chlorophyll-a (median)"
                                        value={chl?.median}
                                        sigma={chl?.uncertainty_1sigma}
                                        unit="mg/m³"
                                        colour={trophicColour(obs.dominant_trophic_class)}
                                        extra={chl ? `p10 ${chl.p10} · p90 ${chl.p90} · n ${chl.n} px` : null}
                                        warning={chl?.extrapolation?.share > 0.05
                                            ? `${Math.round(chl.extrapolation.share * 100)}% of the water is beyond the `
                                              + "1–60 mg/m³ calibration range of Mishra & Mishra (2012). The direction is "
                                              + "right; the magnitude is extrapolated."
                                            : null}
                                    />
                                    <Measure label="Turbidity (median)" value={m.turbidity_fnu?.median} unit="FNU"
                                             extra={m.turbidity_fnu ? `p90 ${m.turbidity_fnu.p90}` : null}
                                             note={GLOSSARY.turbidity} />
                                    <Measure label="Trophic state index" value={m.trophic_state_index?.median}
                                             note={`${GLOSSARY.tsi} Carlson (1977).`} />
                                    <Measure label="Secchi depth" value={m.secchi_depth_m?.median} unit="m"
                                             note={`${GLOSSARY.secchi} Calculated from the chlorophyll reading via Carlson (1977), so it tracks algal clarity; where silt controls clarity instead, read it alongside the turbidity above.`} />
                                    <Measure label="NDCI (median)" value={m.ndci?.median} note={GLOSSARY.ndci} />
                                </Section>

                                {/* ── trophic mix ────────────────────── */}
                                {obs.trophic_mix?.length > 0 && (
                                    <Section tour="mix" title="Trophic composition"
                                             sub="How much of the water sits in each productivity class, and what that means for fish.">
                                        <div className="mb-2 flex h-2.5 overflow-hidden rounded-[3px]">
                                            {obs.trophic_mix.map((t) => (
                                                <div key={t.id} style={{ width: `${t.share * 100}%`, background: t.color }}
                                                     title={`${t.name} — ${Math.round(t.share * 100)}%`} />
                                            ))}
                                        </div>
                                        {obs.trophic_mix.map((t) => (
                                            <div key={t.id} className="py-1" style={{ borderBottom: "1px solid var(--line-soft)" }}>
                                                <div className="flex items-center justify-between gap-2">
                                                    <span className="flex items-center gap-1.5 text-[11px]" style={{ color: "var(--text)" }}>
                                                        <span className="h-2 w-2 rounded-sm" style={{ background: t.color }} />
                                                        {t.name}
                                                    </span>
                                                    <span className="mono text-[11px]" style={{ color: "var(--text-dim)" }}>
                                                        {Math.round(t.share * 100)}% · {t.area_ha} ha
                                                    </span>
                                                </div>
                                                <p className="mt-0.5 text-[10px] leading-relaxed" style={{ color: "var(--text-mute)" }}>{t.fisheries}</p>
                                            </div>
                                        ))}
                                    </Section>
                                )}

                                {/* ── productivity, both routes ──────── */}
                                <Section tour="yield" title="Productivity & fish yield"
                                         sub="Two independent routes. Where both are available they are compared rather than averaged.">
                                    {prod.optical && (
                                        <>
                                            <div className="mb-1 text-[10px] uppercase tracking-wide" style={{ color: "var(--text-mute)" }}>
                                                Optical route — from chlorophyll
                                            </div>
                                            <Plain>{GLOSSARY.gpp}</Plain>
                                            <Measure label="Gross primary productivity" value={prod.optical.gpp_mg_c_m3_day}
                                                     unit="mg C/m³/day"
                                                     extra={`range ${prod.optical.gpp_low}–${prod.optical.gpp_high} · P^B_opt assumed ${prod.optical.assumed_p_b_opt}`}
                                                     note={prod.optical.note} />
                                        </>
                                    )}
                                    {prod.edaphic ? (
                                        <>
                                            <div className="mb-1 mt-2 text-[10px] uppercase tracking-wide" style={{ color: "var(--text-mute)" }}>
                                                Edaphic route — from field conductivity
                                            </div>
                                            {!prod.edaphic.credible && (
                                                <Note tone="var(--alert)" icon={AlertTriangle}>
                                                    {prod.edaphic.warnings?.join(" ")
                                                        || "The morpho-edaphic regression is outside its credible range here, so no yield is reported from it."}
                                                </Note>
                                            )}
                                            {prod.edaphic.credible && (
                                                <>
                                                    <Plain>{GLOSSARY.yield_potential}</Plain>
                                                    <Measure label="Yield potential (Indian)" value={prod.edaphic.yield_indian_kg_ha_yr}
                                                             unit="kg/ha/yr" note={prod.edaphic.preferred_note} />
                                                    <Measure label="Yield potential (Marshall)" value={prod.edaphic.yield_african_kg_ha_yr}
                                                             unit="kg/ha/yr" note={prod.edaphic.spread_note} />
                                                    <KV k="MEI" v={prod.edaphic.mei} mono />
                                                    <Plain>{GLOSSARY.mei}</Plain>
                                                    <KV k="Mean depth" v={`${prod.edaphic.mean_depth_m} m (${prod.edaphic.depth_source})`} mono />
                                                </>
                                            )}
                                            {prod.stocking && (
                                                <Measure label="Stocking density" value={prod.stocking.fingerlings_per_ha}
                                                         unit="fingerlings/ha" note={prod.stocking.note} />
                                            )}
                                        </>
                                    ) : (
                                        <p className="mt-2 text-[10px] leading-relaxed" style={{ color: "var(--text-mute)" }}>
                                            {prod.edaphic_missing}
                                        </p>
                                    )}
                                    {prod.cross_check && (
                                        <div className="mt-2 rounded-[6px] px-2 py-1.5"
                                             style={{ background: "var(--surface-2)", border: "1px solid var(--line)" }}>
                                            <div className="mb-1 flex items-center gap-1.5">
                                                {prod.cross_check.status === "agree"
                                                    ? <CheckCircle2 size={12} style={{ color: "var(--ok)" }} />
                                                    : <AlertTriangle size={12} style={{ color: "var(--alert)" }} />}
                                                <span className="text-[11px] font-medium" style={{ color: "var(--text)" }}>
                                                    Cross-check: {prod.cross_check.status.replace(/_/g, " ")}
                                                </span>
                                            </div>
                                            <p className="text-[10px] leading-relaxed" style={{ color: "var(--text-dim)" }}>
                                                {prod.cross_check.note}
                                            </p>
                                        </div>
                                    )}
                                </Section>

                                {/* ── risk, in words only ────────────── */}
                                {obs.risk && (
                                    <Section tour="risk" title="Oxygen-crash risk"
                                             tone={obs.risk.oxygen_crash_risk === "high" ? "var(--critical)"
                                                 : obs.risk.oxygen_crash_risk === "moderate" ? "var(--alert)" : undefined}>
                                        <div className="mb-2">
                                            <Pill tone={obs.risk.oxygen_crash_risk === "high" ? "danger"
                                                : obs.risk.oxygen_crash_risk === "moderate" ? "warn" : "ok"}>
                                                {obs.risk.oxygen_crash_risk}
                                            </Pill>
                                        </div>
                                        {obs.risk.factors?.length > 0 && (
                                            <ul className="mb-2 list-disc space-y-1 pl-4 text-[10px] leading-relaxed" style={{ color: "var(--text-dim)" }}>
                                                {obs.risk.factors.map((f, i) => <li key={i}>{f}</li>)}
                                            </ul>
                                        )}
                                        <p className="text-[10px] leading-relaxed" style={{ color: "var(--text-mute)" }}>
                                            {obs.risk.statement}
                                        </p>
                                    </Section>
                                )}
                            </>
                        )}

                        {/* ── calibration provenance ─────────────────── */}
                        {obs.calibration && (
                            <Section title="Which coefficients produced this" defaultOpen={false}>
                                <KV k="Source" v={obs.calibration.active ? "local fit" : "published"} />
                                <KV k="Coefficients" v={(obs.calibration.coeffs || []).join(", ")} mono />
                                <p className="mt-1 text-[10px] leading-relaxed" style={{ color: "var(--text-mute)" }}>
                                    {obs.calibration.note}
                                </p>
                            </Section>
                        )}
                    </>
                )}

                {/* ── history, which is a measurement in itself ───── */}
                <Section title="Observed history" defaultOpen={!!series.length} tour="history">
                    {!series.length && <Empty>No dates observed yet.</Empty>}
                    {series.length > 0 && (
                        <>
                            {/* minWidth 0 because the panel is laid out after the
                                chart mounts; without it Recharts measures -1 and
                                warns on every open. */}
                            {chart.length > 1 && (
                                <div style={{ height: 120, minWidth: 0 }} className="mb-2">
                                    <ResponsiveContainer width="100%" height={120} minWidth={0}>
                                        <LineChart data={chart} margin={{ top: 4, right: 4, left: -24, bottom: 0 }}>
                                            <CartesianGrid stroke="var(--line-soft)" vertical={false} />
                                            <XAxis dataKey="date" tick={{ fill: "var(--text-mute)", fontSize: 9 }}
                                                   axisLine={{ stroke: "var(--line)" }} tickLine={false} />
                                            <YAxis tick={{ fill: "var(--text-mute)", fontSize: 9 }}
                                                   axisLine={false} tickLine={false} />
                                            <Tooltip contentStyle={{ background: "var(--surface-2)", border: "1px solid var(--line)",
                                                                     borderRadius: 6, fontSize: 11 }}
                                                     labelStyle={{ color: "var(--text-dim)" }} />
                                            <Line type="monotone" dataKey="chl" name="chl-a mg/m³"
                                                  stroke="var(--signal)" strokeWidth={1.6} dot={{ r: 2 }} />
                                        </LineChart>
                                    </ResponsiveContainer>
                                </div>
                            )}
                            {permanence && (
                                <>
                                    <Plain>{GLOSSARY.permanence}</Plain>
                                    <KV k="Dates observed" v={permanence.observations} mono />
                                    <KV k="Dry on" v={`${permanence.dry_dates ?? 0} of ${permanence.observations}`} mono />
                                    <p className="mt-1 text-[10px] leading-relaxed" style={{ color: "var(--text-mute)" }}>
                                        {permanence.note}
                                    </p>
                                </>
                            )}
                            <div className="mt-2 max-h-[150px] overflow-y-auto">
                                {[...series].reverse().map((r) => (
                                    <button key={r.date} onClick={() => setDate(r.date)}
                                            className="flex w-full items-center justify-between gap-2 py-1 text-left"
                                            style={{ borderBottom: "1px solid var(--line-soft)" }}>
                                        <span className="mono text-[10px]" style={{ color: "var(--text-dim)" }}>{r.date}</span>
                                        <span className="mono text-[10px]"
                                              style={{ color: r.reportable ? trophicColour(r.trophic_class) : "var(--text-mute)" }}>
                                            {r.reportable && r.water_ha ? `${r.water_ha} ha · chl ${r.chl_median ?? "—"}` : "dry / unreadable"}
                                        </span>
                                    </button>
                                ))}
                            </div>
                        </>
                    )}
                </Section>

                {/* ── field entry: the one thing imagery cannot supply ─ */}
                <Section tour="field" title="Field measurement" defaultOpen={false}
                         sub="Conductivity unlocks the independent edaphic yield route for this water body. CPCB's NWMP measures it; nobody measures chlorophyll here, which is why field chlorophyll is the single most valuable thing to enter.">
                    <FieldForm waterBodyId={props.id} onSaved={() => { setFieldOpen(false); run(false); }} />
                </Section>
            </div>
        </aside>
    );
}

/* ── site details ───────────────────────────────────────────────── */

/*
 * What this water body IS, before anything measured about it.
 *
 * OpenStreetMap names only about 4% of the water bodies in these districts,
 * so a list built on its `name` tag reads "unnamed water body" a thousand
 * times over and a planner cannot tell one row from the next. The inventory
 * therefore derives a label from the nearest settlement - "Tank near
 * Sanand" - which is how these tanks are referred to on the ground anyway.
 * Here that is spelled out in full: the derived label, the settlement it
 * came from and how far, the official name where one exists, and a link to
 * the source record so any of it can be checked.
 */
function SiteDetails({ props }) {
    const [lon, lat] = props.centroid || [];
    const tags = props.tags || {};
    return (
        <Section title="Site details" defaultOpen tour="site">
            <KV k="Shown as" v={props.label || props.name} />
            {props.label_derived ? (
                <>
                    <KV k="Official name" v="not recorded in OpenStreetMap" />
                    <KV k="Named here after" v={props.locality
                        ? `${props.locality}, ${props.locality_km} km away`
                        : "its coordinates"} />
                </>
            ) : (
                <KV k="Official name" v={props.name} />
            )}
            <KV k="Type" v={props.kind_label || props.kind} />
            <KV k="Category" v={props.category === "standing" ? "standing water" : props.category} />
            <KV k="Mapped area" v={`${(props.area_ha ?? 0).toFixed(2)} ha`} mono />
            {lat != null && (
                <KV k="Centre" v={`${lat.toFixed(5)}°N, ${lon.toFixed(5)}°E`} mono />
            )}
            <KV k="Satellite grade" v={props.assessable
                ? "full accuracy (≥ 1 ha)" : "screening only (< 1 ha)"} />
            <KV k="Record" v={`${props.osm_type} ${props.osm_id}`} mono />

            {Object.keys(tags).length > 0 && (
                <div className="mt-2">
                    <div className="text-[10px] uppercase tracking-wide" style={{ color: "var(--text-mute)" }}>
                        Source attributes
                    </div>
                    {Object.entries(tags).map(([k, v]) => <KV key={k} k={k} v={String(v)} mono />)}
                </div>
            )}

            <div className="mt-2 flex items-center gap-3">
                {props.osm_url && (
                    <a href={props.osm_url} target="_blank" rel="noreferrer"
                       className="inline-flex items-center gap-1 text-[10px]"
                       style={{ color: "var(--signal)" }}>
                        <ExternalLink size={11} /> source record
                    </a>
                )}
                {lat != null && (
                    <a href={`https://www.google.com/maps/search/?api=1&query=${lat},${lon}`}
                       target="_blank" rel="noreferrer"
                       className="inline-flex items-center gap-1 text-[10px]"
                       style={{ color: "var(--signal)" }}>
                        <MapPin size={11} /> open in maps
                    </a>
                )}
            </div>
            <p className="mt-2 text-[10px] leading-relaxed" style={{ color: "var(--text-mute)" }}>
                Geometry and attributes: OpenStreetMap contributors, ODbL.
            </p>
        </Section>
    );
}

/* ── field entry form ───────────────────────────────────────────── */

/*
 * Declared at module scope, not inside FieldForm. Defined inside, it is a
 * new component type on every render, so React unmounts and remounts the
 * input instead of updating it — which threw away focus after every single
 * keystroke and made the form impossible to type into.
 */
function Field({ label, value, onChange, placeholder }) {
    return (
        <label className="block">
            <span className="mb-0.5 block text-[10px]" style={{ color: "var(--text-mute)" }}>{label}</span>
            <input className={inputCls} value={value} onChange={onChange}
                   placeholder={placeholder} inputMode="decimal" />
        </label>
    );
}

function FieldForm({ waterBodyId, onSaved }) {
    const [v, setV] = useState({
        date: new Date().toISOString().slice(0, 10), source: "",
        chl_a_mg_m3: "", secchi_m: "", turbidity_fnu: "",
        conductivity_us_cm: "", mean_depth_m: "", notes: "",
    });
    const [state, setState] = useState("");       // "" | saving | saved | error
    const [msg, setMsg] = useState("");

    const set = (k) => (e) => setV((p) => ({ ...p, [k]: e.target.value }));

    const submit = async () => {
        setState("saving");
        setMsg("");
        try {
            const num = (x) => (x === "" || x == null ? null : Number(x));
            const r = await iwField({
                water_body_id: waterBodyId,
                date: v.date,
                source: v.source || null,
                chl_a_mg_m3: num(v.chl_a_mg_m3),
                secchi_m: num(v.secchi_m),
                turbidity_fnu: num(v.turbidity_fnu),
                conductivity_us_cm: num(v.conductivity_us_cm),
                mean_depth_m: num(v.mean_depth_m),
                notes: v.notes || null,
            });
            setState("saved");
            setMsg(r.note || "Stored.");
            onSaved?.();
        } catch (e) {
            setState("error");
            setMsg(e?.message === OFFLINE ? "No processing node is online." : (e?.message || "could not store it"));
        }
    };

    return (
        <div className="space-y-2">
            <div className="grid grid-cols-2 gap-2">
                <label className="block">
                    <span className="mb-0.5 block text-[10px]" style={{ color: "var(--text-mute)" }}>Date</span>
                    <input type="date" className={inputCls} value={v.date} onChange={set("date")} />
                </label>
                <label className="block">
                    <span className="mb-0.5 block text-[10px]" style={{ color: "var(--text-mute)" }}>Source</span>
                    <input className={inputCls} value={v.source} onChange={set("source")} placeholder="CPCB NWMP / meter" />
                </label>
                <Field label="Conductivity µS/cm" value={v.conductivity_us_cm} onChange={set("conductivity_us_cm")} placeholder="e.g. 480" />
                <Field label="Mean depth m" value={v.mean_depth_m} onChange={set("mean_depth_m")} placeholder="e.g. 2.1" />
                <Field label="Chlorophyll-a mg/m³" value={v.chl_a_mg_m3} onChange={set("chl_a_mg_m3")} placeholder="rare — enter if you have it" />
                <Field label="Secchi m" value={v.secchi_m} onChange={set("secchi_m")} placeholder="e.g. 0.4" />
            </div>
            <Button variant="primary" disabled={state === "saving"} onClick={submit}>
                {state === "saving" ? <Spinner size={12} /> : <FlaskConical size={12} />} Record measurement
            </Button>
            {msg && (
                <p className="text-[10px] leading-relaxed"
                   style={{ color: state === "error" ? "var(--critical)" : "var(--ok)" }}>{msg}</p>
            )}
        </div>
    );
}
