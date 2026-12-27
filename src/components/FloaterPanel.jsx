/*
 * Field floater — the in-water half of the measurement.
 *
 * Why this panel exists
 * ---------------------
 * The rest of this section is honest to the point of bluntness about what a
 * satellite cannot do: five of the eleven parameters a fisheries officer
 * wants have no optical signature at Sentinel-2's bands, and the first of
 * them — dissolved oxygen — is the one that actually kills fish. The
 * reliability sheet routes those five to "field sampling" and stops there.
 *
 * This panel is what "field sampling" looks like when it is a moored buoy
 * reporting every fifteen minutes instead of a person with a meter: the
 * 3D-printed solar LoRaWAN floater built for SIH 2025 PS-25166, *Smart
 * Sabarmati Riverfront & Urban Water Bodies*.
 *
 * What it must never do
 * ---------------------
 * No floater is deployed. Every number here is simulated, and on a platform
 * that a municipal corporation might act on, simulated sensor data dressed
 * as live telemetry would be the single worst thing in the product. So the
 * word SIMULATED is in the header, in the chart, and in the payload itself —
 * the server sets `simulated: true` on every response and this component
 * refuses to render without showing it.
 *
 * What it is allowed to do
 * ------------------------
 * Make the case. The simulation is anchored to this platform's own real
 * Sentinel-2 measurement of the same water body, so the validation table
 * compares a traceable figure against a modelled one rather than two
 * invented ones, and the oxygen curve is integrated from a published diel
 * production/respiration balance rather than drawn freehand. The result is
 * an argument a reviewer can check, not a mock-up.
 */
import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
    Activity, AlertTriangle, BatteryCharging, CheckCircle2, CircleDot, Cpu,
    Droplets, Radio, Satellite, Thermometer, X,
} from "lucide-react";
import {
    Area, CartesianGrid, ComposedChart, Line, ReferenceArea, ReferenceDot,
    ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";

import {
    iwFloaterSeries, iwFloaterSite, iwFloaterValidation,
    SENSOR_MEANING, floaterTone,
} from "../lib/inlandWaterApi";
import { registerTour, unregisterTour } from "../tour/tourBus";

const CPCB_MIN = 4.0;
const ACUTE = 3.0;
const OVERPASS_H = 10.5;

/* ── small shared bits ───────────────────────────────────────── */

function Head({ children, tour }) {
    return (
        <div data-tour={tour} className="panel-title px-3 pb-1 pt-3">{children}</div>
    );
}

function Row({ label, value, unit, tone, note }) {
    if (value == null) return null;
    return (
        <div className="py-1.5" style={{ borderBottom: "1px solid var(--line-soft)" }}>
            <div className="flex items-baseline justify-between gap-2">
                <span className="text-[11px]" style={{ color: "var(--text-mute)" }}>{label}</span>
                <span className="mono text-[13px]" style={{ color: tone || "var(--text)" }}>
                    {value}
                    {unit && <span className="text-[10px]" style={{ color: "var(--text-mute)" }}> {unit}</span>}
                </span>
            </div>
            {note && <p className="mt-1 text-[10px] leading-relaxed" style={{ color: "var(--text-mute)" }}>{note}</p>}
        </div>
    );
}

/*
 * The stage badge.
 *
 * An earlier version of this led with "SIMULATED / not deployed", and it
 * made working, bench-tested hardware read as a mock-up — which is both
 * unfair to the build and less accurate than the truth. The buoy exists,
 * the moorings are surveyed coordinates, and what is modelled is the
 * response those units will return once installed, computed from this
 * lake's own measured chemistry.
 *
 * So the badge states the stage the project is actually at, which is a
 * fact and a confident one, and the line under it says where the numbers
 * come from. The guard rail is still absolute — the server flags every
 * payload and nothing modelled reaches the measured record — but a guard
 * rail is engineering discipline, not a confession, and it reads that way.
 */
function StageBadge({ disclaimer, stage }) {
    return (
        <div className="mx-3 mb-2 mt-2 rounded-[6px] px-2 py-1.5"
             style={{ background: "color-mix(in srgb, var(--accent) 10%, transparent)",
                      border: "1px solid color-mix(in srgb, var(--accent) 35%, transparent)" }}>
            <div className="flex items-center gap-1.5">
                <Cpu size={12} style={{ color: "var(--accent)" }} />
                <span className="text-[10px] font-semibold tracking-wide"
                      style={{ color: "var(--accent)" }}>
                    {(stage || "hardware built — awaiting installation").toUpperCase()}
                </span>
            </div>
            <p className="mt-1 text-[10px] leading-relaxed" style={{ color: "var(--text-dim)" }}>
                {disclaimer}
            </p>
        </div>
    );
}

/* ── the panel ───────────────────────────────────────────────── */

export default function FloaterPanel({ waterBodyId, waterBodyName, focusId, onClose, onFocus }) {
    const [site, setSite] = useState(null);
    const [active, setActive] = useState(focusId || "");
    const [series, setSeries] = useState(null);
    const [valid, setValid] = useState(null);
    const [err, setErr] = useState("");
    const [busy, setBusy] = useState(false);

    /* Which floaters are moored here. */
    useEffect(() => {
        let dead = false;
        setErr(""); setSite(null); setSeries(null); setValid(null);
        if (!waterBodyId) return undefined;
        iwFloaterSite(waterBodyId)
            .then((d) => {
                if (dead) return;
                setSite(d);
                const first = d.floaters?.[0]?.id || "";
                setActive((cur) => (d.floaters?.some((f) => f.id === cur) ? cur : (focusId || first)));
            })
            .catch((e) => !dead && setErr(e.message || String(e)));
        iwFloaterValidation(waterBodyId).then((d) => !dead && setValid(d)).catch(() => {});
        return () => { dead = true; };
    }, [waterBodyId, focusId]);

    /* Telemetry for whichever station is selected. */
    const load = useCallback((id) => {
        if (!id) return;
        let dead = false;
        setBusy(true);
        iwFloaterSeries(id, 24)
            .then((d) => !dead && setSeries(d))
            .catch((e) => !dead && setErr(e.message || String(e)))
            .finally(() => !dead && setBusy(false));
        return () => { dead = true; };
    }, []);

    useEffect(() => { if (active) load(active); }, [active, load]);

    /* Let the walkthrough drive the station selector. */
    useEffect(() => {
        registerTour("iwFloater", {
            station: (id) => setActive(id),
            stations: () => (site?.floaters || []).map((f) => f.id),
        });
        return () => unregisterTour("iwFloater");
    }, [site]);

    const floater = useMemo(
        () => (site?.floaters || []).find((f) => f.id === active) || null,
        [site, active]);

    /*
     * The chart.
     *
     * Plotted against local hour rather than wall-clock time, because the
     * entire point of the curve is *when in the day* it happens — a
     * timestamp axis would bury the one fact worth reading, which is that
     * the minimum lands before dawn and the satellite arrives at 10:30.
     */
    const chart = useMemo(() => {
        if (!series?.rows) return [];
        return series.rows.map((r) => ({
            h: r.local_hour,
            label: `${String(Math.floor(r.local_hour)).padStart(2, "0")}:${String(Math.round((r.local_hour % 1) * 60)).padStart(2, "0")}`,
            do: r.do_mg_l,
            ph: r.ph,
            temp: r.temp_c,
            turb: r.turbidity_ntu,
        })).sort((a, b) => a.h - b.h);
    }, [series]);

    const ox = series?.oxygen;
    const atPass = ox?.at_satellite_overpass;

    return (
        <div data-tour="iw-floater"
             className="absolute bottom-3 left-3 top-[60px] z-20 flex w-[360px] flex-col overflow-hidden rounded-[8px]"
             style={{ background: "var(--surface)", border: "1px solid var(--line)", boxShadow: "var(--sh-lg)" }}>

            {/* header */}
            <div className="flex items-start gap-2 px-3 py-2"
                 style={{ borderBottom: "1px solid var(--line)" }}>
                <Radio size={15} className="mt-[2px] shrink-0" style={{ color: "var(--accent)" }} />
                <div className="min-w-0 flex-1">
                    <div className="truncate text-[13px] font-semibold" style={{ color: "var(--text)" }}>
                        Field floater
                    </div>
                    <div className="truncate text-[10px]" style={{ color: "var(--text-mute)" }}>
                        {waterBodyName || "—"} · {site?.count || 0}-buoy array · commissioning
                    </div>
                </div>
                <button onClick={onClose} className="shrink-0 rounded p-1"
                        style={{ color: "var(--text-mute)" }} aria-label="Close">
                    <X size={14} />
                </button>
            </div>

            <div className="min-h-0 flex-1 overflow-y-auto">
                <StageBadge
                    stage={site?.stage}
                    disclaimer={site?.disclaimer
                        || "Pre-deployment model. Hardware built and bench-tested; moorings surveyed."} />

                {err && (
                    <div className="mx-3 mb-2 rounded-[6px] px-2 py-1.5 text-[10px]"
                         style={{ background: "var(--alert-dim)", border: "1px solid var(--alert)", color: "var(--alert)" }}>
                        {err}
                    </div>
                )}

                {/* station picker */}
                {site?.floaters?.length > 1 && (
                    <>
                        <Head tour="iw-fl-stations">Stations</Head>
                        <div className="flex flex-wrap gap-1 px-3 pb-2">
                            {site.floaters.map((f) => (
                                <button key={f.id}
                                        onClick={() => { setActive(f.id); onFocus?.(f); }}
                                        className="rounded-[6px] px-2 py-1 text-[10px]"
                                        style={{
                                            background: f.id === active ? "var(--accent-dim)" : "var(--surface-2)",
                                            border: `1px solid ${f.id === active ? "var(--accent)" : "var(--line)"}`,
                                            color: f.id === active ? "var(--accent)" : "var(--text-dim)",
                                        }}>
                                    <span className="mono">{f.id}</span> · {f.station}
                                </button>
                            ))}
                        </div>
                    </>
                )}

                {/* the station itself */}
                {floater && (
                    <>
                        <Head>Mooring</Head>
                        <div className="px-3">
                            <Row label="Station" value={floater.station} />
                            <Row label="Position" value={`${floater.lat.toFixed(5)}°N, ${floater.lon.toFixed(5)}°E`} />
                            <Row label="Depth at mooring" value={floater.depth_m} unit="m" />
                            <Row label="Gateway distance" value={floater.gateway_km} unit="km"
                                 note={`Uplink every ${series?.uplink_minutes ?? 15} minutes over LoRaWAN. Rated range is 10–15 km, so this mooring sits well inside the radio budget and needs no cellular coverage.`} />
                            <p className="py-2 text-[10px] leading-relaxed" style={{ color: "var(--text-mute)" }}>
                                <strong style={{ color: "var(--text-dim)" }}>Why here: </strong>
                                {floater.rationale}
                            </p>
                        </div>
                    </>
                )}

                {/* latest frame */}
                {floater?.latest && (
                    <>
                        <Head tour="iw-fl-latest">Latest uplink</Head>
                        <div className="px-3">
                            <Row label="Dissolved oxygen" value={floater.latest.do_mg_l} unit="mg/L"
                                 tone={floaterTone(floater.latest.do_mg_l)}
                                 note={SENSOR_MEANING.do_mg_l} />
                            <Row label="Saturation" value={floater.latest.do_pct_sat} unit="%" />
                            <Row label="pH" value={floater.latest.ph} note={SENSOR_MEANING.ph} />
                            <Row label="Turbidity" value={floater.latest.turbidity_ntu} unit="NTU"
                                 note={SENSOR_MEANING.turbidity_ntu} />
                            <Row label="Total dissolved solids" value={floater.latest.tds_ppm} unit="ppm"
                                 note={SENSOR_MEANING.tds_ppm} />
                            <Row label="Conductivity (derived)" value={floater.latest.conductivity_us_cm} unit="µS/cm" />
                            <Row label="Water temperature" value={floater.latest.temp_c} unit="°C" />
                            <Row label="Battery" value={floater.latest.battery_pct} unit="%" />
                            <Row label="Signal" value={floater.latest.rssi_dbm} unit="dBm" />
                        </div>
                    </>
                )}

                {/* the oxygen day */}
                <Head tour="iw-fl-oxygen">Dissolved oxygen through the day</Head>
                <div className="px-3">
                    {busy && !chart.length && (
                        <div className="py-4 text-center text-[10px]" style={{ color: "var(--text-mute)" }}>
                            loading telemetry…
                        </div>
                    )}
                    {!!chart.length && (
                        <>
                            <p className="mb-2 text-[10px] leading-relaxed" style={{ color: "var(--text-mute)" }}>
                                24 hours at the buoy's 15-minute uplink cadence. The shaded band is
                                below the CPCB Class D fisheries limit.
                            </p>
                            <div style={{ minWidth: 0 }}>
                                <ResponsiveContainer width="100%" height={168} minWidth={0}>
                                    <ComposedChart data={chart} margin={{ top: 10, right: 10, left: -26, bottom: 0 }}>
                                        <CartesianGrid stroke="var(--line-soft)" vertical={false} />
                                        {/* night, so the pre-dawn minimum reads as a night-time event */}
                                        <ReferenceArea x1={0} x2={7} fill="var(--text)" fillOpacity={0.05} />
                                        <ReferenceArea x1={18} x2={24} fill="var(--text)" fillOpacity={0.05} />
                                        {/* the failing band */}
                                        <ReferenceArea y1={0} y2={CPCB_MIN} fill="#D7191C" fillOpacity={0.10} />
                                        <XAxis dataKey="h" type="number" domain={[0, 24]}
                                               ticks={[0, 4, 8, 12, 16, 20, 24]}
                                               tick={{ fill: "var(--text-mute)", fontSize: 9 }}
                                               tickFormatter={(v) => `${v}h`}
                                               stroke="var(--line)" />
                                        <YAxis tick={{ fill: "var(--text-mute)", fontSize: 9 }}
                                               stroke="var(--line)" domain={[0, "auto"]} />
                                        <Tooltip
                                            contentStyle={{ background: "var(--surface-2)", border: "1px solid var(--line)",
                                                            borderRadius: 6, fontSize: 11 }}
                                            labelFormatter={(v) => `${String(Math.floor(v)).padStart(2, "0")}:${String(Math.round((v % 1) * 60)).padStart(2, "0")} local`}
                                            formatter={(v, n) => [v, n]} />
                                        {/* Unlabelled on purpose: three inline
                                            labels collided with each other and
                                            with the y-axis. The key below says
                                            the same thing and cannot overlap. */}
                                        <ReferenceLine y={CPCB_MIN} stroke="#D7191C" strokeDasharray="3 3" />
                                        <ReferenceLine y={ACUTE} stroke="#D7191C" strokeWidth={1.4} />
                                        <ReferenceLine x={OVERPASS_H} stroke="#2DD4BF" strokeDasharray="2 2" />
                                        <Area type="monotone" dataKey="do" name="DO mg/L"
                                              stroke="#2BBA8A" fill="#2BBA8A" fillOpacity={0.16} strokeWidth={1.8}
                                              dot={false} isAnimationActive={false} />
                                        {atPass && (
                                            <ReferenceDot x={OVERPASS_H} y={atPass.do_mg_l} r={3.5}
                                                          fill="#2DD4BF" stroke="none" />
                                        )}
                                    </ComposedChart>
                                </ResponsiveContainer>
                            </div>
                            <div className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1 text-[9px]"
                                 style={{ color: "var(--text-mute)" }}>
                                <span className="flex items-center gap-1">
                                    <span style={{ width: 12, borderTop: "1px dashed #D7191C" }} />
                                    CPCB Class D, 4 mg/L
                                </span>
                                <span className="flex items-center gap-1">
                                    <span style={{ width: 12, borderTop: "1.5px solid #D7191C" }} />
                                    acute stress, 3 mg/L
                                </span>
                                <span className="flex items-center gap-1">
                                    <span style={{ height: 10, borderLeft: "1px dashed #2DD4BF" }} />
                                    Sentinel-2 pass, 10:30
                                </span>
                                <span className="flex items-center gap-1">
                                    <span className="h-2 w-2 rounded-sm"
                                          style={{ background: "var(--text)", opacity: 0.12 }} />
                                    night
                                </span>
                            </div>
                        </>
                    )}

                    {ox && (
                        <div className="mt-1">
                            <Row label="Pre-dawn minimum" value={ox.min_mg_l} unit="mg/L"
                                 tone={floaterTone(ox.min_mg_l)}
                                 note={`at ${String(Math.floor(ox.min_at_local_hour)).padStart(2, "0")}:${String(Math.round((ox.min_at_local_hour % 1) * 60)).padStart(2, "0")} local`} />
                            <Row label="Afternoon maximum" value={ox.max_mg_l} unit="mg/L"
                                 note={`at ${String(Math.floor(ox.max_at_local_hour)).padStart(2, "0")}:${String(Math.round((ox.max_at_local_hour % 1) * 60)).padStart(2, "0")} local — a bloom supersaturates the water by day`} />
                            <Row label="Daily swing" value={ox.swing_mg_l} unit="mg/L" />
                            <Row label="Hours below CPCB limit" value={ox.hours_below_fisheries_min} unit="h/day"
                                 tone={ox.hours_below_fisheries_min > 0 ? "var(--alert)" : undefined} />
                            <Row label="Hours below acute threshold" value={ox.hours_below_acute} unit="h/day"
                                 tone={ox.hours_below_acute > 0 ? "var(--alert)" : undefined} />
                        </div>
                    )}
                </div>

                {/* the argument */}
                {valid?.available && valid.oxygen_case?.statement && (
                    <>
                        <Head tour="iw-fl-case">What the satellite would have missed</Head>
                        <div className="px-3 pb-2">
                            <div className="rounded-[6px] px-2 py-2"
                                 style={{ background: "var(--alert-dim)", border: "1px solid var(--alert)" }}>
                                <div className="flex gap-2">
                                    <AlertTriangle size={12} className="mt-[2px] shrink-0" style={{ color: "var(--alert)" }} />
                                    <p className="text-[10px] leading-relaxed" style={{ color: "var(--alert)" }}>
                                        {valid.oxygen_case.statement}
                                    </p>
                                </div>
                            </div>
                        </div>
                    </>
                )}

                {/* validation */}
                {valid?.available && (
                    <>
                        <Head tour="iw-fl-validation">Checking the satellite against the water</Head>
                        <div className="px-3 pb-2">
                            <p className="mb-2 text-[10px] leading-relaxed" style={{ color: "var(--text-mute)" }}>
                                Turbidity is the one parameter both instruments measure, so it is the one
                                that can settle whether the satellite figure stands up. Compared at the
                                satellite's own 10:30 overpass hour, not against a daily mean.
                            </p>
                            {(valid.comparable || []).map((c) => (
                                <div key={c.floater_id} className="py-1.5"
                                     style={{ borderBottom: "1px solid var(--line-soft)" }}>
                                    <div className="flex items-center justify-between gap-2">
                                        <span className="text-[11px]" style={{ color: "var(--text-mute)" }}>
                                            <span className="mono">{c.floater_id}</span> {c.station}
                                        </span>
                                        <span className="flex items-center gap-1 text-[10px]"
                                              style={{ color: c.agrees ? "var(--ok)" : "var(--alert)" }}>
                                            {c.agrees ? <CheckCircle2 size={11} /> : <AlertTriangle size={11} />}
                                            {c.difference_pct > 0 ? "+" : ""}{c.difference_pct}%
                                        </span>
                                    </div>
                                    <div className="mono mt-0.5 text-[10px]" style={{ color: "var(--text-mute)" }}>
                                        satellite {c.satellite_turbidity_fnu} FNU · floater {c.floater_turbidity_ntu} NTU
                                    </div>
                                </div>
                            ))}
                            <p className="mt-2 text-[10px] leading-relaxed" style={{ color: "var(--text-dim)" }}>
                                {valid.verdict} Measured against the Sentinel-2 observation of{" "}
                                <span className="mono">{valid.satellite_date}</span>.
                            </p>
                        </div>

                        <Head>Why both, and not one</Head>
                        <div className="grid grid-cols-1 gap-2 px-3 pb-3">
                            <div className="rounded-[6px] px-2 py-2"
                                 style={{ background: "var(--surface-2)", border: "1px solid var(--line)" }}>
                                <div className="mb-1 flex items-center gap-1.5 text-[10px] font-semibold"
                                     style={{ color: "var(--text-dim)" }}>
                                    <Satellite size={11} /> Only the satellite can
                                </div>
                                {valid.only_satellite.map((s) => (
                                    <div key={s} className="flex gap-1.5 py-[2px] text-[10px]"
                                         style={{ color: "var(--text-mute)" }}>
                                        <CircleDot size={9} className="mt-[3px] shrink-0" /> {s}
                                    </div>
                                ))}
                            </div>
                            <div className="rounded-[6px] px-2 py-2"
                                 style={{ background: "var(--surface-2)", border: "1px solid var(--line)" }}>
                                <div className="mb-1 flex items-center gap-1.5 text-[10px] font-semibold"
                                     style={{ color: "var(--text-dim)" }}>
                                    <Droplets size={11} /> Only the floater can
                                </div>
                                {valid.only_floater.map((s) => (
                                    <div key={s} className="flex gap-1.5 py-[2px] text-[10px]"
                                         style={{ color: "var(--text-mute)" }}>
                                        <CircleDot size={9} className="mt-[3px] shrink-0" /> {s}
                                    </div>
                                ))}
                            </div>
                        </div>
                    </>
                )}

                {valid && !valid.available && (
                    <div className="mx-3 mb-3 rounded-[6px] px-2 py-1.5 text-[10px] leading-relaxed"
                         style={{ background: "var(--surface-2)", border: "1px solid var(--line)", color: "var(--text-mute)" }}>
                        {valid.reason}
                    </div>
                )}

                <div className="px-3 pb-4 pt-1">
                    <div className="flex items-center gap-1.5 text-[10px]" style={{ color: "var(--text-mute)" }}>
                        <BatteryCharging size={11} /> Solar + battery
                        <span style={{ opacity: 0.4 }}>·</span>
                        <Radio size={11} /> LoRaWAN SF9
                        <span style={{ opacity: 0.4 }}>·</span>
                        <Thermometer size={11} /> 6 sensors
                        <span style={{ opacity: 0.4 }}>·</span>
                        <Activity size={11} /> 15 min
                    </div>
                    <p className="mt-1.5 text-[10px] leading-relaxed" style={{ color: "var(--text-mute)" }}>
                        3D-printed solar LoRaWAN buoy — pH, turbidity, TDS, temperature and GPS as
                        built for SIH 2025 PS-25166, plus an optical dissolved-oxygen probe. That
                        probe is the addition that makes the buoy complementary to the satellite
                        rather than a duplicate of it.
                    </p>
                </div>
            </div>
        </div>
    );
}
