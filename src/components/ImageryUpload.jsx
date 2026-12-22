import { useCallback, useEffect, useRef, useState } from "react";
import { Crosshair, Image as ImageIcon, KeyRound, Play, Upload, XCircle } from "lucide-react";
import { gpuBase } from "../lib/modelApi";
import { imageryBeforeId } from "../lib/mapOrder";
import { hasLayer, hasSource } from "../lib/mapSafe";
import { callTour } from "../tour/tourBus";
import { Button, Empty, Spinner, ToggleRow } from "./ui";

/*
 * Add imagery: send a GeoTIFF from this computer to the serving machine, where
 * it goes on the map and is registered for the models - draw an area over it
 * and run any of them, the same as on the Ongole surveys.
 *
 * The file goes in pieces of a few tens of MB, each at its byte offset: the
 * public address refuses one request over 100 MB, and a dropped connection
 * (or a closed tab) then carries on from the last piece instead of from zero -
 * pick the same file again with the same details and it resumes.
 *
 * Sending needs the upload key, pasted once per browser. The address is
 * public; without a key anyone could fill the server's disk.
 */
const KEY_STORE = "urbanly.uploadKey";
const DISTRICTS = ["Ongole", "Guntur", "Vijayawada", "Nellore", "Visakhapatnam", "Anantapur"];
const THIS_YEAR = new Date().getFullYear();
const gb = (n) => (n / 2 ** 30 >= 1 ? `${(n / 2 ** 30).toFixed(2)} GB` : `${(n / 2 ** 20).toFixed(1)} MB`);
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const left = (s) => (s < 60 ? `${Math.max(1, Math.round(s))} s left` : s < 5400 ? `~${Math.ceil(s / 60)} min left` : `~${(s / 3600).toFixed(1)} h left`);

export default function ImageryUpload() {
    const [cfg, setCfg] = useState(null);              // server's answer, or { off: reason }
    const [open, setOpen] = useState(false);
    const [key, setKey] = useState(() => localStorage.getItem(KEY_STORE) || "");
    const [file, setFile] = useState(null);
    const [form, setForm] = useState({ label: "", district: "Ongole", kind: "drone", captured: String(THIS_YEAR) });
    const [sending, setSending] = useState(null);      // { name, sent, total, rate }
    const [err, setErr] = useState("");
    const [recent, setRecent] = useState([]);
    const [pickKey, setPickKey] = useState(0);        // remounts the file input once a file is sent
    const stop = useRef(false);

    const base = gpuBase();
    const H = { "x-upload-token": key.trim() };

    const loadRecent = useCallback(async () => {
        if (!gpuBase()) return;
        try {
            const r = await fetch(`${gpuBase()}/upload`);
            if (r.ok) setRecent(await r.json());
        } catch { /* offline */ }
    }, []);

    useEffect(() => {
        if (!base) return;
        fetch(`${base}/upload/config`).then((r) => (r.ok ? r.json() : { off: "this server is older than the upload feature" }))
            .then(setCfg).catch(() => setCfg({ off: "the server could not be reached" }));
        loadRecent();
    }, [base, loadRecent]);

    // Uploads still being registered: follow them until they settle, then tell
    // the map's imagery lists to load again so the new image shows up there.
    useEffect(() => {
        if (!recent.some((u) => u.status === "registering")) return undefined;
        const t = setTimeout(async () => {
            const before = recent.filter((u) => u.status === "registering").map((u) => u.name);
            await loadRecent();
            window.dispatchEvent(new CustomEvent("urbanly:imagery-added", { detail: before }));
        }, 8000);
        return () => clearTimeout(t);
    }, [recent, loadRecent]);

    const pick = (f) => {
        setErr("");
        setFile(f || null);
        if (!f) return;
        const yr = (f.name.match(/(19|20)\d\d/) || [])[0];
        const kind = /sat|sentinel|pleiades|worldview/i.test(f.name) ? "satellite" : /drone|ori|uav/i.test(f.name) ? "drone" : form.kind;
        setForm((s) => ({ ...s, label: s.label || f.name.replace(/\.(tiff?|TIFF?)$/, "").replace(/[_-]+/g, " "),
                          captured: yr || s.captured, kind }));
    };

    const send = async () => {
        if (!file) return;
        setErr("");
        stop.current = false;
        localStorage.setItem(KEY_STORE, key.trim());
        try {
            const r = await fetch(`${base}/upload/start`, {
                method: "POST", headers: { ...H, "content-type": "application/json" },
                body: JSON.stringify({ file_name: file.name, size: file.size, ...form, district: form.district.toLowerCase() }),
            });
            const st = await r.json().catch(() => ({}));
            if (!r.ok) throw new Error(st.detail || `HTTP ${r.status}`);
            const name = st.name;
            if (st.status === "registering" || st.status === "ready") { setFile(null); await loadRecent(); return; }
            const piece = (st.chunk_mb || 32) * 2 ** 20;
            let off = st.bytes || 0;
            const t0 = performance.now(), from = off;
            setSending({ name, sent: off, total: file.size, rate: 0 });
            while (off < file.size) {
                if (stop.current) throw new Error("Paused. Pick the same file with the same details to carry on where it stopped.");
                const end = Math.min(off + piece, file.size);
                let ok = false, lastErr = null;
                for (let attempt = 0; attempt < 6 && !ok; attempt++) {
                    try {
                        const p = await fetch(`${base}/upload/${name}?offset=${off}`, { method: "PUT", headers: H, body: file.slice(off, end) });
                        const j = await p.json().catch(() => ({}));
                        if (!p.ok) throw new Error(j.detail || `HTTP ${p.status}`);
                        off = j.resume_from ?? j.bytes;
                        ok = true;
                    } catch (e) {
                        lastErr = e;
                        if (/401|503|404/.test(String(e.message))) break;   // not worth retrying
                        await wait(2000 * (attempt + 1));
                    }
                }
                if (!ok) throw lastErr || new Error("the connection kept dropping");
                const secs = (performance.now() - t0) / 1000;
                setSending({ name, sent: off, total: file.size, rate: secs > 0 ? (off - from) / secs : 0 });
            }
            const f = await fetch(`${base}/upload/${name}/finish`, { method: "POST", headers: H });
            const fj = await f.json().catch(() => ({}));
            if (!f.ok) throw new Error(fj.detail || `HTTP ${f.status}`);
            setFile(null);
            setPickKey((k) => k + 1);
            setForm((s) => ({ ...s, label: "" }));
            await loadRecent();
            window.dispatchEvent(new CustomEvent("urbanly:imagery-added"));
        } catch (e) {
            setErr(String(e.message || e));
        } finally {
            setSending(null);
        }
    };

    if (!base) return null;
    const box = "w-full rounded-[5px] border border-[var(--border-default)] bg-[var(--surface-2)] px-1.5 py-1 text-[11px] text-[var(--text-primary)]";
    const off = cfg && (cfg.off || !cfg.enabled);

    return (
        <div className="px-3 pb-2 space-y-2">
            {!open ? (
                <Button onClick={() => setOpen(true)} className="w-full justify-center">
                    <Upload size={12} /> Upload a GeoTIFF to run the models on
                </Button>
            ) : off ? (
                <Empty>Uploads are not switched on for this server{cfg.off ? ` (${cfg.off})` : ""}.</Empty>
            ) : (
                <div className="space-y-1.5 rounded-[7px] border border-[var(--border-default)] p-2">
                    <p className="text-[10.5px] leading-snug text-[var(--text-muted)]">
                        A GeoTIFF with its coordinate system (drone orthomosaic or satellite scene), up to {cfg?.max_gb ?? 20} GB
                        {cfg?.free_gb != null ? ` · ${cfg.free_gb} GB free on the server` : ""}. It goes on the map and the models can run on it once it is registered.
                    </p>
                    <input key={pickKey} type="file" accept=".tif,.tiff,image/tiff" disabled={!!sending}
                           onChange={(e) => pick(e.target.files?.[0])} className="w-full text-[10.5px] text-[var(--text-secondary)]" />
                    {file && <div className="mono text-[10px] text-[var(--text-muted)]">{file.name} · {gb(file.size)}</div>}
                    <input value={form.label} onChange={(e) => setForm((s) => ({ ...s, label: e.target.value }))}
                           placeholder="Name on the map, e.g. Ongole ward 12 drone" className={box} disabled={!!sending} />
                    <div className="grid grid-cols-3 gap-1">
                        <select value={form.district} onChange={(e) => setForm((s) => ({ ...s, district: e.target.value }))} className={box} disabled={!!sending}>
                            {DISTRICTS.map((d) => <option key={d}>{d}</option>)}
                        </select>
                        <select value={form.kind} onChange={(e) => setForm((s) => ({ ...s, kind: e.target.value }))} className={box} disabled={!!sending}>
                            <option value="drone">Drone</option>
                            <option value="satellite">Satellite</option>
                        </select>
                        <input value={form.captured} onChange={(e) => setForm((s) => ({ ...s, captured: e.target.value.replace(/\D/g, "").slice(0, 4) }))}
                               placeholder="Year" className={box} disabled={!!sending} />
                    </div>
                    <label className="flex items-center gap-1.5">
                        <KeyRound size={12} className="shrink-0 text-[var(--text-muted)]" />
                        <input value={key} onChange={(e) => setKey(e.target.value)} type="password"
                               placeholder="Upload key (asked once per browser)" className={box} disabled={!!sending} />
                    </label>
                    {sending ? (
                        <div className="space-y-1">
                            <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--surface-2)]">
                                <div className="h-full bg-[var(--accent)] transition-all" style={{ width: `${(100 * sending.sent / sending.total).toFixed(1)}%` }} />
                            </div>
                            <div className="flex items-center justify-between text-[10px] text-[var(--text-muted)]">
                                <span>{gb(sending.sent)} of {gb(sending.total)}{sending.rate > 0 ? ` · ${gb(sending.rate)}/s` : ""}
                                    {sending.rate > 0 ? ` · ${left((sending.total - sending.sent) / sending.rate)}` : ""}</span>
                                <button onClick={() => { stop.current = true; }} className="hover:text-[var(--critical)]">Pause</button>
                            </div>
                        </div>
                    ) : (
                        <div className="flex gap-1">
                            <Button variant="primary" onClick={send}
                                    disabled={!file || !key.trim() || !form.label.trim() || form.captured.length !== 4}>
                                <Upload size={12} /> Upload
                            </Button>
                            <Button onClick={() => { setOpen(false); setErr(""); }}>Close</Button>
                        </div>
                    )}
                    {err && <p className="text-[10.5px] leading-snug" style={{ color: "var(--critical)" }}>{err}</p>}
                </div>
            )}

            {recent.filter((u) => u.status !== "ready").slice(0, 3).map((u) => (
                <div key={u.name} className="flex items-start gap-1.5 text-[10.5px]">
                    <span className="mt-[1px] shrink-0">
                        {u.status === "failed" ? <XCircle size={12} style={{ color: "var(--critical)" }} /> : <Spinner size={11} />}
                    </span>
                    <div className="min-w-0 flex-1">
                        <div className="truncate text-[var(--text-secondary)]">{u.label}</div>
                        <div className="text-[10px] leading-snug text-[var(--text-muted)]">
                            {u.status === "failed" ? u.why
                                : u.status === "uploading" ? `Upload stopped at ${gb(u.bytes || 0)} of ${gb(u.size)} - pick the file again to carry on`
                                : `Registering for the models${u.note ? ` - ${u.note}` : ""}`}
                        </div>
                    </div>
                </div>
            ))}
        </div>
    );
}

/*
 * The uploaded images as map layers: tick to show, the crosshair to fly there,
 * and "Run models" to make the image's footprint the area and pick the image
 * in the model panel - then any model runs on it like on the surveys.
 *
 * Kept apart from the uploader so the map can rebuild this list on a base-map
 * change (which drops every layer) without cutting off an upload in progress.
 */
export function UploadedLayers({ getMap }) {
    const [list, setList] = useState([]);
    const [on, setOn] = useState({});

    const load = useCallback(async () => {
        if (!gpuBase()) return;
        try {
            const r = await fetch(`${gpuBase()}/upload`);
            if (r.ok) setList((await r.json()).filter((u) => u.status === "ready" && u.data_id));
        } catch { /* offline */ }
    }, []);
    useEffect(() => {
        load();
        window.addEventListener("urbanly:imagery-added", load);
        return () => window.removeEventListener("urbanly:imagery-added", load);
    }, [load]);

    const show = (u, want) => {
        const map = getMap?.();
        if (!map) return;
        const id = `upl-img-${u.data_id}`;
        const lit = hasLayer(map, id);
        if (want === lit) return;
        if (lit) {
            map.removeLayer(id);
            if (hasSource(map, id)) map.removeSource(id);
        } else {
            map.addSource(id, { type: "raster", tileSize: 512, maxzoom: 21, ...(u.bounds ? { bounds: u.bounds } : {}),
                tiles: [`${gpuBase()}/imagery/${u.data_id}/tiles/{z}/{x}/{y}.webp?size=512`] });
            map.addLayer({ id, type: "raster", source: id }, imageryBeforeId(map));
        }
        setOn((p) => ({ ...p, [id]: want }));
    };
    const fly = (u) => {
        const map = getMap?.();
        const b = u.bounds;
        if (map && b) map.fitBounds([[b[0], b[1]], [b[2], b[3]]], { padding: 60, duration: 1200 });
    };
    const run = async (u) => {
        show(u, true);
        const [w, s, e, n] = u.bounds || [];
        if (u.bounds) {
            await callTour("mapping", "drawDemoAOI", { type: "Feature", properties: { name: u.label },
                geometry: { type: "Polygon", coordinates: [[[w, s], [e, s], [e, n], [w, n], [w, s]]] } });
        }
        await callTour("mapping", "aoiCard", true);
        if (u.gpu_id) await callTour("areaModel", "useImagery", u.gpu_id);
    };

    if (!list.length) return null;
    return (
        <div className="px-1.5 pb-1">
            {list.map((u) => {
                const id = `upl-img-${u.data_id}`;
                return (
                    <div key={u.name} className="flex items-center">
                        <div className="min-w-0 flex-1">
                            <ToggleRow on={!!on[id]} onClick={() => show(u, !on[id])} colour="#2DD4BF" label={u.label}
                                sub={`${u.kind === "satellite" ? "Satellite" : "Drone"} · ${u.captured}${u.gsd_cm ? ` · ${u.gsd_cm} cm` : ""}`}
                                icon={<ImageIcon size={12} style={{ color: "var(--signal)" }} />} />
                        </div>
                        <button onClick={() => run(u)} title="Run models on this image: its footprint becomes the area"
                            className="mr-0.5 inline-flex items-center gap-0.5 rounded-[5px] px-1 py-0.5 text-[10px] hover:bg-[var(--surface-2)]"
                            style={{ color: "var(--accent)" }}>
                            <Play size={10} /> Run models
                        </button>
                        <button onClick={() => fly(u)} title="Fly to" className="mr-1 rounded-[5px] p-1 hover:bg-[var(--surface-2)]" style={{ color: "var(--text-mute)" }}>
                            <Crosshair size={12} />
                        </button>
                    </div>
                );
            })}
        </div>
    );
}
