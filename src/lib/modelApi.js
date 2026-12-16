import { useSyncExternalStore } from "react";
import { API_BASE } from "../utils/apiBase";

/*
 * Where the AI models run.
 *
 * Primary:  our A100 GPU server (gpu-server/), reached through a Cloudflare tunnel.
 *           The free tunnel gets a new address on every restart, so the server
 *           publishes it and the data backend serves it at /api/gpu-server —
 *           the webapp looks it up here and never needs a redeploy for it.
 *           VITE_GPU_API, if set, is only a fallback for that lookup.
 * Fallback: the SegFormer Hugging Face Space (CPU), same endpoints and responses.
 *
 * modelFetch(path) tries the GPU server first and quietly falls back to Hugging
 * Face when it is unreachable, errors (5xx) or reports it is out of GPU memory
 * (503). Both use the same R2 bucket, so a large upload's key works on either.
 */
export const HF_MODEL_BASE = "https://asashit-smart-property-segformer.hf.space";
const ENV_GPU = (import.meta.env.VITE_GPU_API || "").replace(/\/+$/, "");

const RECHECK_MS = 30_000;   // re-probe a healthy server this often
const DOWN_MS = 15_000;      // after a failure, skip the GPU server this long
const DISCOVER_MS = 60_000;  // re-ask the backend for the current tunnel address

/*
 * How long to wait for /api/health, and how many failures mean "down".
 *
 * The server is reached through a Cloudflare quick tunnel. Measured on the
 * live one: health answers in 3 ms locally but 1.4-3.0 s through the tunnel
 * when idle, and 11 s while the map is pulling a class overlay - because
 * Mapbox opens up to 16 tile connections at once and the quick tunnel has
 * nothing like that much concurrency.
 *
 * The old 4 s timeout therefore fired on a server that was merely busy, and
 * one such timeout blacklisted it for a minute. That is what made a
 * land-cover run appear to hang: the job's own polling goes through
 * gpuOnlyFetch, which refuses outright while the server is marked down, so
 * progress froze until the blackout expired - then resumed, then froze again.
 *
 * So: wait long enough for a loaded tunnel, and require two consecutive
 * failures before believing it.
 */
const PING_MS = 12_000;
const FAILS_TO_DOWN = 2;

let state = { base: ENV_GPU, ok: false, checked: 0, info: null, downUntil: 0, discovered: 0, alts: [] };
let fails = 0;

/*
 * Work the user is waiting on, counted. While this is non-zero a slow or
 * failed probe never blacklists the server: a running job is the worst
 * possible moment to stop talking to it, and the tunnel is slow precisely
 * because that job's own tiles and polling are loading it.
 */
let busy = 0;
export function beginGpuWork() { busy += 1; return () => { busy = Math.max(0, busy - 1); }; }
const listeners = new Set();
const emit = () => listeners.forEach((l) => l());
let probing = null;
let discovering = null;

function set(next) {
    state = { ...state, ...next };
    emit();
}

/** Ask the data backend for the GPU server's current public address. */
function discover(force = false) {
    if (!force && Date.now() - state.discovered < DISCOVER_MS) return Promise.resolve(state.base);
    if (discovering) return discovering;
    const ctl = new AbortController();
    const t = setTimeout(() => ctl.abort(), 5000);
    discovering = fetch(`${API_BASE}/api/gpu-server`, { cache: "no-store", signal: ctl.signal })
        .then((r) => (r.ok ? r.json() : null))
        .catch(() => null)
        .then((d) => {
            const url = d?.online && d?.url ? String(d.url).replace(/\/+$/, "") : "";
            const base = url || ENV_GPU;
            /*
             * More than one machine can serve, and the backend hands us the
             * best one it knows is alive plus the rest in priority order.
             * Keeping that list matters when the best machine dies between
             * heartbeats: without it the next stop is the Hugging Face CPU
             * Space, which is far slower than the other laptop sitting there
             * ready. `url` is still used first, so nothing changes while the
             * preferred machine is answering.
             */
            const alts = (Array.isArray(d?.fallbacks) ? d.fallbacks : [])
                .map((u) => String(u).replace(/\/+$/, ""))
                .filter((u) => u && u !== base);
            // A new address means a restarted server: forget the old health verdict.
            if (base !== state.base) set({ base, alts, ok: false, checked: 0, downUntil: 0, discovered: Date.now() });
            else set({ alts, discovered: Date.now() });
            return base;
        })
        .finally(() => { clearTimeout(t); discovering = null; });
    return discovering;
}

/** Is the GPU server reachable right now? Cached; pass force to re-check. */
/** One health probe. Resolves to the server's info, or null. */
function ping(base, ms = PING_MS) {
    const ctl = new AbortController();
    const t = setTimeout(() => ctl.abort(), ms);
    return fetch(`${base}/api/health`, { cache: "no-store", signal: ctl.signal })
        .then((r) => (r.ok ? r.json() : null))
        .catch(() => null)
        .finally(() => clearTimeout(t));
}

/*
 * Addresses to try when the published one does not answer.
 *
 * The published address is a Cloudflare quick tunnel, and a freshly created
 * hostname is not resolvable everywhere at once - a phone hotspot's resolver
 * returned "non-existent domain" for one that 1.1.1.1 was already serving.
 * When that happens and the browser is on the same machine as the server,
 * localhost is sitting right there and works.
 *
 * Chrome treats http://127.0.0.1 as a trustworthy origin, so this is not
 * blocked as mixed content from the deployed HTTPS site.
 */
const LOCAL_FALLBACKS = ["http://127.0.0.1:8777", "http://127.0.0.1:8800"];

export async function probeGpu(force = false) {
    const base = await discover(force);
    const now = Date.now();
    if (!force && now < state.downUntil) return false;
    if (!force && state.checked && now - state.checked < RECHECK_MS) return state.ok;
    if (probing) return probing;

    probing = (async () => {
        if (base) {
            const info = await ping(base);
            if (info && info.status === "ok") {
                fails = 0;
                set({ ok: true, info, checked: Date.now(), downUntil: 0 });
                return true;
            }
        }
        // The published address is unreachable from here. Before declaring the
        // whole stack offline, check whether it is simply running on this
        // machine - which it is whenever someone is working at the server -
        // and try the other machines the registry says are up, best first.
        for (const alt of [...state.alts, ...LOCAL_FALLBACKS]) {
            if (alt === base) continue;
            // 1.5 s is right for a loopback address and far too short for a
            // Cloudflare tunnel, which answers in 1.4-3.0 s when idle.
            const local = /^https?:\/\/(127\.0\.0\.1|localhost)\b/.test(alt);
            const info = await ping(alt, local ? 1500 : PING_MS);
            if (info && info.status === "ok") {
                fails = 0;
                set({ base: alt, ok: true, info, checked: Date.now(), downUntil: 0 });
                return true;
            }
        }
        // One slow answer is not an outage, and during a job it is expected.
        // Keep the last good verdict until the server has missed twice.
        //
        // A miss while a job is running does not count at all. It used to:
        // `fails` kept climbing through every probe a busy GPU was too loaded
        // to answer, and because it is only reset by a SUCCESSFUL ping it was
        // still above the limit when the job ended. The first probe after that
        // tripped the limit immediately, set downUntil, and probeGpu then
        // returned false without even trying - so the Run button went dead and
        // gpuOnlyFetch threw GPU_OFFLINE straight after a run finished, which
        // is what "I cannot re-run any model after one run" looked like from
        // the outside. A loaded server is not a missing one.
        if (busy > 0) {
            set({ checked: Date.now() });
            return state.ok;
        }
        fails += 1;
        if (fails < FAILS_TO_DOWN) {
            set({ checked: Date.now() });
            return state.ok;
        }
        set({ ok: false, checked: Date.now(), downUntil: Date.now() + DOWN_MS });
        return false;
    })().finally(() => { probing = null; });

    return probing;
}

function markDown() {
    // A request that failed while the user is waiting on a job says the
    // tunnel is loaded, not that the server is gone. Dropping it here would
    // stall the very job that is loading it.
    if (busy > 0) return;
    set({ ok: false, checked: Date.now(), downUntil: Date.now() + DOWN_MS });
}

/*
 * Starting a job is the one request that must not go to a stale address.
 *
 * Everything else here is a health probe or a poll, and a wrong guess costs
 * one round trip. A job start is different: whichever machine accepts it
 * runs it to the end, so a POST that lands on the fallback pins minutes of
 * work to the slower card even though the preferred machine came back.
 *
 * That is exactly what happened. The page fails over to the other laptop
 * when the published tunnel misses - which it does every time the preferred
 * machine restarts, because a quick tunnel gets a new hostname each time -
 * and rediscovery only catches up a minute later. A run started inside that
 * minute went to the 4 GB card with the 6 GB one sitting idle.
 *
 * So before starting work, re-ask the registry and go back to the machine it
 * prefers, if that machine answers. Health polling is left alone: forcing a
 * lookup on every poll would put a request to the backend behind every
 * progress tick.
 */
const STARTS_WORK = /^\/(area|jobs)(\?|$|\/)/;

async function repinBeforeWork(path, init) {
    if (String(init?.method || "GET").toUpperCase() !== "POST") return;
    if (!STARTS_WORK.test(path)) return;
    let published;
    try {
        published = await discover(true);
    } catch {
        return;                       // the registry is not reachable; carry on
    }
    if (!published || published === state.base) return;
    const info = await ping(published);
    if (info && info.status === "ok") {
        set({ base: published, ok: true, info, checked: Date.now(), downUntil: 0 });
    }
}

/** fetch() against the model API: GPU server first, Hugging Face fallback. */
export async function modelFetch(path, init = {}) {
    await repinBeforeWork(path, init);
    if (await probeGpu()) {
        try {
            const r = await fetch(state.base + path, init);
            if (r.status < 500) return r;          // success, or a real client error worth showing
            // 502/503/504 = tunnel down or GPU out of memory: skip the GPU server for a while.
            // Any other 5xx is specific to this call (e.g. R2 not configured there) —
            // fall back for this request only and keep using the GPU for the rest.
            if (r.status >= 502) markDown();
        } catch {
            markDown();                            // network error / tunnel down -> fall back
        }
    }
    return fetch(HF_MODEL_BASE + path, init);
}

/*
 * Some models only exist on the GPU server. Building delineation (HiSup) is
 * one: it is a 1.2 GB checkpoint doing multi-scale inference, which the CPU
 * Hugging Face Space cannot carry. Falling back for it would silently hit a
 * 404 on the Space and look like a bug, so these calls fail honestly instead.
 */
export async function gpuOnlyFetch(path, init = {}) {
    await repinBeforeWork(path, init);
    if (!(await probeGpu())) {
        throw new Error("GPU_OFFLINE");
    }
    try {
        const r = await fetch(state.base + path, init);
        if (r.status >= 502) markDown();
        return r;
    } catch (e) {
        markDown();
        throw e;
    }
}

/** Does the GPU server advertise this capability right now? */
export function hasCapability(name) {
    const caps = state.info?.capabilities;
    return Array.isArray(caps) && caps.includes(name);
}

/** Current GPU server base URL ("" if none known). */
export function gpuBase() {
    return state.base;
}

/** The base URL currently serving models (for links / GPU-only features). */
export function activeModelBase() {
    return state.ok ? state.base : HF_MODEL_BASE;
}

/** React hook: { base, ok, info } for the GPU server, live. */
export function useGpuStatus() {
    return useSyncExternalStore(
        (l) => { listeners.add(l); return () => listeners.delete(l); },
        () => state,
    );
}
