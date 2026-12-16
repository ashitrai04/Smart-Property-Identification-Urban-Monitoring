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

/*
 * How long to stay on a fallback machine once we have moved to it.
 *
 * Without this the page oscillates. Moving to the other laptop is decided by
 * a health probe; moving BACK is decided by rediscovery, which runs every
 * DISCOVER_MS and always prefers whatever the registry nominates. So a
 * preferred machine that is merely slow - a loaded quick tunnel answers in
 * 11 s - gets abandoned on one probe, reinstated a minute later, abandoned
 * again on the next slow probe, and so on. The visible symptom is the header
 * flipping between a 6 GB card and a 4 GB one, and layers appearing and
 * disappearing with it, because the two machines do not have the same
 * imagery registered.
 *
 * Starting a job still re-pins to the preferred machine immediately (see
 * repinBeforeWork): that check pings it first, so it only moves back to a
 * machine that is actually answering.
 */
const STICKY_MS = 180_000;

let state = { base: ENV_GPU, ok: false, checked: 0, info: null, downUntil: 0,
               discovered: 0, alts: [], preferred: ENV_GPU, stickyUntil: 0 };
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
            /*
             * We are deliberately dwelling on a fallback when it is healthy,
             * is not the registry's nomination, and the dwell has not
             * expired. Leave it alone: switching back here is what turned a
             * single slow probe into a loop.
             */
            const dwelling = state.ok && state.base && state.base !== base
                && Date.now() < state.stickyUntil;
            if (dwelling) {
                set({ alts, preferred: base, discovered: Date.now() });
                return state.base;
            }
            // A new address means a restarted server: forget the old health verdict.
            if (base !== state.base) set({ base, alts, preferred: base, ok: false, checked: 0, downUntil: 0, discovered: Date.now() });
            else set({ alts, preferred: base, discovered: Date.now() });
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
            let info = await ping(base);
            if (!info) {
                /*
                 * One miss is ordinary. The quick tunnel answers in 1.4-3.0 s
                 * idle and up to 11 s while the map is pulling overlay tiles,
                 * so a timeout usually means "loaded", not "gone". Ask twice
                 * before considering another machine - changing machines is
                 * far more disruptive than one extra probe, because the two
                 * do not carry the same imagery.
                 */
                info = await ping(base);
            }
            if (info && info.status === "ok") {
                fails = 0;
                set({ ok: true, info, checked: Date.now(), downUntil: 0 });
                return true;
            }
        }

        /*
         * Below here we are deciding to STOP using the preferred machine, so
         * the same two guards that protect "declare it down" have to protect
         * "move to another host" - they used to sit after the failover loop,
         * which made them useless for this. A machine was abandoned on a
         * single slow probe, even mid-job.
         */
        if (busy > 0) {
            set({ checked: Date.now() });
            return state.ok;
        }
        fails += 1;
        if (fails < FAILS_TO_DOWN) {
            set({ checked: Date.now() });
            return state.ok;
        }

        // Now it has really missed. Check whether the stack is simply running
        // on this machine - which it is whenever someone is working at the
        // server - and try the other machines the registry says are up, best
        // first.
        /*
         * The registry's nomination goes first and explicitly. While we are
         * dwelling on a fallback, `base` is that fallback and `state.alts`
         * has the nomination filtered out of it (it was the published url
         * when the list was built), so without naming it here the preferred
         * machine is simply not reachable from this loop - recovery would
         * have to wait for the next rediscovery.
         */
        const tried = new Set();
        for (const alt of [state.preferred, ...state.alts, ...LOCAL_FALLBACKS]) {
            if (!alt || alt === base || tried.has(alt)) continue;
            tried.add(alt);
            // 1.5 s is right for a loopback address and far too short for a
            // Cloudflare tunnel, which answers in 1.4-3.0 s when idle.
            const local = /^https?:\/\/(127\.0\.0\.1|localhost)\b/.test(alt);
            const info = await ping(alt, local ? 1500 : PING_MS);
            if (info && info.status === "ok") {
                fails = 0;
                set({ base: alt, ok: true, info, checked: Date.now(), downUntil: 0,
                      stickyUntil: Date.now() + STICKY_MS });
                return true;
            }
        }
        // Nothing answered anywhere.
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
        set({ base: published, ok: true, info, checked: Date.now(), downUntil: 0,
              stickyUntil: 0 });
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
