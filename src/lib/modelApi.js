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

/*
 * Which machine the operator has chosen to run on.
 *
 * The registry nominates by priority (100 - VRAM), so the biggest card wins
 * by itself. That is the right default and the wrong answer twice over: when
 * somebody else's job already holds that card, and when the operator wants
 * the run on the machine in front of them because that is where the imagery
 * and the screen are.
 *
 * The pin is a HOST NAME, never a URL. Every address in the registry is a
 * Cloudflare quick tunnel and changes on each restart, so a pinned URL would
 * be stale by the next morning while a pinned name keeps resolving.
 *
 * AUTO means "let the registry decide", which is what the app did before this
 * existed. A key that was never written falls back to VITE_HOME_NODE, so a
 * deployment can open on its own machine without that machine's name being
 * committed to a public repository.
 */
const PIN_KEY = "urbanly.gpu.node";
const AUTO = "auto";
const HOME_NODE = (import.meta.env.VITE_HOME_NODE || "").trim();

function readPin() {
    try {
        const v = localStorage.getItem(PIN_KEY);
        if (v === null) return HOME_NODE || AUTO;
        return v || AUTO;
    } catch {
        return HOME_NODE || AUTO;      // private mode, or storage disabled
    }
}

const RECHECK_MS = 30_000;   // re-probe a healthy server this often
const DOWN_MS = 15_000;      // after a failure, skip the GPU server this long
const DISCOVER_MS = 60_000;  // re-ask the backend for the current tunnel address
/*
 * How soon to re-probe after a miss that is NOT yet believed.
 *
 * RECHECK_MS is the interval for a server that is answering. Applying it to a
 * miss as well made failover far slower than it reads: the first miss only
 * increments the counter, so the move to another machine waits for the SECOND
 * probe, and that probe was held off for a full 30 s. The page therefore said
 * offline for 30-55 s with two healthy laptops in the registry the whole
 * time. A miss should be retried promptly - it costs one request, and it is
 * the only thing standing between the operator and a working machine.
 */
const RETRY_MS = 3_000;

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
               discovered: 0, alts: [], preferred: ENV_GPU, stickyUntil: 0,
               nodes: [], pin: readPin(), pinOffline: false, reason: "" };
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
            let base = url || ENV_GPU;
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
             * The same answer also names every machine that has heartbeated,
             * with its card size and priority. The bar needs that to say how
             * many nodes are live and to let the operator pick one, so keep
             * it rather than reducing it to a list of URLs.
             */
            const nodes = Object.entries(
                d?.servers && typeof d.servers === "object" ? d.servers : {})
                .map(([host, sv]) => ({
                    host,
                    url: String(sv?.url || "").replace(/\/+$/, ""),
                    gpu_gb: typeof sv?.gpu_gb === "number" ? sv.gpu_gb : null,
                    priority: typeof sv?.priority === "number" ? sv.priority : null,
                    online: !!sv?.online,
                    heartbeat: typeof sv?.heartbeat === "number" ? sv.heartbeat : null,
                }))
                .filter((n) => n.url)
                .sort((a, b) => (a.priority ?? 999) - (b.priority ?? 999));
            /*
             * A pinned machine overrides the nomination outright. If it is
             * not heartbeating we do NOT quietly use another one - that is
             * the behaviour the pin exists to stop - we keep the address we
             * had and let the bar report that the choice is unreachable.
             */
            const pin = state.pin;
            const picked = pin !== AUTO ? nodes.find((n) => n.host === pin) : null;
            const pinOffline = pin !== AUTO && !(picked && picked.online);
            if (picked && picked.online) base = picked.url;
            /*
             * A job the user is waiting on is running on ONE machine, and
             * only that machine can answer for it. Moving the address while
             * it runs is how a building-change run came to "quit": it was
             * started on this laptop during a dwell, the dwell expired after
             * STICKY_MS, the next rediscovery moved the address back to the
             * registry's nomination, and from then on /area/<id> answered 404
             * from a machine that had never heard of the job. The panel does
             * not treat a 404 as an error - there is nothing it could usefully
             * do - so the progress bar simply stopped where it was, for a run
             * that was in fact still going and finished normally minutes
             * later. Change detection is the one that suffers, because it is
             * the only task that routinely runs far longer than the dwell:
             * 14 minutes over 9 windows, 56 over 32.
             *
             * So while work is in flight the address is frozen. The node list
             * and the bar still update, so the operator sees what else is up.
             */
            if (busy > 0 && state.base) {
                set({ alts, nodes, pinOffline, preferred: base, discovered: Date.now() });
                return state.base;
            }
            /*
             * We are deliberately dwelling on a fallback when it is healthy,
             * is not the registry's nomination, and the dwell has not
             * expired. Leave it alone: switching back here is what turned a
             * single slow probe into a loop.
             */
            const dwelling = pin === AUTO && state.ok && state.base && state.base !== base
                && Date.now() < state.stickyUntil;
            if (dwelling) {
                set({ alts, nodes, pinOffline, preferred: base, discovered: Date.now() });
                return state.base;
            }
            // A new address means a restarted server: forget the old health verdict.
            if (base !== state.base) set({ base, alts, nodes, pinOffline, preferred: base, ok: false, checked: 0, downUntil: 0, discovered: Date.now() });
            else set({ alts, nodes, pinOffline, preferred: base, discovered: Date.now() });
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
                set({ ok: true, info, checked: Date.now(), downUntil: 0, reason: "" });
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
            // Not believed yet, so do not change the verdict - but come back
            // in seconds, not in RECHECK_MS. See RETRY_MS.
            set({ checked: Date.now() - (RECHECK_MS - RETRY_MS) });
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
        /*
         * Pinned means pinned. Walking the alternatives here is exactly the
         * silent machine-change the pin is meant to prevent, so when the
         * operator has chosen a host we stop at "it is not answering" and say
         * so, instead of moving the work somewhere they did not pick.
         */
        if (state.pin !== AUTO) {
            set({ ok: false, checked: Date.now(), downUntil: Date.now() + DOWN_MS,
                  reason: "pin" });
            return false;
        }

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
                      stickyUntil: Date.now() + STICKY_MS, reason: "" });
                return true;
            }
        }
        // Nothing answered anywhere.
        set({ ok: false, checked: Date.now(), downUntil: Date.now() + DOWN_MS,
              reason: "all" });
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
    /*
     * A cancel is addressed to a job id that exists on one machine only. It
     * matches STARTS_WORK because it is a POST under /area, so without this
     * the lookup below could move us to another host between listing the
     * pending jobs and cancelling them - and the cancels would 404 there
     * while the real jobs carried on running.
     */
    if (/\/cancel$/.test(path)) return;
    /*
     * An explicit choice outranks the registry's nomination. Re-pinning to
     * the published address here would hand the job to the biggest card
     * moments after the operator asked for a different machine.
     */
    if (state.pin !== AUTO) return;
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

/* ── choosing a machine ─────────────────────────────────────────── */

/** Every machine the registry has heard from, best priority first. */
export function gpuNodes() {
    return state.nodes;
}

/** The host name currently pinned, or "auto". */
export function gpuPin() {
    return state.pin;
}

/**
 * Run on this machine from now on. Pass AUTO (or nothing) to hand the choice
 * back to the registry. Persists, so it survives a reload - an operator who
 * moved the work to their own laptop expects it to still be there tomorrow.
 */
export function setGpuNode(host) {
    const next = host && host !== AUTO ? String(host) : AUTO;
    try {
        localStorage.setItem(PIN_KEY, next);
    } catch {
        /* private mode: the choice holds for this tab only */
    }
    // Drop every cached verdict about the old machine, including the dwell,
    // then look the new one up immediately rather than at the next tick.
    set({ pin: next, ok: false, checked: 0, downUntil: 0, discovered: 0,
          stickyUntil: 0, pinOffline: false, reason: "" });
    return probeGpu(true);
}

/**
 * Why the models are unreachable, in words the operator can act on.
 *
 * Every panel used to print the same sentence - "start it with
 * start_everything.bat" - whatever had actually happened. That is right for
 * exactly one case: nothing is serving and the operator is sitting at the
 * machine. It is wrong and misleading when a machine has been PINNED from
 * the menu and that one machine is unreachable, which is the common case now
 * that three machines serve: the fix there is to pick another one, and a
 * fresh Cloudflare hostname that this browser's resolver has not caught up
 * with yet needs nothing but a few seconds. Telling someone to start a server
 * that is already running sends them to the wrong machine entirely.
 */
export function offlineMessage() {
    if (state.reason === "pin") {
        const live = (state.nodes || []).filter((n) => n.online && n.host !== state.pin);
        const heard = (state.nodes || []).find((n) => n.host === state.pin)?.online;
        const why = heard
            ? `${state.pin} is running but this browser cannot reach it right now`
            : `${state.pin} is not reporting in`;
        const what = live.length
            ? ` Pick ${live.map((n) => n.host).join(" or ")} from the AI menu at the top,`
              + " or choose Automatic."
            : " Choose Automatic in the AI menu at the top to use whichever machine is up.";
        return `${why}, and it is the machine you pinned.${what}`;
    }
    return "No machine is serving the models. Start the stack with"
         + " start_everything.bat, or pick a machine from the AI menu at the top.";
}

export const AUTO_NODE = AUTO;

/* ── pending work ───────────────────────────────────────────────── */

/**
 * Jobs the serving machine has queued or running right now.
 *
 * Not /jobs. The data server sitting in front of the model server answers
 * that from its own store - a catalogue of the result files on disk, all of
 * them "done" - so asking there reports an empty queue while a job runs.
 * /area is passed straight through, so this reaches the real one.
 */
export async function pendingJobs() {
    const r = await gpuOnlyFetch("/area/queue");
    if (!r.ok) throw new Error("queue listing failed: " + r.status);
    const rows = await r.json();
    return Array.isArray(rows) ? rows : [];
}

/**
 * Cancel everything queued or running on the serving machine.
 *
 * For when a run was started from another browser or another person's
 * session: the queue is server-side, so an area drawn here sits behind work
 * nobody in this room can see. The runner checks the cancelled flag between
 * windows, so a job already inside one finishes that window first - seconds,
 * not minutes.
 */
export async function cancelPendingJobs() {
    const jobs = await pendingJobs();
    const out = [];
    for (const j of jobs) {
        try {
            const r = await gpuOnlyFetch(`/area/${encodeURIComponent(j.id)}/cancel`,
                                         { method: "POST" });
            out.push({ id: j.id, task: j.task, ok: r.ok });
        } catch {
            out.push({ id: j.id, task: j.task, ok: false });
        }
    }
    return out;
}

/** React hook: { base, ok, info } for the GPU server, live. */
export function useGpuStatus() {
    return useSyncExternalStore(
        (l) => { listeners.add(l); return () => listeners.delete(l); },
        () => state,
    );
}
