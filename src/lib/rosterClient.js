/*
 * The live reviewer roster, for anything that displays it.
 *
 * Assignments used to be a hardcoded table in src/data/clipOwners.js. Once
 * the admin console could edit them that table became a stale second copy:
 * a block assigned on the console saved correctly on the server and still
 * showed as "unassigned" everywhere else, because every panel was reading
 * the file rather than the roster. The send itself was right — recipients
 * are resolved server-side — so the platform was doing the correct thing
 * while telling the operator it was doing something else, which is worse
 * than a plain failure.
 *
 * So: one fetch, cached for the session, refreshed when the tab is focused
 * (an admin change usually happens in another tab) and whenever the console
 * saves. The hardcoded table stays as the fallback for when the API cannot
 * be reached, so the panels degrade to something rather than nothing.
 *
 * Only names and masked addresses come back here. Whole addresses never
 * leave the server.
 */
import { useSyncExternalStore } from "react";
import { CLIP_OWNERS as STATIC_OWNERS } from "../data/clipOwners";

const BASE = import.meta.env.VITE_ADMIN_API
    || (import.meta.env.DEV
        ? "https://smart-property-identification-urban.vercel.app/api/admin"
        : "/api/admin");

const FRESH_MS = 60_000;

let state = {
    clips: null,        // { clip_09: { name, emails:[masked], count } } — null until loaded
    admins: [],
    loaded: 0,
    loading: false,
};
const listeners = new Set();
const emit = () => listeners.forEach((l) => l());

function subscribe(fn) { listeners.add(fn); return () => listeners.delete(fn); }
function snapshot() { return state; }

/** Fetch the roster unless a fresh copy is already in hand. */
export function refreshRoster(force = false) {
    if (state.loading) return;
    /*
     * The back-off is on the last attempt, not on the last success.
     *
     * It used to require `state.clips` as well, which meant a failed fetch
     * never backed off at all: the catch emits, every subscriber re-renders,
     * useRoster sees no clips and asks again, and that is a request loop as
     * fast as the browser can refuse connections - measured at 85 of them in
     * the 20 ms after one load with the API unreachable. It only stayed
     * invisible because the API normally answers on the first try.
     */
    if (!force && state.loaded && Date.now() - state.loaded < FRESH_MS) return;
    state = { ...state, loading: true };
    fetch(BASE, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ action: "roster" }),
    })
        .then((r) => (r.ok ? r.json() : null))
        .then((j) => {
            if (j?.clips) state = { clips: j.clips, admins: j.admins || [], loaded: Date.now(), loading: false };
            else state = { ...state, loading: false, loaded: Date.now() };
        })
        .catch(() => { state = { ...state, loading: false, loaded: Date.now() }; })
        .finally(emit);
}

/* An admin edit is usually made in another tab, so coming back to this one
   is the moment to check — cheap, and it is exactly when the operator is
   about to look at the assignment they just changed. */
if (typeof window !== "undefined") {
    window.addEventListener("focus", () => refreshRoster());
    window.addEventListener("sp-roster-changed", () => refreshRoster(true));
}

/** Tell every open panel the roster moved. Called by the console after a save. */
export const rosterChanged = () => {
    if (typeof window !== "undefined") window.dispatchEvent(new Event("sp-roster-changed"));
};

/**
 * Reviewer name for a block: the live roster, else the built-in table.
 *
 * Returns null for a block nobody owns, which the panels render as
 * "unassigned" — the same thing the server will decide when it sends.
 */
export function ownerOfLive(clip) {
    if (!clip) return null;
    if (state.clips) return state.clips[clip]?.name || null;
    return STATIC_OWNERS[clip] || null;
}

/** Masked addresses a block's report will reach, for display only. */
export function maskedFor(clip) {
    return (state.clips?.[clip]?.emails || []).map((e) => (typeof e === "string" ? e : e.masked));
}

export function useRoster() {
    const s = useSyncExternalStore(subscribe, snapshot, snapshot);
    // Kick off the first load from render; the store de-duplicates.
    if (!s.clips && !s.loading) refreshRoster();
    return {
        ready: !!s.clips,
        clips: s.clips,
        admins: s.admins,
        ownerOf: ownerOfLive,
        maskedFor,
        refresh: () => refreshRoster(true),
    };
}
