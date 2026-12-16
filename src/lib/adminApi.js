/*
 * Client for the admin console.
 *
 * The session token is kept in localStorage, which is the right place for it:
 * it is signed by the server, carries no secret, and expires on its own after
 * thirty days. Losing it costs a sign-in, nothing more.
 */
const BASE = import.meta.env.VITE_ADMIN_API
    || (import.meta.env.DEV
        ? "https://smart-property-identification-urban.vercel.app/api/admin"
        : "/api/admin");

const KEY = "sp_admin_session";

export const getToken = () => { try { return localStorage.getItem(KEY) || ""; } catch { return ""; } };
export const setToken = (t) => { try { t ? localStorage.setItem(KEY, t) : localStorage.removeItem(KEY); } catch { /* private mode */ } };
export const signedIn = () => !!getToken();

async function call(action, payload = {}) {
    const headers = { "content-type": "application/json" };
    const t = getToken();
    if (t) headers.authorization = `Bearer ${t}`;
    const r = await fetch(BASE, {
        method: "POST", headers,
        body: JSON.stringify({ action, ...payload }),
    });
    const j = await r.json().catch(() => ({}));
    if (r.status === 401 && action !== "login") {
        // The token has expired or the secret was rotated: forget it so the
        // page offers a sign-in rather than failing silently on every save.
        setToken("");
    }
    if (!r.ok) throw new Error(j?.error || `server returned ${r.status}`);
    return j;
}

export async function login(user, pass) {
    const j = await call("login", { user, pass });
    setToken(j.token);
    return j;
}
export const logout = () => setToken("");
export const fetchRoster = () => call("roster");
export const saveRoster = (roster) => call("save", { roster });
export const changePassword = (current, next) => call("password", { current, next });
