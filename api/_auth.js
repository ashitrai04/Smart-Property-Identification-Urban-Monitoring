/*
 * Who may change the roster.
 *
 * The admin console decides which reviewer receives a block's reports, so a
 * write here redirects survey data to an address of the caller's choosing.
 * That is worth a login, where sending a report — which only ever goes to
 * addresses already on the roster, with the admin copied — is not.
 *
 * The password is never stored, shipped or logged. The server holds a scrypt
 * hash and a random salt in ADMIN_PASS_HASH ("<salt>:<hash>"); the browser
 * holds only a signed session token, which carries no secret and cannot be
 * turned back into the password.
 */
import crypto from "node:crypto";

const SESSION_DAYS = 30;

const b64u = (b) => Buffer.from(b).toString("base64url");
const unb64u = (s) => Buffer.from(String(s), "base64url");

/** Constant-time compare, so a wrong password cannot be found a byte at a time. */
function sameBytes(a, b) {
    const x = Buffer.from(a), y = Buffer.from(b);
    if (x.length !== y.length) return false;
    return crypto.timingSafeEqual(x, y);
}

/** Hash a password for storage. Returns "<salt>:<hash>". */
export function hashPassword(pass, salt = crypto.randomBytes(16).toString("hex")) {
    return `${salt}:${crypto.scryptSync(String(pass), salt, 32).toString("hex")}`;
}

/** Does this password match the stored "<salt>:<hash>"? */
export function checkPassword(pass, stored) {
    const [salt, want] = String(stored || "").split(":");
    if (!salt || !want) return false;
    try {
        return sameBytes(crypto.scryptSync(String(pass), salt, 32).toString("hex"), want);
    } catch {
        return false;
    }
}

/**
 * A session token: "<payload>.<signature>".
 *
 * Signed, not encrypted — the browser can read who it is for and when it
 * expires, which is harmless, but cannot change either without the secret.
 */
export function signSession(user, secret, days = SESSION_DAYS) {
    const payload = b64u(JSON.stringify({ u: user, exp: Date.now() + days * 86400_000 }));
    const sig = b64u(crypto.createHmac("sha256", secret).update(payload).digest());
    return `${payload}.${sig}`;
}

/** The user this token is for, or null if it is forged, altered or expired. */
export function readSession(token, secret) {
    const [payload, sig] = String(token || "").split(".");
    if (!payload || !sig || !secret) return null;
    const want = b64u(crypto.createHmac("sha256", secret).update(payload).digest());
    if (!sameBytes(sig, want)) return null;
    try {
        const d = JSON.parse(unb64u(payload).toString());
        if (!d?.u || !d?.exp || Date.now() > d.exp) return null;
        return d.u;
    } catch {
        return null;
    }
}

/** Pull a session off the request and return the user, or null. */
export function sessionUser(req) {
    const secret = process.env.ADMIN_SESSION_SECRET;
    if (!secret) return null;
    const h = req.headers?.authorization || "";
    const token = h.startsWith("Bearer ") ? h.slice(7) : (req.headers?.["x-admin-session"] || "");
    return readSession(token, secret);
}

/**
 * Show an address without publishing it.
 *
 * The console has to confirm that clip 13 goes to the right Ashit, which a
 * masked address does; it does not have to hand every visitor a list of the
 * team's personal inboxes, which an unmasked one would.
 */
/**
 * A short, stable handle for an address already on file.
 *
 * The console is never told the real addresses, so when it saves it has to
 * say "keep the one that was already here" somehow. The first attempt sent
 * the masked text back and the server looked for bullet characters in it —
 * which broke the moment the mask did not survive transit byte for byte, and
 * broke destructively: the mask was saved AS the address and the real one was
 * gone. A handle has no such failure mode. It either matches an address the
 * server already holds or it does not, and an unmatched handle is dropped
 * rather than written.
 */
export function emailRef(scope, email) {
    return "ref:" + crypto.createHash("sha256")
        .update(`${scope}\u0000${String(email).toLowerCase()}`)
        .digest("hex").slice(0, 16);
}

export function maskEmail(e) {
    const s = String(e || "");
    const at = s.indexOf("@");
    if (at < 1) return s ? "•••" : "";
    const name = s.slice(0, at), dom = s.slice(at + 1);
    const keep = name.length <= 2 ? name.slice(0, 1) : name.slice(0, 3);
    const dot = dom.lastIndexOf(".");
    const tld = dot > 0 ? dom.slice(dot) : "";
    return `${keep}${"•".repeat(Math.max(3, name.length - keep.length))}@${dom.slice(0, 1)}•••${tld}`;
}
