/*
 * The admin console's back end: sign in, read the roster, save the roster.
 *
 * Three actions on one function rather than three files, because Vercel's
 * hobby plan counts functions and these share all of their imports.
 *
 *   POST { action: "login",  user, pass }   -> { token, user }
 *   POST { action: "roster" }               -> the roster, addresses masked
 *   POST { action: "save",   roster }       -> saves it; needs a session
 *   POST { action: "password", current, next } -> rotates the login
 *
 * Addresses are masked on the way out and whole on the way in: the console
 * shows "as.•••@g•••.com" for an address already on file and sends a real one
 * only when somebody types a new one. A row the operator did not touch comes
 * back masked, and `save` reads that as "leave this one alone" rather than
 * overwriting a good address with bullet characters.
 *
 * ENVIRONMENT
 *   ADMIN_USER            the sign-in address
 *   ADMIN_PASS_HASH       "<salt>:<scrypt hash>" — never the password itself
 *   ADMIN_SESSION_SECRET  random; signs session tokens
 */
import { checkPassword, emailRef, hashPassword, maskEmail, sessionUser, signSession } from "./_auth.js";
import { cleanEmails, describeChange, loadRoster, saveRoster } from "./_roster.js";
import { r2Config } from "./_r2.js";

const ALLOWED_ORIGINS = [
    "https://smart-property-identification-urban.vercel.app",
    "http://localhost:5173", "http://localhost:5179",
    "http://127.0.0.1:5173", "http://127.0.0.1:5179",
];

/* Sign-in attempts, per warm instance. Not a lockout — serverless gives no
   shared counter without another round trip — but it takes a password guesser
   from thousands of tries a minute down to a handful. */
const tries = new Map();
function tooManyTries(ip) {
    const now = Date.now();
    const rec = (tries.get(ip) || []).filter((t) => now - t < 300_000);
    rec.push(now);
    tries.set(ip, rec);
    if (tries.size > 400) for (const [k, v] of tries) if (!v.some((t) => now - t < 300_000)) tries.delete(k);
    return rec.length > 10;
}

/** Tell the admin that the roster changed. Never allowed to fail the save. */
async function notifyAdmin(roster, lines, who, ip) {
    const key = process.env.RESEND_API_KEY;
    const to = cleanEmails(roster.admins);
    if (!key || !to.length || !lines.length) return;
    const from = process.env.NOREPLY_EMAIL || "noreply@yantrikaran.com";
    const esc = (s) => String(s).replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));
    try {
        await fetch("https://api.resend.com/emails", {
            method: "POST",
            headers: { authorization: `Bearer ${key}`, "content-type": "application/json" },
            body: JSON.stringify({
                from: `Urbanly Admin <${from}>`,
                to,
                subject: `Report roster changed — ${lines.length} change${lines.length > 1 ? "s" : ""}`,
                html: `<div style="font-family:-apple-system,Segoe UI,Roboto,Arial,sans-serif;max-width:560px">
                  <h2 style="font-size:15px;color:#0f172a;margin:0 0 4px">Report roster changed</h2>
                  <p style="font-size:12px;color:#64748b;margin:0 0 14px">
                    Signed in as <b>${esc(who || "unknown")}</b> · ${esc(new Date().toUTCString())}${ip ? ` · ${esc(ip)}` : ""}
                  </p>
                  <ul style="font-size:12px;color:#0f172a;line-height:1.8;padding-left:18px">
                    ${lines.map((l) => `<li>${esc(l)}</li>`).join("")}
                  </ul>
                  <p style="font-size:11px;color:#94a3b8;margin-top:16px">
                    If this was not you, change the admin password on the console at once.
                    Sent automatically — do not reply.
                  </p></div>`,
            }),
        });
    } catch { /* the save already happened; a missing note must not undo it */ }
}

export default async function handler(req, res) {
    const origin = req.headers.origin || "";
    if (ALLOWED_ORIGINS.includes(origin)) {
        res.setHeader("Access-Control-Allow-Origin", origin);
        res.setHeader("Vary", "Origin");
        res.setHeader("Access-Control-Allow-Headers", "content-type, authorization, x-admin-session");
        res.setHeader("Access-Control-Allow-Methods", "POST, OPTIONS");
    }
    if (req.method === "OPTIONS") return res.status(204).end();
    if (req.method !== "POST") return res.status(405).json({ error: "POST only" });
    if (origin && !ALLOWED_ORIGINS.includes(origin)) return res.status(403).json({ error: "origin not allowed" });

    let body = req.body;
    if (typeof body === "string") { try { body = JSON.parse(body); } catch { return res.status(400).json({ error: "bad JSON" }); } }
    const action = body?.action;
    const ip = String(req.headers["x-forwarded-for"] || "").split(",")[0].trim() || "unknown";

    /* ── sign in ── */
    if (action === "login") {
        const user = process.env.ADMIN_USER;
        const stored = process.env.ADMIN_PASS_HASH;
        const secret = process.env.ADMIN_SESSION_SECRET;
        if (!user || !stored || !secret) {
            return res.status(503).json({ error: "admin sign-in is not configured on this deployment" });
        }
        if (tooManyTries(ip)) return res.status(429).json({ error: "too many attempts — wait five minutes" });

        const okUser = String(body.user || "").trim().toLowerCase() === user.trim().toLowerCase();
        const okPass = checkPassword(body.pass || "", stored);
        // One message for both, so a wrong address cannot be told from a
        // wrong password.
        if (!okUser || !okPass) return res.status(401).json({ error: "wrong email or password" });

        return res.status(200).json({ token: signSession(user, secret), user });
    }

    /* ── read ── */
    if (action === "roster") {
        if (!r2Config().ok) return res.status(503).json({ error: "storage is not configured on this deployment" });
        const roster = await loadRoster();
        // Each existing address goes out as { ref, masked }: enough to show
        // and to point at, never enough to read.
        const pack = (scope) => (e) => ({ ref: emailRef(scope, e), masked: maskEmail(e) });
        return res.status(200).json({
            clips: Object.fromEntries(Object.entries(roster.clips).map(([k, v]) => [k, {
                name: v.name, emails: (v.emails || []).map(pack(k)), count: (v.emails || []).length,
            }])),
            admins: roster.admins.map(pack("admins")),
            adminCount: roster.admins.length,
            settings: roster.settings,
            updated: roster.updated, updatedBy: roster.updatedBy, source: roster.source,
            signedIn: !!sessionUser(req),
        });
    }

    /* ── write ── */
    if (action === "save") {
        const who = sessionUser(req);
        if (!who) return res.status(401).json({ error: "sign in first" });
        if (!r2Config().ok) return res.status(503).json({ error: "storage is not configured" });

        const before = await loadRoster();
        const incoming = body.roster || {};

        /*
         * An entry is either a handle to an address already on file, or a
         * new address typed by a person. Resolve handles against what is
         * stored; take anything else at face value.
         *
         * A handle that matches nothing is DROPPED, never saved as text. An
         * earlier version compared masked strings instead and, when a mask
         * arrived even slightly altered, wrote the mask itself into the
         * roster and destroyed the real address. Failing closed here means
         * the worst case is an address that has to be re-typed.
         */
        const resolve = (scope, list, known) => {
            const byRef = new Map(known.map((e) => [emailRef(scope, e), e]));
            const out = [];
            for (const raw of list || []) {
                const s = String(raw || "").trim();
                if (!s) continue;
                if (s.startsWith("ref:")) {
                    const hit = byRef.get(s);
                    if (hit) out.push(hit);          // unmatched handle: dropped
                } else if (!/•/.test(s)) {
                    out.push(s);                      // a mask must never be stored
                }
            }
            return out;
        };

        const merged = { clips: {}, admins: [], settings: incoming.settings || before.settings };
        for (const [clip, v] of Object.entries(incoming.clips || {})) {
            merged.clips[clip] = {
                name: v?.name || "",
                emails: resolve(clip, v?.emails, before.clips?.[clip]?.emails || []),
            };
        }
        merged.admins = resolve("admins", incoming.admins, before.admins);

        // An empty admin list would make every future change invisible.
        if (!cleanEmails(merged.admins).length) {
            return res.status(400).json({ error: "keep at least one admin address — it is the copy of every report and the record of every change" });
        }

        const after = await saveRoster(merged, who);
        const lines = describeChange(before, after);
        await notifyAdmin(after, lines, who, ip);

        return res.status(200).json({ ok: true, changes: lines, updated: after.updated });
    }

    /* ── rotate the password ── */
    if (action === "password") {
        const who = sessionUser(req);
        if (!who) return res.status(401).json({ error: "sign in first" });
        if (!checkPassword(body.current || "", process.env.ADMIN_PASS_HASH || "")) {
            return res.status(401).json({ error: "current password is wrong" });
        }
        const next = String(body.next || "");
        if (next.length < 10) return res.status(400).json({ error: "use at least 10 characters" });
        // The hash cannot be written to the environment from here — that needs
        // the Vercel API and a token this function deliberately does not hold.
        return res.status(200).json({
            ok: false,
            manual: true,
            hash: hashPassword(next),
            note: "Set ADMIN_PASS_HASH in Vercel to the value above, then redeploy. "
                + "It is a scrypt hash, not the password, so it is safe to paste into the dashboard.",
        });
    }

    return res.status(400).json({ error: `unknown action: ${action}` });
}
