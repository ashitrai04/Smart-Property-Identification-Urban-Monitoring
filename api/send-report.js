/*
 * Mail a model run to whoever monitors the survey block it falls in.
 *
 * The browser builds the report and the data exports — it is the only place
 * the rendered evidence exists — and posts them here. This function resolves
 * the recipient, parks everything in R2, and hands it to Resend.
 *
 * WHY THE RECIPIENT IS RESOLVED HERE AND NOT IN THE BROWSER
 *
 * The reviewers are named people with personal addresses. This repository is
 * public and so is the compiled bundle, so a clip -> address table shipped to
 * the client would publish their addresses to anyone who opened the site or
 * the repo. The browser therefore sends a clip id; the addresses live in the
 * CLIP_OWNERS environment variable and never leave the server. An operator
 * who types an address by hand overrides the lookup for that one send, which
 * is the manual control the team asked for.
 *
 * ABUSE
 *
 * This endpoint sends mail as noreply@yantrikaran.com. Left open it is a spam
 * relay, so: a shared operator token when REPORT_SEND_TOKEN is configured, an
 * origin check, a small per-instance throttle, and the admin address is CC'd
 * on every single send so nothing goes out unobserved.
 *
 * ENVIRONMENT
 *   RESEND_API_KEY        required — Resend key
 *   NOREPLY_EMAIL         from address      (default noreply@yantrikaran.com)
 *   ADMIN_EMAIL           always CC'd       (default contact@yantrikaran.com)
 *   CLIP_OWNERS           {"clip_13":{"name":"Ashit Rai","email":"..."}, ...}
 *   REPORT_SEND_TOKEN     optional shared operator token; when set it is required
 *   REPORT_KEEP           how many report bundles to retain in R2 (default 10)
 *   R2_*                  as api/media/[name].js
 */
import { REPORT_PREFIX, presignGet, pruneReports, putObject, r2Config, r2Request } from "./_r2.js";
import { cleanEmails, loadRoster, recipientsFor } from "./_roster.js";

/*
 * A ceiling on how much mail this endpoint can send in a day.
 *
 * There is no operator token: the team asked for one-click sending and a
 * token typed into the browser is friction they have to repeat on every
 * machine. What replaces it has to need nothing from them, so: the origin
 * check stops a browser elsewhere calling this, the admin address is copied
 * on every send so nothing goes out unseen, and this caps the damage if
 * someone forges an Origin header from a script.
 *
 * The count lives in R2 rather than in memory because serverless instances
 * come and go — an in-process counter resets on every cold start and caps
 * nothing. Two simultaneous sends can both read the same value and under-
 * count by one; that is fine for a ceiling.
 *
 * It fails OPEN. If R2 is unreachable the report still goes out: a quota
 * check that blocks real work when the bookkeeping is down is worse than the
 * abuse it guards against.
 */
const QUOTA_KEY = "runtime/send_quota.json";

async function takeQuota(cap) {
    try {
        const today = new Date().toISOString().slice(0, 10);
        let rec = { day: today, count: 0 };
        const res = await r2Request({ method: "GET", key: QUOTA_KEY });
        if (res.ok) {
            const j = JSON.parse(await res.text());
            if (j && j.day === today && Number.isFinite(j.count)) rec = j;
        }
        if (rec.count >= cap) return { allowed: false, used: rec.count, cap };
        rec.count += 1;
        await putObject(QUOTA_KEY, Buffer.from(JSON.stringify(rec)), "application/json");
        return { allowed: true, used: rec.count, cap };
    } catch {
        return { allowed: true, used: null, cap };
    }
}

const FROM_NAME = "Urbanly Survey";
const MAX_ATTACH_BYTES = 7 * 1024 * 1024;        // per file, before base64
const MAX_TOTAL_ATTACH_BYTES = 16 * 1024 * 1024; // Resend allows 40 MB; stay well inside it
const MAX_BODY_BYTES = 36 * 1024 * 1024;

const ALLOWED_ORIGINS = [
    "https://smart-property-identification-urban.vercel.app",
    "http://localhost:5173", "http://localhost:5179",
    "http://127.0.0.1:5173", "http://127.0.0.1:5179",
];

/* A throttle that works as far as one warm instance goes. Serverless gives no
   shared state without another service, so this is a speed bump, not a lock —
   the real guarantees are the token and the admin CC. */
const hits = new Map();
const WINDOW_MS = 60_000;
const MAX_PER_WINDOW = 12;

function throttled(ip) {
    const now = Date.now();
    const rec = (hits.get(ip) || []).filter((t) => now - t < WINDOW_MS);
    rec.push(now);
    hits.set(ip, rec);
    if (hits.size > 500) for (const [k, v] of hits) if (!v.some((t) => now - t < WINDOW_MS)) hits.delete(k);
    return rec.length > MAX_PER_WINDOW;
}

const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const kb = (n) => (n >= 1048576 ? `${(n / 1048576).toFixed(1)} MB` : `${Math.max(1, Math.round(n / 1024))} KB`);

/* ── the email body ────────────────────────────────────────────────────── */
function html({ title, clipLabel, ownerName, model, when, stats, products, reportUrl, note, areaLabel }) {
    const row = (k, v) => `<tr>
        <td style="padding:7px 0;color:#64748b;font-size:12px;width:38%">${esc(k)}</td>
        <td style="padding:7px 0;color:#0f172a;font-size:12px;font-weight:600">${esc(v)}</td></tr>`;

    const statRow = stats?.length ? `
      <table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="margin:18px 0 6px">
        <tr>${stats.slice(0, 4).map((s) => `
          <td style="padding:10px 8px;background:#ecfdfa;border-radius:6px;width:25%" valign="top">
            <div style="font-size:9px;letter-spacing:.6px;color:#64748b;text-transform:uppercase;font-weight:700">${esc(s.label)}</div>
            <div style="font-size:17px;color:#0d9488;font-weight:700;margin-top:3px">${esc(s.value)}${s.unit ? `<span style="font-size:10px"> ${esc(s.unit)}</span>` : ""}</div>
          </td>${""}`).join('<td style="width:8px"></td>')}
        </tr></table>` : "";

    const prodRows = (products || []).map((p) => `
        <tr>
          <td style="padding:8px 0;border-top:1px solid #e2e8f0">
            <div style="font-size:12px;color:#0f172a;font-weight:600">${esc(p.label)}</div>
            <div style="font-size:10px;color:#94a3b8">${esc(p.kind)} · ${esc(kb(p.bytes))}${p.attached ? " · attached" : ""}</div>
          </td>
          <td style="padding:8px 0;border-top:1px solid #e2e8f0;text-align:right">
            ${p.url ? `<a href="${esc(p.url)}" style="font-size:11px;color:#0d9488;font-weight:700;text-decoration:none">Download &rarr;</a>` : '<span style="font-size:10px;color:#94a3b8">attached</span>'}
          </td>
        </tr>`).join("");

    return `<!doctype html><html><body style="margin:0;padding:0;background:#f1f5f9">
<table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="background:#f1f5f9;padding:26px 12px">
<tr><td align="center">
  <table role="presentation" width="600" cellpadding="0" cellspacing="0" style="max-width:600px;background:#ffffff;border-radius:10px;overflow:hidden;font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif">

    <tr><td style="background:#141437;padding:20px 26px">
      <div style="color:#ffffff;font-size:13px;font-weight:700;letter-spacing:1px">YANTRIKARAN INNOVATIONS</div>
      <div style="color:#8ea3c4;font-size:11px;margin-top:2px">Urbanly · geospatial AI survey platform</div>
    </td></tr>

    <tr><td style="height:3px;background:#2dd4bf"></td></tr>

    <tr><td style="padding:26px">
      <div style="font-size:17px;font-weight:700;color:#0f172a">${esc(title)}</div>
      <div style="font-size:12px;color:#64748b;margin-top:5px">
        A model run has completed over <b style="color:#0f172a">${esc(clipLabel)}</b>, which you are monitoring.
        The full two-page report is attached.
      </div>

      ${statRow}

      <table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="margin-top:16px;border-top:1px solid #e2e8f0">
        ${row("Survey block", clipLabel)}
        ${row("Assigned reviewer", ownerName || "unassigned")}
        ${row("Model", model)}
        ${row("Area analysed", areaLabel)}
        ${row("Completed", when)}
      </table>

      ${reportUrl ? `<div style="margin:22px 0 6px">
        <a href="${esc(reportUrl)}" style="display:inline-block;background:#0d9488;color:#fff;font-size:13px;font-weight:700;text-decoration:none;padding:11px 22px;border-radius:6px">Download the report</a>
        <div style="font-size:10px;color:#94a3b8;margin-top:7px">Hosted link valid for 7 days. The attached PDF does not expire.</div>
      </div>` : ""}

      ${prodRows ? `<div style="margin-top:22px">
        <div style="font-size:10px;letter-spacing:.7px;color:#64748b;text-transform:uppercase;font-weight:700;margin-bottom:4px">Result data</div>
        <table role="presentation" width="100%" cellpadding="0" cellspacing="0">${prodRows}</table>
      </div>` : ""}

      ${note ? `<div style="margin-top:20px;padding:12px 14px;background:#f8fafc;border-left:3px solid #2dd4bf;border-radius:4px;font-size:12px;color:#334155">${esc(note)}</div>` : ""}
    </td></tr>

    <tr><td style="padding:16px 26px;background:#f8fafc;border-top:1px solid #e2e8f0">
      <div style="font-size:10px;color:#94a3b8;line-height:1.6">
        Sent automatically by the Urbanly platform. <b>This mailbox is not monitored — please do not reply.</b><br>
        Yantrikaran Innovations Pvt. Ltd. · DPIIT DIPP207681 · yantrikaran.com
      </div>
    </td></tr>
  </table>
</td></tr></table></body></html>`;
}

/* ── handler ───────────────────────────────────────────────────────────── */
export default async function handler(req, res) {
    const origin = req.headers.origin || "";
    if (ALLOWED_ORIGINS.includes(origin)) {
        res.setHeader("Access-Control-Allow-Origin", origin);
        res.setHeader("Vary", "Origin");
        res.setHeader("Access-Control-Allow-Headers", "content-type, x-operator-token");
        res.setHeader("Access-Control-Allow-Methods", "POST, OPTIONS");
    }
    if (req.method === "OPTIONS") return res.status(204).end();
    if (req.method !== "POST") return res.status(405).json({ error: "POST only" });

    if (origin && !ALLOWED_ORIGINS.includes(origin)) {
        return res.status(403).json({ error: "origin not allowed" });
    }

    const token = process.env.REPORT_SEND_TOKEN;
    if (token && req.headers["x-operator-token"] !== token) {
        return res.status(401).json({ error: "operator token missing or wrong" });
    }

    const ip = String(req.headers["x-forwarded-for"] || "").split(",")[0].trim() || "unknown";
    if (throttled(ip)) return res.status(429).json({ error: "too many sends — wait a minute" });

    const apiKey = process.env.RESEND_API_KEY;
    if (!apiKey) return res.status(503).json({ error: "RESEND_API_KEY is not configured on this deployment" });

    let body = req.body;
    if (typeof body === "string") { try { body = JSON.parse(body); } catch { return res.status(400).json({ error: "bad JSON" }); } }
    if (!body || typeof body !== "object") return res.status(400).json({ error: "missing body" });

    const {
        clip = null, runId = "", model = "Model run", title, when, areaLabel = "—",
        note = "", stats = [], files = [], to: toOverride = "", reportFilename = "report.pdf",
    } = body;

    /* recipient: an explicit address wins, else the roster, else admin alone.
       The roster is the one the admin console edits, which falls back to the
       CLIP_OWNERS environment variable until something has been saved. */
    const roster = await loadRoster();
    const adminList = roster.admins.length ? roster.admins
        : cleanEmails(process.env.ADMIN_EMAIL || "contact@yantrikaran.com");
    const admin = adminList[0];
    const from = process.env.NOREPLY_EMAIL || "noreply@yantrikaran.com";
    const { name: ownerName, emails: assigned } = recipientsFor(roster, clip);
    const override = cleanEmails(toOverride);
    const to = override.length ? override : assigned;

    if (!to.length && !adminList.length) {
        return res.status(400).json({ error: "no recipient: this block has no reviewer and no admin address is set" });
    }
    // Admin is always copied. If the block has no reviewer the report still
    // goes out — to the admin as the primary — rather than being dropped.
    const finalTo = to.length ? to : adminList;
    const cc = to.length ? adminList.filter((a) => !finalTo.includes(a)) : [];

    /* files: [{ name, kind, label, contentType, base64 }] */
    if (!Array.isArray(files) || !files.length) return res.status(400).json({ error: "no files to send" });
    const total = files.reduce((s, f) => s + (f?.base64?.length || 0), 0);
    if (total * 0.75 > MAX_BODY_BYTES) return res.status(413).json({ error: "payload too large" });

    /* Checked here — after the request is known to be well formed, before
       anything is uploaded or sent, so a malformed probe cannot burn quota. */
    const quota = await takeQuota(Number(roster.settings?.dailyCap) || 100);
    if (!quota.allowed) {
        return res.status(429).json({
            error: `daily send limit reached (${quota.cap} reports). It resets at midnight UTC — `
                 + `raise the cap on the admin console if this is legitimate traffic.`,
        });
    }

    const stamp = new Date().toISOString().replace(/[:.]/g, "-");
    const folder = `${REPORT_PREFIX}${stamp}_${String(runId || "run").replace(/[^\w.-]/g, "")}/`;
    const r2 = r2Config();

    const products = [];
    let attachBudget = MAX_TOTAL_ATTACH_BYTES;
    let reportUrl = null;

    for (const f of files) {
        if (!f?.base64 || !f?.name) continue;
        const buf = Buffer.from(f.base64, "base64");
        const isReport = f.kind === "report";

        let url = null;
        if (r2.ok) {
            try {
                const key = folder + f.name;
                await putObject(key, buf, f.contentType || "application/octet-stream");
                url = presignGet(key, 7 * 24 * 3600, { filename: f.name });
            } catch (e) {
                // Hosting is the nice-to-have; the attachment is the deliverable.
                console.error("R2 upload failed", f.name, e?.message);
            }
        }
        if (isReport) reportUrl = url;

        // The report is always attached. Data exports are attached while
        // there is room, and otherwise travel as a link — which is the whole
        // reason every file is uploaded whether it is attached or not.
        const fits = buf.length <= MAX_ATTACH_BYTES && buf.length <= attachBudget;
        const attached = isReport || fits;
        if (attached) attachBudget -= buf.length;

        products.push({
            label: f.label || f.name, kind: f.kind || "data", bytes: buf.length,
            url, attached, name: f.name, base64: attached ? f.base64 : null,
        });
    }

    if (!products.length) return res.status(400).json({ error: "nothing could be prepared for sending" });

    const subject = `${title || model} — ${body.clipLabel || clip || "survey area"}`
        + (ownerName ? ` · ${ownerName}` : "");

    const payload = {
        from: `${FROM_NAME} <${from}>`,
        to: finalTo,
        ...(cc.length ? { cc } : {}),
        reply_to: admin,     // a reply reaches the org, not a dead mailbox
        subject,
        html: html({
            title: title || `${model} result`,
            clipLabel: body.clipLabel || clip || "the survey area",
            ownerName, model, when: when || new Date().toUTCString(),
            stats, products, reportUrl, note, areaLabel,
        }),
        attachments: products.filter((p) => p.base64).map((p) => ({ filename: p.name, content: p.base64 })),
    };

    let sent;
    try {
        const r = await fetch("https://api.resend.com/emails", {
            method: "POST",
            headers: { authorization: `Bearer ${apiKey}`, "content-type": "application/json" },
            body: JSON.stringify(payload),
        });
        sent = await r.json().catch(() => ({}));
        if (!r.ok) return res.status(502).json({ error: sent?.message || `Resend returned ${r.status}`, detail: sent });
    } catch (e) {
        return res.status(502).json({ error: `could not reach Resend: ${e.message}` });
    }

    /* Housekeeping: keep only the newest N bundles. Never allowed to fail the
       send — the mail has already gone out by this point. */
    let pruned = null;
    if (r2.ok) {
        try { pruned = await pruneReports(Number(roster.settings?.keepReports) || 10); }
        catch (e) { console.error("prune failed", e?.message); }
    }

    return res.status(200).json({
        ok: true,
        id: sent?.id || null,
        to: finalTo,
        cc,
        reportUrl,
        products: products.map(({ base64, ...p }) => p),
        pruned: pruned ? { kept: pruned.kept, removed: pruned.deleted.length } : null,
    });
}

export const config = { api: { bodyParser: { sizeLimit: "40mb" } } };
