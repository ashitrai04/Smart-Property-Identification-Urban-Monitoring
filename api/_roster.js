/*
 * Who reviews which survey block — the editable copy.
 *
 * This started life as the CLIP_OWNERS environment variable, which meant a
 * change to who receives a block's reports needed a redeploy and someone with
 * Vercel access. The team asked to edit it themselves, so the live roster
 * lives in R2 and the environment variable is only the seed used the first
 * time, before anything has been saved.
 *
 * Addresses still never reach the browser. The console is served masked
 * addresses and sends back whole ones only when a person types a new one, so
 * the list of the team's personal inboxes is not something a visitor can read
 * out of the page.
 */
import { putObject, r2Request } from "./_r2.js";

export const ROSTER_KEY = "runtime/clip_roster.json";

const EMAIL_RE = /^[^\s@,;]+@[^\s@,;]+\.[^\s@,;]+$/;

export const cleanEmails = (v) =>
    [...new Set(
        (Array.isArray(v) ? v : String(v || "").split(/[,;\n]/))
            .map((s) => String(s).trim())
            .filter((s) => EMAIL_RE.test(s))
    )];

/** The seed from the environment, in the shape the live roster uses. */
function seed() {
    let clips = {};
    try {
        const raw = JSON.parse(process.env.CLIP_OWNERS || "{}");
        for (const [k, v] of Object.entries(raw)) {
            clips[k] = { name: v?.name || "", emails: cleanEmails(v?.email || v?.emails) };
        }
    } catch { clips = {}; }
    return {
        clips,
        admins: cleanEmails(process.env.ADMIN_EMAIL || "contact@yantrikaran.com"),
        settings: {
            dailyCap: Number(process.env.REPORT_DAILY_CAP || 100),
            keepReports: Number(process.env.REPORT_KEEP || 10),
        },
        updated: null,
        updatedBy: null,
        source: "environment",
    };
}

/** The live roster: what was saved, or the environment seed if nothing was. */
export async function loadRoster() {
    try {
        const res = await r2Request({ method: "GET", key: ROSTER_KEY });
        if (res.ok) {
            const j = JSON.parse(await res.text());
            if (j && typeof j === "object" && j.clips) {
                return {
                    clips: j.clips || {},
                    admins: cleanEmails(j.admins),
                    settings: {
                        dailyCap: Number(j.settings?.dailyCap ?? 100),
                        keepReports: Number(j.settings?.keepReports ?? 10),
                    },
                    updated: j.updated || null,
                    updatedBy: j.updatedBy || null,
                    source: "saved",
                };
            }
        }
    } catch { /* fall through to the seed */ }
    return seed();
}

export async function saveRoster(roster, by) {
    const clean = {
        clips: {},
        admins: cleanEmails(roster.admins),
        settings: {
            // Bounded deliberately: these are typed into a web form, and a
            // stray keystroke should not uncap the mail or wipe the archive.
            dailyCap: Math.max(1, Math.min(1000, Number(roster.settings?.dailyCap) || 100)),
            keepReports: Math.max(1, Math.min(200, Number(roster.settings?.keepReports) || 10)),
        },
        updated: Date.now(),
        updatedBy: by || null,
    };
    for (const [clip, v] of Object.entries(roster.clips || {})) {
        if (!/^clip_\d{2}$/.test(clip)) continue;          // only real block ids
        const emails = cleanEmails(v?.emails);
        const name = String(v?.name || "").slice(0, 80);
        // A row with neither a name nor an address is a deletion, not an entry.
        if (!emails.length && !name) continue;
        clean.clips[clip] = { name, emails };
    }
    await putObject(ROSTER_KEY, Buffer.from(JSON.stringify(clean)), "application/json");
    return clean;
}

/** Everyone a report for this block should reach. */
export function recipientsFor(roster, clip) {
    const entry = clip ? roster.clips?.[clip] : null;
    return { name: entry?.name || null, emails: cleanEmails(entry?.emails) };
}

/**
 * A plain-language diff, for the note the admin is sent after every change.
 *
 * Written as sentences rather than a JSON dump because the point is that
 * somebody reads it and notices if it was not them.
 */
export function describeChange(before, after) {
    const lines = [];
    const clips = new Set([...Object.keys(before.clips || {}), ...Object.keys(after.clips || {})]);
    for (const c of [...clips].sort()) {
        const a = before.clips?.[c], b = after.clips?.[c];
        const ae = (a?.emails || []).join(", "), be = (b?.emails || []).join(", ");
        if (!a && b) lines.push(`${c}: assigned to ${b.name || "unnamed"} (${be || "no address"})`);
        else if (a && !b) lines.push(`${c}: assignment removed (was ${a.name || "unnamed"})`);
        else if (a && b && (a.name !== b.name || ae !== be)) {
            lines.push(`${c}: ${a.name || "unnamed"} (${ae || "none"}) -> ${b.name || "unnamed"} (${be || "none"})`);
        }
    }
    const aa = (before.admins || []).join(", "), ba = (after.admins || []).join(", ");
    if (aa !== ba) lines.push(`Admin copy list: ${aa || "none"} -> ${ba || "none"}`);
    if (before.settings?.dailyCap !== after.settings?.dailyCap) {
        lines.push(`Daily send cap: ${before.settings?.dailyCap} -> ${after.settings?.dailyCap}`);
    }
    if (before.settings?.keepReports !== after.settings?.keepReports) {
        lines.push(`Reports kept: ${before.settings?.keepReports} -> ${after.settings?.keepReports}`);
    }
    return lines;
}
