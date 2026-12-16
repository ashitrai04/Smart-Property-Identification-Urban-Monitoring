/*
 * The two-page run report that goes out with the result email.
 *
 * Built client-side, because this is the only place the evidence exists: the
 * map on screen is already showing the model's output over the imagery at the
 * right zoom, and photographing it is both cheaper and more honest than
 * re-rendering it on a server from the geometry. What the reviewer opens is
 * what the operator saw.
 *
 * Two pages is a hard limit, not a target. A block reviewer gets one of these
 * per run, and the moment it becomes a document that has to be read rather
 * than scanned it stops being read at all. Everything that does not fit is
 * either in the attached data export or is not worth sending.
 *
 * Layout is drawn by hand rather than through autoTable so the page count is
 * deterministic — an automatic table that flows onto a third page would break
 * the one rule this document has.
 */
import { jsPDF } from "jspdf";

/* ── page geometry, in points (A4 = 595.3 x 841.9) ─────────────────────── */
export const PW = 595.3;
export const PH = 841.9;
export const M = 42;                 // outer margin
export const CW = PW - M * 2;        // content width

/* ── palette ───────────────────────────────────────────────────────────────
   Taken from the application's own tokens so a report and the screen it came
   from read as one system, then darkened for paper: --signal #2DD4BF is a
   glow on a near-black UI and far too light on white, so the print accent is
   the same hue brought down to a legible weight. */
export const NAVY = [20, 20, 55];        // logo ground, headings
export const TEAL = [13, 148, 136];      // print-weight accent
export const TEAL_LT = [236, 253, 250];  // tinted tile ground
export const INK = [30, 41, 59];
export const MUTED = [100, 116, 139];
export const DIM = [148, 163, 184];
export const HAIR = [226, 232, 240];
export const CARD = [244, 247, 250];
export const WHITE = [255, 255, 255];
export const OK = [22, 163, 74];
export const OK_LT = [240, 253, 244];
export const WARN = [180, 83, 9];
export const WARN_LT = [255, 247, 237];
export const BAD = [190, 46, 46];
export const BAD_LT = [254, 242, 242];

export const TONE = {
    ok: [OK, OK_LT],
    warn: [WARN, WARN_LT],
    bad: [BAD, BAD_LT],
    info: [TEAL, TEAL_LT],
    plain: [INK, CARD],
};

/* ── small helpers ─────────────────────────────────────────────────────── */
const n0 = (v) => (Number.isFinite(+v) ? Math.round(+v).toLocaleString("en-IN") : "—");
const n1 = (v) => (Number.isFinite(+v) ? (+v).toFixed(1) : "—");
const n2 = (v) => (Number.isFinite(+v) ? (+v).toFixed(2) : "—");

/** Area in the unit a surveyor would actually say it in. */
export function fmtArea(m2) {
    if (!Number.isFinite(+m2) || +m2 <= 0) return "—";
    const v = +m2;
    if (v >= 1e6) return `${n2(v / 1e6)} km²`;
    if (v >= 1e4) return `${n2(v / 1e4)} ha`;
    return `${n0(v)} m²`;
}

const dateLine = (d) =>
    d.toLocaleString("en-IN", {
        day: "2-digit", month: "short", year: "numeric",
        hour: "2-digit", minute: "2-digit", hour12: true,
    });

/*
 * Make a string safe for jsPDF's built-in fonts.
 *
 * Those fonts are encoded WinAnsi (CP1252). Hand one a character outside it —
 * an arrow, a true minus, a rupee sign — and jsPDF does not warn or drop it:
 * it silently re-encodes the WHOLE string as UTF-16 and draws it with
 * different metrics. The visible result is a line of mojibake roughly 60%
 * wider than getTextWidth() just predicted, which then overprints whatever
 * sits in the next column — and since getTextWidth still reports the narrow
 * figure, every width check and truncation guard upstream passes happily.
 *
 * Verified broken: U+2192 arrow, U+2212 minus, U+2265 ge, U+20B9 rupee.
 * Verified fine:   … — – ² · × ° (all CP1252).
 *
 * So everything drawn goes through here. Known characters are transliterated
 * to something that means the same thing; anything else above Latin-1 that is
 * not in the CP1252 extras is dropped rather than allowed to corrupt a line.
 */
const SUBS = [
    [/[→➡➔]/g, "->"], [/[←]/g, "<-"],
    [/−/g, "-"], [/≥/g, ">="], [/≤/g, "<="], [/≠/g, "!="],
    [/₹/g, "Rs "], [/ /g, " "],
];
// The CP1252 0x80-0x9F block, which IS available despite sitting above Latin-1.
const CP1252_EXTRAS = new Set([..."€‚ƒ„…†‡ˆ‰Š‹ŒŽ‘’“”•–—˜™š›œžŸ"]);

export function pdfSafe(s) {
    let out = String(s ?? "");
    for (const [re, to] of SUBS) out = out.replace(re, to);
    return out.replace(/[^\u0000-ÿ]/g, (c) => (CP1252_EXTRAS.has(c) ? c : ""));
}

/* ── drawing primitives ────────────────────────────────────────────────── */
export function text(doc, s, x, y, { size = 9, bold = false, colour = INK, align = "left", spacing = 0 } = {}) {
    s = pdfSafe(s);
    doc.setFont("helvetica", bold ? "bold" : "normal");
    doc.setFontSize(size);
    doc.setTextColor(...colour);
    if (spacing) doc.setCharSpace(spacing);
    doc.text(String(s ?? ""), x, y, { align });
    if (spacing) doc.setCharSpace(0);
}

/**
 * Draw a string so that it cannot run past `w`.
 *
 * Shrinks a point at a time to a floor, then clips with an ellipsis. A report
 * is generated from live data nobody previewed, so a long value has to fail
 * by becoming smaller or shorter — never by printing across the next column,
 * which is how two readable fields become one unreadable one.
 */
export function fitText(doc, s, x, y, w, { size = 9.5, bold = false, colour = INK, min = 6.4, align = "left" } = {}) {
    doc.setFont("helvetica", bold ? "bold" : "normal");
    let sz = size;
    let str = pdfSafe(s ?? "—");
    doc.setFontSize(sz);
    while (doc.getTextWidth(str) > w && sz > min) { sz -= 0.5; doc.setFontSize(sz); }
    if (doc.getTextWidth(str) > w) {
        while (str.length > 1 && doc.getTextWidth(str + "…") > w) str = str.slice(0, -1);
        str += "…";
    }
    doc.setTextColor(...colour);
    doc.text(str, align === "right" ? x + w : x, y, { align });
    return sz;
}

/** A section heading: small, bold, letterspaced, with the space above it. */
export function heading(doc, s, y) {
    text(doc, String(s).toUpperCase(), M, y, { size: 9.5, bold: true, colour: NAVY, spacing: 0.7 });
    return y + 12;
}

export function rule(doc, y, colour = HAIR, w = 0.6) {
    doc.setDrawColor(...colour);
    doc.setLineWidth(w);
    doc.line(M, y, M + CW, y);
}

/** Rounded filled block. */
export function panel(doc, x, y, w, h, fill = CARD, r = 4, stroke = null) {
    doc.setFillColor(...fill);
    if (stroke) { doc.setDrawColor(...stroke); doc.setLineWidth(0.6); doc.roundedRect(x, y, w, h, r, r, "FD"); }
    else doc.roundedRect(x, y, w, h, r, r, "F");
}

/** A coloured status pill with its label centred. */
export function pill(doc, s, x, y, { tone = "info", pad = 5, size = 7.5 } = {}) {
    const [fg, bg] = TONE[tone] || TONE.info;
    doc.setFont("helvetica", "bold");
    doc.setFontSize(size);
    const w = doc.getTextWidth(pdfSafe(s)) + pad * 2;
    panel(doc, x, y - 7.2, w, 11.5, bg, 5.5);
    text(doc, s, x + pad, y, { size, bold: true, colour: fg });
    return w;
}

/* ── header and footer ─────────────────────────────────────────────────── */
export function header(doc, { title, subtitle, generatedAt, logo }) {
    let y = M;

    if (logo) {
        // The mark is a rounded dark tile; drawn at 30pt it still reads at
        // print size and leaves the title room to breathe.
        try { doc.addImage(logo, "PNG", M, y - 4, 30, 30); } catch { /* logo is optional */ }
    }
    const tx = logo ? M + 40 : M;

    text(doc, "YANTRIKARAN INNOVATIONS PVT LTD", tx, y + 7, {
        size: 8, bold: true, colour: NAVY, spacing: 0.9,
    });
    text(doc, "Urbanly · geospatial AI survey platform", tx, y + 18, { size: 7.5, colour: MUTED });

    text(doc, dateLine(generatedAt), M + CW, y + 7, { size: 7.5, colour: MUTED, align: "right" });
    text(doc, "Automated report — no reply required", M + CW, y + 18, { size: 7, colour: DIM, align: "right" });

    y += 40;
    text(doc, String(title).toUpperCase(), M, y, { size: 13, bold: true, colour: NAVY, spacing: 1.1 });
    y += 11;
    if (subtitle) { text(doc, subtitle, M, y, { size: 8.5, colour: MUTED }); y += 7; }

    // Accent rule: a short teal lead-in against a full navy hairline, so the
    // eye starts at the left margin where the content does.
    y += 5;
    doc.setDrawColor(...NAVY); doc.setLineWidth(1.6); doc.line(M, y, M + CW, y);
    doc.setDrawColor(...TEAL); doc.setLineWidth(1.6); doc.line(M, y, M + 64, y);
    return y + 18;
}

export function footer(doc, page, pages, { runId }) {
    const y = PH - 30;
    doc.setDrawColor(...HAIR); doc.setLineWidth(0.6); doc.line(M, y, M + CW, y);
    text(doc, "Yantrikaran Innovations Pvt. Ltd. · DPIIT DIPP207681 · yantrikaran.com",
         M, y + 12, { size: 6.8, colour: DIM });
    text(doc, `Run ${runId || "—"}`, PW / 2, y + 12, { size: 6.8, colour: DIM, align: "center" });
    text(doc, `Page ${page} of ${pages}`, M + CW, y + 12, { size: 6.8, colour: DIM, align: "right" });
}

/* ── blocks ────────────────────────────────────────────────────────────── */

/** The grey "who / what / where" card. Pairs laid out in a fixed grid. */
export function profileCard(doc, y, pairs) {
    const cols = 3;
    const rows = Math.ceil(pairs.length / cols);
    const h = 14 + rows * 30;
    panel(doc, M, y, CW, h, CARD, 5);

    const colW = (CW - 32) / cols;
    const gutter = 12;                       // keeps a long value off its neighbour
    pairs.forEach((p, i) => {
        const cx = M + 16 + (i % cols) * colW;
        const cy = y + 26 + Math.floor(i / cols) * 30;
        text(doc, String(p.k).toUpperCase(), cx, cy - 10, { size: 6.6, bold: true, colour: MUTED, spacing: 0.5 });
        fitText(doc, p.v ?? "—", cx, cy, colW - gutter, {
            size: p.big ? 11 : 9.5, bold: true, colour: p.colour || INK,
        });
    });
    return y + h + 16;
}

/** The row of tinted metric tiles. Four across; fewer simply stretch. */
export function kpiRow(doc, y, kpis) {
    const items = kpis.slice(0, 4);
    if (!items.length) return y;
    const gap = 9;
    const w = (CW - gap * (items.length - 1)) / items.length;
    const h = 46;
    items.forEach((k, i) => {
        const x = M + i * (w + gap);
        const [fg, bg] = TONE[k.tone] || TONE.info;
        panel(doc, x, y, w, h, bg, 4);
        text(doc, String(k.label).toUpperCase(), x + 10, y + 15, {
            size: 6.4, bold: true, colour: MUTED, spacing: 0.4,
        });
        text(doc, k.value ?? "—", x + 10, y + 33, { size: 14, bold: true, colour: fg });
        // No unit against a missing value: "— m" reads as a measurement of
        // nothing rather than as "not measured".
        if (k.unit && k.value != null && String(k.value) !== "—") {
            doc.setFont("helvetica", "bold"); doc.setFontSize(14);
            const vw = doc.getTextWidth(pdfSafe(k.value ?? "—"));
            text(doc, k.unit, x + 10 + vw + 4, y + 33, { size: 7.5, bold: true, colour: fg });
        }
        if (k.note) text(doc, k.note, x + 10, y + 41, { size: 6.2, colour: DIM });
    });
    return y + h + 18;
}

/**
 * Evidence strip: the map as the operator saw it.
 *
 * One shot runs full width; two run side by side, which is what a before /
 * after comparison needs — the whole point of a change run is that the two
 * frames are seen together rather than one after the other.
 */
export function evidence(doc, y, shots, { height = 150 } = {}) {
    const live = shots.filter((s) => s?.dataUrl);
    if (!live.length) {
        panel(doc, M, y, CW, 34, CARD, 4);
        text(doc, "Map evidence could not be captured for this run — the result data below is unaffected.",
             M + 12, y + 21, { size: 8, colour: MUTED });
        return y + 48;
    }

    const cols = live.length >= 2 ? 2 : 1;
    const gap = 10;
    const w = (CW - gap * (cols - 1)) / cols;
    const h = cols === 2 ? height * 0.82 : height;

    live.slice(0, cols === 2 ? 2 : 1).forEach((s, i) => {
        const x = M + i * (w + gap);
        try { doc.addImage(s.dataUrl, "JPEG", x, y, w, h); } catch { /* skip a bad frame */ }
        doc.setDrawColor(...HAIR); doc.setLineWidth(0.7);
        doc.rect(x, y, w, h);
        if (s.caption) {
            // Caption sits on a translucent band inside the frame, so a tall
            // image does not cost another 12pt of page for its label.
            doc.setFillColor(255, 255, 255);
            doc.setGState(new doc.GState({ opacity: 0.88 }));
            doc.rect(x, y + h - 14, w, 14, "F");
            doc.setGState(new doc.GState({ opacity: 1 }));
            text(doc, s.caption, x + 6, y + h - 4.5, { size: 6.8, bold: true, colour: NAVY });
        }
    });
    return y + h + 16;
}

/**
 * The breakdown table, with an inline bar in the last column.
 *
 * The bar is the reason this is drawn by hand: a share column of bare
 * percentages makes the reader do the comparison, and a 90pt bar does it for
 * them at no cost in page space.
 */
export function table(doc, y, { columns, rows, barIndex = null, maxRows = 9 }) {
    const shown = rows.slice(0, maxRows);
    const widths = columns.map((c) => (c.w ?? 1));
    const total = widths.reduce((a, b) => a + b, 0);
    const xs = [];
    let acc = M;
    widths.forEach((w) => { xs.push(acc); acc += (w / total) * CW; });

    // Every cell is inset from its column edge. Without this a right-aligned
    // number ends exactly where the next column's bar begins, and the two
    // print on top of each other.
    const PAD = 10;
    const colW = (i) => (widths[i] / total) * CW;

    // header
    columns.forEach((c, i) => {
        const right = c.align === "right";
        text(doc, String(c.label).toUpperCase(), right ? xs[i] + colW(i) - PAD : xs[i],
             y, { size: 6.6, bold: true, colour: MUTED, spacing: 0.4, align: right ? "right" : "left" });
    });
    y += 5;
    rule(doc, y, HAIR, 0.8);
    y += 13;

    shown.forEach((r, ri) => {
        if (ri % 2 === 1) { doc.setFillColor(250, 251, 252); doc.rect(M, y - 9, CW, 17, "F"); }
        columns.forEach((c, i) => {
            const cell = r[i];
            const cx = xs[i];
            const cwi = colW(i);

            if (cell && typeof cell === "object" && cell.swatch) {
                // colour chip + label, for a class legend row
                const [rr, gg, bb] = cell.swatch;
                doc.setFillColor(rr, gg, bb);
                doc.setDrawColor(...HAIR); doc.setLineWidth(0.4);
                doc.roundedRect(cx, y - 6.5, 13, 8, 1.5, 1.5, "FD");
                fitText(doc, cell.label, cx + 18, y, cwi - 18 - PAD, { size: 8, colour: INK });
            } else if (cell && typeof cell === "object" && cell.pill) {
                pill(doc, cell.pill, cx, y, { tone: cell.tone || "info" });
            } else if (barIndex === i) {
                // A row the bar does not apply to (an "unchanged" line in a
                // change table) gets a dash, not a 0% bar — an empty bar reads
                // as "none of it" rather than "not applicable".
                if (cell == null || cell === false) {
                    text(doc, "—", cx, y, { size: 8, colour: DIM });
                } else {
                    const pct = Math.max(0, Math.min(100, Number(cell) || 0));
                    const bw = Math.min(cwi - 46, 92);
                    doc.setFillColor(...HAIR);
                    doc.roundedRect(cx, y - 5.5, bw, 6, 3, 3, "F");
                    doc.setFillColor(...TEAL);
                    doc.roundedRect(cx, y - 5.5, Math.max(2, (bw * pct) / 100), 6, 3, 3, "F");
                    text(doc, `${n1(pct)}%`, cx + bw + 7, y, { size: 7.5, bold: true, colour: INK });
                }
            } else {
                const right = c.align === "right";
                fitText(doc, cell ?? "—", right ? cx : cx, y, cwi - PAD, {
                    size: 8, colour: c.strong ? INK : MUTED, bold: !!c.strong,
                    align: right ? "right" : "left", min: 6.2,
                });
            }
        });
        y += 17;
    });

    if (rows.length > shown.length) {
        text(doc, `+ ${rows.length - shown.length} more in the attached data export`,
             M, y + 3, { size: 7, colour: DIM });
        y += 12;
    }
    return y + 6;
}

/** Wrapped body copy. Returns the y below it. */
export function para(doc, s, y, { size = 8.2, colour = MUTED, leading = 11.5 } = {}) {
    doc.setFont("helvetica", "normal");
    doc.setFontSize(size);
    const lines = doc.splitTextToSize(pdfSafe(s), CW);
    doc.setTextColor(...colour);
    lines.forEach((ln, i) => doc.text(ln, M, y + i * leading));
    return y + lines.length * leading;
}

/** The verdict band at the end: one status, one sentence. */
export function verdictBand(doc, y, { status, tone = "info", text: body }) {
    const [fg, bg] = TONE[tone] || TONE.info;
    doc.setFont("helvetica", "normal"); doc.setFontSize(8.2);
    const lines = doc.splitTextToSize(pdfSafe(body || ""), CW - 28);
    const h = 30 + lines.length * 11;
    panel(doc, M, y, CW, h, bg, 5);
    // left accent bar, so the band reads as a callout rather than a box
    doc.setFillColor(...fg);
    doc.roundedRect(M, y, 3.5, h, 2, 2, "F");
    text(doc, String(status).toUpperCase(), M + 14, y + 17, { size: 8.5, bold: true, colour: fg, spacing: 0.6 });
    doc.setTextColor(...INK);
    lines.forEach((ln, i) => doc.text(ln, M + 14, y + 31 + i * 11));
    return y + h + 16;
}

/** Two signature rules, as the reviewed-by / approved-by record. */
export function signoff(doc, y, { reviewer }) {
    const w = (CW - 40) / 2;
    [[M, `Reviewed by — ${reviewer || "block reviewer"}`], [M + w + 40, "Approved by — Executive Engineer"]]
        .forEach(([x, label]) => {
            doc.setDrawColor(...DIM); doc.setLineWidth(0.6);
            doc.line(x, y, x + w, y);
            text(doc, label, x, y + 10, { size: 7, colour: MUTED });
            text(doc, "Signature / date", x, y + 19, { size: 6.4, colour: DIM });
        });
    return y + 30;
}

/* ── the document ──────────────────────────────────────────────────────── */

/**
 * Build the report.
 *
 * @param {object} r  the shape produced by describeRun() in reportData.js
 * @returns {{doc: jsPDF, blob: Blob, filename: string}}
 */
export function buildRunReport(r) {
    const doc = new jsPDF({ unit: "pt", format: "a4", compress: true });
    const when = r.generatedAt ? new Date(r.generatedAt) : new Date();

    /* ── page 1 ── */
    let y = header(doc, {
        title: r.title || "Area model run report",
        subtitle: r.subtitle,
        generatedAt: when,
        logo: r.logo,
    });

    y = heading(doc, "Run profile", y);
    y = profileCard(doc, y, r.profile || []);

    if (r.kpis?.length) {
        y = heading(doc, "Result summary", y);
        y = kpiRow(doc, y, r.kpis);
    }

    /*
     * Evidence is sized to whatever the page has left after the breakdown,
     * rather than to a fixed height. These are aerial images being read for
     * detail — a reviewer is looking for the actual buildings behind the
     * numbers — so every spare point is worth more as picture than as the
     * block of white a fixed height was leaving at the foot of the page.
     */
    const nShots = (r.shots || []).filter((s) => s?.dataUrl).length;
    const tableRows = r.table?.rows?.length || 0;
    const tableH = tableRows ? 18 + 18 + Math.min(tableRows, 9) * 17 + 12 : 0;
    const bottom = PH - 56;

    if (nShots) {
        const headH = 12;
        const spare = bottom - (y + headH) - tableH - 16;
        const twoUp = nShots >= 2;
        // The cap keeps a single frame from becoming a poster, and the floor
        // keeps it legible when the table is long.
        const wide = twoUp ? (CW - 10) / 2 : CW;
        const natural = wide * 0.62;                      // the map pane's own aspect
        const h = Math.max(110, Math.min(twoUp ? natural : 240, spare / (twoUp ? 0.82 : 1)));
        y = heading(doc, r.evidenceTitle || "Evidence", y);
        y = evidence(doc, y, r.shots, { height: h });
    }

    // Whatever room is left goes to the breakdown; if there is not enough for
    // a header plus three rows it starts on page two rather than be orphaned.
    const roomLeft = bottom - y;
    const tableOnP1 = tableRows && roomLeft > 90;
    if (tableOnP1) {
        y = heading(doc, r.table.title || "Breakdown", y);
        y = table(doc, y, { ...r.table, maxRows: Math.max(3, Math.floor((roomLeft - 40) / 17)) });
    }

    /*
     * A second titled section, for a run that answers two questions.
     *
     * Building delineation is the case this exists for: how many buildings
     * there are and how tall they are were being averaged into one row of
     * tiles, so "376 buildings" sat beside "8.6 m mean" as though they were
     * the same measurement. They are not — the footprints come from the
     * imagery and the heights from a terrain surface that may not even cover
     * the area, and each deserves its own heading, its own tiles and its own
     * caveat.
     */
    const s2 = r.section2;
    const s2Rows = s2?.table?.rows?.length || 0;
    const s2Need = (s2 ? 12 + (s2.kpis?.length ? 64 : 0) + (s2Rows ? 18 + s2Rows * 17 + 12 : 0) + (s2.note ? 26 : 0) : 0);
    let s2Done = false;
    if (s2 && bottom - y > s2Need) {
        y = heading(doc, s2.title, y);
        if (s2.kpis?.length) y = kpiRow(doc, y, s2.kpis);
        if (s2Rows) y = table(doc, y, s2.table);
        if (s2.note) y = para(doc, s2.note, y, { size: 7.6, colour: DIM }) + 10;
        s2Done = true;
    }

    /*
     * The method note fills whatever page one has left.
     *
     * Two-up aerial frames cannot grow past their own aspect ratio without
     * stretching the ground, so on a short run the page would otherwise end a
     * third of the way up. Prose is the one element that can move freely
     * between the pages, so it goes wherever the gap is.
     */
    let methodDone = false;
    if (r.method) {
        doc.setFont("helvetica", "normal"); doc.setFontSize(8.2);
        const need = doc.splitTextToSize(pdfSafe(r.method), CW).length * 11.5 + 18;
        if (bottom - y > need + 10) {
            y = heading(doc, "Method and confidence", y);
            y = para(doc, r.method, y);
            methodDone = true;
        }
    }

    /* ── page 2 ── */
    doc.addPage();
    let y2 = header(doc, {
        title: r.title || "Area model run report",
        subtitle: `${r.subtitle || ""}${r.subtitle ? " · " : ""}continued`,
        generatedAt: when,
        logo: r.logo,
    });

    if (tableRows && !tableOnP1) {
        y2 = heading(doc, r.table.title || "Breakdown", y2);
        y2 = table(doc, y2, r.table);
    }

    if (s2 && !s2Done) {
        y2 = heading(doc, s2.title, y2);
        if (s2.kpis?.length) y2 = kpiRow(doc, y2, s2.kpis);
        if (s2Rows) y2 = table(doc, y2, s2.table);
        if (s2.note) y2 = para(doc, s2.note, y2, { size: 7.6, colour: DIM }) + 10;
    }

    if (r.extraShot?.dataUrl) {
        y2 = heading(doc, r.extraShot.title || "Change overlay", y2);
        // Full width, true aspect — this is the frame the finding is read off.
        y2 = evidence(doc, y2, [r.extraShot], { height: Math.min(300, CW * 0.52) });
    }

    if (r.method && !methodDone) {
        y2 = heading(doc, "Method and confidence", y2);
        y2 = para(doc, r.method, y2) + 14;
    }

    if (r.verdict) {
        y2 = heading(doc, "Assessment", y2);
        y2 = verdictBand(doc, y2, r.verdict);
    }

    if (r.note) {
        y2 = para(doc, r.note, y2, { size: 7.6, colour: DIM }) + 12;
    }

    // Sign-off is pinned to the foot of the page: a floating signature line
    // halfway up a short report looks like the document was cut off.
    signoff(doc, Math.max(y2 + 10, PH - 118), { reviewer: r.reviewer });

    /* ── chrome ── */
    const pages = doc.getNumberOfPages();
    for (let p = 1; p <= pages; p++) { doc.setPage(p); footer(doc, p, pages, { runId: r.runId }); }

    const filename = r.filename || `urbanly_run_${r.runId || "report"}.pdf`;
    return { doc, blob: doc.output("blob"), filename };
}

/** Load the company mark once, as a data URL for jsPDF. */
let logoCache = null;
export function loadLogo() {
    if (logoCache) return Promise.resolve(logoCache);
    return fetch("/yi.png")
        .then((r) => (r.ok ? r.blob() : null))
        .then((b) => (b ? new Promise((res) => {
            const fr = new FileReader();
            fr.onload = () => res(fr.result);
            fr.onerror = () => res(null);
            fr.readAsDataURL(b);
        }) : null))
        .then((d) => { logoCache = d; return d; })
        .catch(() => null);
}
