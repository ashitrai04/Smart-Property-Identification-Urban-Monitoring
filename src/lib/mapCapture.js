/*
 * Photograph the map, for the evidence pages of a run report.
 *
 * A WebGL canvas is normally cleared the moment the browser has composited
 * it, so calling toDataURL() at an arbitrary time hands back a blank frame.
 * The reliable moment is inside Mapbox's own render callback, which runs
 * before that clear — so each capture forces a repaint and reads the pixels
 * from within the resulting "render" event.
 *
 * Whether that works without `preserveDrawingBuffer: true` depends on the
 * browser, so the result is checked rather than trusted: a frame that comes
 * back blank is reported as a failure and the report simply leaves that
 * evidence slot out. A report with one missing picture is recoverable; a
 * report with a black rectangle labelled "detected buildings" is not.
 */

const BLANK_TIMEOUT_MS = 4000;

/** Has the map finished loading every tile currently in view? */
export function mapSettled(map, timeout = 6000) {
    return new Promise((resolve) => {
        if (!map) return resolve(false);
        let done = false;
        const finish = (v) => { if (!done) { done = true; clearTimeout(t); map.off("idle", onIdle); resolve(v); } };
        const onIdle = () => finish(true);
        // `idle` means no pending tiles and no animation. On a slow tunnel it
        // can take a while, so the wait is capped: a slightly incomplete
        // picture beats a report that never builds.
        const t = setTimeout(() => finish(false), timeout);
        try { if (map.loaded() && !map.isMoving()) { /* still wait one idle for tiles */ } map.once("idle", onIdle); }
        catch { finish(false); }
    });
}

/* Is this image all one colour? A capture that failed comes back uniformly
   black or transparent, which is indistinguishable from a legitimate frame
   by size alone. Sampling a sparse grid is enough to tell them apart and
   costs well under a millisecond. */
function looksBlank(canvas) {
    try {
        const ctx = canvas.getContext("2d");
        if (!ctx) return false;
        const { width: w, height: h } = canvas;
        if (!w || !h) return true;
        const step = Math.max(1, Math.floor(Math.min(w, h) / 24));
        let first = null;
        for (let y = step; y < h; y += step) {
            for (let x = step; x < w; x += step) {
                const d = ctx.getImageData(x, y, 1, 1).data;
                const key = `${d[0]},${d[1]},${d[2]},${d[3]}`;
                if (first === null) first = key;
                else if (key !== first) return false;
            }
        }
        return true;
    } catch {
        return false;   // tainted canvas etc. — assume it is real
    }
}

/**
 * Grab the current map view as a JPEG data URL.
 *
 * @returns {Promise<string|null>} data URL, or null if the frame could not
 *   be read or came back blank.
 */
export function captureMap(map, { quality = 0.82, maxWidth = 1400 } = {}) {
    return new Promise((resolve) => {
        if (!map) return resolve(null);
        let settled = false;
        const give = (v) => { if (!settled) { settled = true; clearTimeout(timer); resolve(v); } };
        const timer = setTimeout(() => give(null), BLANK_TIMEOUT_MS);

        const read = () => {
            try {
                const gl = map.getCanvas();
                if (!gl?.width || !gl?.height) return give(null);

                // Copy into a 2D canvas: it lets the frame be downscaled for
                // the PDF and sampled for blankness, neither of which can be
                // done on the WebGL canvas directly.
                const scale = Math.min(1, maxWidth / gl.width);
                const out = document.createElement("canvas");
                out.width = Math.round(gl.width * scale);
                out.height = Math.round(gl.height * scale);
                const ctx = out.getContext("2d", { willReadFrequently: true });
                // White underneath, so any transparency reads as paper rather
                // than as black once it is placed in the PDF.
                ctx.fillStyle = "#ffffff";
                ctx.fillRect(0, 0, out.width, out.height);
                ctx.drawImage(gl, 0, 0, out.width, out.height);

                if (looksBlank(out)) return give(null);
                give(out.toDataURL("image/jpeg", quality));
            } catch {
                give(null);
            }
        };

        try {
            map.once("render", read);
            map.triggerRepaint();
        } catch {
            give(null);
        }
    });
}

/**
 * Wait for the map to stop loading, then capture it.
 * The common case: "show me this layer state, then photograph it".
 */
export async function captureWhenReady(map, opts = {}) {
    await mapSettled(map, opts.timeout ?? 6000);
    return captureMap(map, opts);
}
