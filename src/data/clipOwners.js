/*
 * Who is responsible for which Ongole survey block.
 *
 * The drone survey is cut into 24 clips and each one is assigned to a person
 * to review and monitor. When a model finishes over an area, the result is
 * mailed to whoever owns the block the area falls in.
 *
 * NOTE ON ADDRESSES — deliberately absent.
 *
 * This repository is public and so is the deployed bundle, so a real email
 * address written here would be published twice over: once on GitHub and
 * again in the JavaScript every visitor downloads. Address harvesting off
 * public repos is routine, and these are personal Gmail accounts belonging to
 * named people, not role accounts we control.
 *
 * So the roster below carries names only. The addresses live in the
 * CLIP_OWNERS environment variable on the server, read by api/send-report.js
 * at send time and never sent to the browser. The panel shows the owner's
 * name and a masked hint; the operator can still type a different address by
 * hand, which overrides the lookup for that one send.
 *
 * To change who owns a block, edit CLIP_OWNERS on the server — the shape is
 * documented in api/send-report.js. The names here are for display, and a
 * block with no name is simply shown as unassigned.
 */

/** clip id -> display name of the reviewer who owns it. */
export const CLIP_OWNERS = {
    clip_06: "Kapil Gangwar",
    clip_13: "Ashit Rai",
};

/** Every block in the survey, so the picker can offer all of them. */
export const ALL_CLIPS = Array.from({ length: 24 }, (_, i) => `clip_${String(i + 1).padStart(2, "0")}`);

/** Human label for a clip id: "clip_13" -> "Clip 13". */
export const clipLabel = (id) => (id ? `Clip ${String(id).replace(/^clip_0?/, "")}` : "—");

/** Display name of whoever owns a block, or null when nobody does. */
export const ownerOf = (clip) => CLIP_OWNERS[clip] || null;
