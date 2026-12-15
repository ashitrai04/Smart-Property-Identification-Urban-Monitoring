"""Building change and vegetation change, from the land-cover model's classes.

Both used to run on the older five-class segmentation network. They now run
the same way water change does: the land-cover model is run on each epoch
over one shared grid, the target class is differenced, and what REPLACED it
decides the verdict. One model, one grid, one set of filters - so the three
change products agree with each other and with the land-cover map they came
from, which they could not when a separate network drew the masks.

Nothing new is trained. The gain here is not accuracy for its own sake: it
is that "a building went" and "a building was replaced by road" stop being
the same finding, exactly as encroachment and recession separate for water.

The machinery is waterchange.compare(), which is target-agnostic; this module
only supplies which classes are the target, which replacements count as
built-over, and what each outcome is called on screen.
"""
import os
import time

import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile

import landcover as lc
import waterchange as wc

router = APIRouter(prefix="/classchange", tags=["classchange"])

# Same integer meanings as waterchange, so one renderer and one legend path
# serve all three products.
NONE, RETAINED, ENCROACHED, RECEDED, GAINED, LOST_OTHER = 0, 1, 2, 3, 4, 5


def _hex2rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


TARGETS = {
    # ── buildings ───────────────────────────────────────────────────────
    # "Encroached" here means the footprint became road or other developed
    # ground - a demolition that was built over rather than left open.
    "building": {
        "label": "Building change",
        "target": ("building",),
        "built": ("road", "developed"),
        "natural": ("bareland", "rangeland", "tree", "agriculture", "water"),
        "min_target_m2": float(os.environ.get("BUILDINGCHANGE_MIN_M2", "25")),
        "min_change_m2": float(os.environ.get("BUILDINGCHANGE_MIN_CHANGE_M2", "20")),
        "colours": {
            NONE:       ("no building",   "#000000",   0),
            RETAINED:   ("retained",      "#8B8FA3", 150),
            ENCROACHED: ("redeveloped",   "#E3000F", 235),
            RECEDED:    ("cleared",       "#FF8A00", 215),
            GAINED:     ("new",           "#00E5FF", 200),
            LOST_OTHER: ("gone_unclear",  "#A000A0", 200),
        },
        "labels": {
            NONE:       "Not built either year",
            RETAINED:   "Built in both years",
            ENCROACHED: "Replaced by road or hard standing",
            RECEDED:    "Demolished, now open ground",
            GAINED:     "New building",
            LOST_OTHER: "Building gone, cause unclear",
        },
        "notes": {
            RETAINED:   "a building stood on both dates",
            ENCROACHED: "a building stood earlier; the later date is road or developed ground",
            RECEDED:    "a building stood earlier; the later date is bare, scrub or crop",
            GAINED:     "no building earlier, a building on the later date",
            LOST_OTHER: "the building has gone, but what took its place is not clear",
        },
    },
    # ── green cover ─────────────────────────────────────────────────────
    # Tree, scrub and crop together: a field turned to scrub is not a loss of
    # green cover, and counting them separately would report it as one.
    "vegetation": {
        "label": "Vegetation change",
        "target": ("tree", "rangeland", "agriculture"),
        "built": ("building", "road", "developed"),
        "natural": ("bareland", "water"),
        "min_target_m2": float(os.environ.get("VEGCHANGE_MIN_M2", "100")),
        "min_change_m2": float(os.environ.get("VEGCHANGE_MIN_CHANGE_M2", "50")),
        "colours": {
            NONE:       ("no green",      "#000000",   0),
            RETAINED:   ("retained",      "#1F9D55", 150),
            ENCROACHED: ("built_over",    "#E3000F", 235),
            RECEDED:    ("bare",          "#FF8A00", 215),
            GAINED:     ("gained",        "#7CF08A", 205),
            LOST_OTHER: ("lost_unclear",  "#A000A0", 200),
        },
        "labels": {
            NONE:       "No green cover either year",
            RETAINED:   "Green in both years",
            ENCROACHED: "Green built over",
            RECEDED:    "Green now bare ground",
            GAINED:     "Green gained",
            LOST_OTHER: "Green gone, cause unclear",
        },
        "notes": {
            RETAINED:   "tree, scrub or crop on both dates",
            ENCROACHED: "green earlier; building, road or developed ground on the later date",
            RECEDED:    "green earlier; bare soil or water on the later date",
            GAINED:     "not green earlier, green on the later date",
            LOST_OTHER: "the green cover has gone, but what took its place is not clear",
        },
    },
}


def palette(kind):
    """uint8 RGB table for the change raster's colour map."""
    c = TARGETS[kind]["colours"]
    return np.array([_hex2rgb(c[i][1]) for i in sorted(c)], np.uint8)


def colormap(kind):
    c = TARGETS[kind]["colours"]
    return {i: (*_hex2rgb(c[i][1]), c[i][2]) for i in sorted(c)}


def names(kind):
    """Code names, in class order - the GeoPackage layer names."""
    c = TARGETS[kind]["colours"]
    return [c[i][0] for i in sorted(c) if i != NONE]


def compare(kind, lab_a, lab_b, px_area_m2, min_target_m2=None, min_change_m2=None):
    """Change map and per-class areas for one target, on two aligned epochs."""
    spec = TARGETS[kind]
    return wc.compare(
        lab_a, lab_b, px_area_m2,
        min_water_m2=spec["min_target_m2"] if min_target_m2 is None else float(min_target_m2),
        min_change_m2=spec["min_change_m2"] if min_change_m2 is None else float(min_change_m2),
        target=spec["target"], built=spec["built"], natural=spec["natural"])


def legend(kind, stats=None):
    """The key for this product, in the raster's own colours.

    Mirrors waterchange.legend so the webapp and the QGIS plugin need no
    special case: same shape, same field names, different words.
    """
    spec = TARGETS[kind]
    cls = (stats or {}).get("classes") or {}
    out = []
    for i in sorted(spec["colours"]):
        code, colour, alpha = spec["colours"][i]
        row = {"id": i, "name": code, "label": spec["labels"][i],
               "color": colour, "alpha": alpha,
               "note": spec["notes"].get(i, "")}
        if i != NONE:
            # The areas come from waterchange.compare(), which keys them by
            # ITS names for the outcomes ("gained", "encroached", ...), not
            # by the ones this module shows. Look them up by the shared class
            # index instead: keying by our own names silently matched only
            # "retained" and reported every real finding as absent.
            s = cls.get(wc.CHANGE[i][0]) or cls.get(code)
            if s:
                row.update(pixels=s.get("pixels"), area_m2=s.get("area_m2"),
                           area_ha=s.get("area_ha"))
        out.append(row)
    return out


def overlay(kind, rgb, chg, alpha=0.65):
    """Blend the change map over the later epoch, leaving unchanged ground alone."""
    pal = palette(kind)
    out = rgb.astype(np.float32).copy()
    col = pal[np.clip(chg, 0, len(pal) - 1)].astype(np.float32)
    m = (chg > 0)[..., None]
    return np.where(m, (1.0 - alpha) * out + alpha * col, out).astype(np.uint8)


@router.get("/health")
def health():
    return {"status": "ok", "kinds": sorted(TARGETS),
            "labels": {k: v["label"] for k, v in TARGETS.items()}}


@router.get("/{kind}/legend")
def kind_legend(kind: str):
    if kind not in TARGETS:
        raise HTTPException(404, "unknown change kind: %s" % kind)
    return {"kind": kind, "classes": legend(kind)}


@router.post("/{kind}/predict")
async def predict(
    kind: str,
    past: UploadFile = File(...),
    present: UploadFile = File(...),
    gsd: float = Form(0.0),
    min_target_m2: float = Form(0.0),
    min_change_m2: float = Form(0.0),
    want_overlay: bool = Form(True),
    preview_max: int = Form(2048),
):
    """Compare two uploaded images of the same ground for one target class.

    Deliberately the same shape as the water-change endpoint, because it is
    the same operation with a different subject: resample both onto one grid
    (the coarser of the two - upsampling the coarser epoch would invent
    detail and then report the invention as change), classify each, difference.
    """
    import base64
    import io

    import buildings as B
    from PIL import Image

    if kind not in TARGETS:
        raise HTTPException(404, "unknown change kind: %s" % kind)

    raw_a, raw_b = await past.read(), await present.read()
    img_a, gsd_a, _ = B._decode(raw_a, past.filename or "past")
    img_b, gsd_b, _ = B._decode(raw_b, present.filename or "present")
    g_a = gsd or gsd_a or 0.0
    g_b = gsd or gsd_b or 0.0
    if g_a <= 0 or g_b <= 0:
        raise HTTPException(400, "both images need a ground sample distance: send "
                                 "gsd=<metres per pixel>, or upload GeoTIFFs")

    work = max(g_a, g_b, lc.WORK_GSD)
    t0 = time.time()

    def to_grid(img, g):
        f = g / work
        if abs(f - 1.0) < 0.02:
            return img
        return cv2.resize(img, (max(64, int(round(img.shape[1] * f))),
                                max(64, int(round(img.shape[0] * f)))),
                          interpolation=cv2.INTER_AREA)

    a, b = to_grid(img_a, g_a), to_grid(img_b, g_b)
    h = min(a.shape[0], b.shape[0])
    w = min(a.shape[1], b.shape[1])
    if h < 64 or w < 64:
        raise HTTPException(400, "the two images do not overlap enough to compare")
    a, b = a[:h, :w], b[:h, :w]

    chg, stats = compare(kind, lc.classify(a), lc.classify(b), work * work,
                         min_target_m2 or None, min_change_m2 or None)
    stats["seconds"] = round(time.time() - t0, 1)
    stats["work_gsd_m"] = work
    stats["kind"] = kind

    out = {"ok": True, "model": "%schange" % kind, "kind": kind, "stats": stats,
           "classes": legend(kind, stats),
           "image": {"width": w, "height": h, "work_gsd": work,
                     "gsd_past": g_a, "gsd_present": g_b}}

    def _png64(arr, mode):
        buf = io.BytesIO()
        Image.fromarray(arr, mode=mode).save(buf, format="PNG", optimize=True)
        return base64.b64encode(buf.getvalue()).decode("ascii")

    # The change map is data and always comes back; the overlay is a picture.
    out["change_png"] = _png64(chg, "L")
    out["change_size"] = [int(w), int(h)]
    if want_overlay:
        ov = overlay(kind, b, chg)
        cap = max(256, int(preview_max)) if preview_max else 0
        if cap and max(ov.shape[:2]) > cap:
            s = cap / float(max(ov.shape[:2]))
            ov = cv2.resize(ov, (max(1, int(ov.shape[1] * s)), max(1, int(ov.shape[0] * s))),
                            interpolation=cv2.INTER_AREA)
        out["overlay_png"] = _png64(ov, "RGB")
    return out
