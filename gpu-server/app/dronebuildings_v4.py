"""Drone building delineation, Version 4 - the fine-tuned SAM 3.1 package.

The functions below are copied UNCHANGED from the package's
test_final_sam3.py: the FP16-backbone/FP32-head loader, the 1008 px window
forward pass, the dominant-angle and rectilinear/L-shape snapping, the
`crisp_gentle` CAD regulariser, Excess-Green vegetation rejection, the
five-crop zoom rescue with interior-border suppression, automatic un-merging
of coarse blocks, and strict zero-overlap resolution with the clipped-sliver
guard. Every threshold is the package's own.

They were lifted with `ast.get_source_segment`, not retyped, so they are
byte-identical to the delivered script - the same way the building-change
suite was ported (see ml/building-change-suite/README.md).

Only `extract_buildings()` at the bottom is this platform's. It does for a
drawn area what the package's `run_geotiff()` does for a whole orthomosaic:
resample the window to the resolution the checkpoint was trained at, tile it
into 1008 px clips on the package's own 896 px step, run the package
pipeline per clip, and resolve overlaps across clip seams with the package's
own cross-tile rule - then hand back polygons in the caller's pixel frame.

Two deliberate differences from the script, neither touching the model:

  * `bpe_path` is passed when building the model. SAM 3.1's text encoder
    needs the CLIP BPE vocabulary and the sam3 wheel does not ship it, so
    the server carries its own copy; without this the load dies with
    FileNotFoundError on a clean install. bldgchange_arch.py does the same.
  * The model is kept resident between jobs instead of being rebuilt per
    run, because this is a server and the checkpoint is 1.7 GB.

Measured by the package on 48 strictly unseen clips (3,594 ground-truth
buildings): F1@50 0.7544, precision 0.6972, recall 0.8219, pixel IoU 0.7527,
and zero overlapping pairs above 1 %. On the 16-clip dense subset the same
package scores the paired segmenter path at F1 0.5601 and zero-shot SAM 3.1
at 0.6775, against 0.7707 for this checkpoint.
"""
import glob
import os
import threading

import numpy as np
import cv2
import torch
import safetensors.torch
from shapely.geometry import Polygon, MultiPolygon, box as sbox
from shapely.affinity import rotate, translate
from shapely.strtree import STRtree

from sam3.model.data_misc import FindStage


def build_sam3_image_model(**kw):
    """The package's builder, with the BPE vocabulary filled in.

    The lifted `load_detector_low_mem` below calls `build_sam3_image_model`
    by this module-global name, exactly as it did in the package, where the
    name came from `from sam3.model_builder import build_sam3_image_model`.
    Binding it to this shim instead adds one argument and changes nothing
    else, which is why the loader could stay byte-identical.

    SAM 3.1's text encoder needs the CLIP BPE vocabulary. The sam3 wheel
    does not ship it - model_builder defaults to <site-packages>/assets/,
    empty on a clean install - so the server carries its own copy and the
    load would otherwise die with FileNotFoundError. Falls back to sam3's
    default if our copy is ever missing, rather than failing on the path.
    """
    from sam3.model_builder import build_sam3_image_model as _build
    if os.path.exists(BPE_VOCAB):
        kw.setdefault("bpe_path", BPE_VOCAB)
    return _build(**kw)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def _find_weights():
    """The checkpoint this node serves.

    DRONE_V4_WEIGHTS wins outright. Otherwise the newest of the known
    filenames that is actually present, because the nodes do not all carry
    the same one: a node given a retrained checkpoint keeps the training
    run's own name rather than being made to overwrite the earlier file,
    and health() reports which one answered. The last name is the fallback
    for the error message when none of them is there.
    """
    env = os.environ.get("DRONE_V4_WEIGHTS")
    if env:
        return env
    d = os.path.join(HERE, "weights", "sam3_drone_v4")
    names = ("sam3.1_ongole_full_best_fp16.safetensors",
             "sam3.1_ongole_drone_best_fp16.safetensors")
    here = [os.path.join(d, n) for n in names if os.path.exists(os.path.join(d, n))]
    if here:
        return max(here, key=os.path.getmtime)
    # Anything else dropped in that directory, newest first - so a checkpoint
    # named something we have not seen still gets served rather than ignored.
    loose = glob.glob(os.path.join(d, "*.safetensors"))
    if loose:
        return max(loose, key=os.path.getmtime)
    return os.path.join(d, names[0])


WEIGHTS = _find_weights()

# SAM 3.1's text encoder needs the CLIP BPE vocabulary; the wheel does not
# ship it. Same copy bldgchange_arch.py uses.
BPE_VOCAB = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "assets", "bpe_simple_vocab_16e6.txt.gz")

DEVICE = os.environ.get("SEG_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")

# The resolution the checkpoint was fine-tuned at: 0.12 m/px Ongole drone
# imagery, 1008 px clips. Running it at the platform's usual 0.125 m/px
# would be close, but the package's pixel thresholds (min_px 450, the 10 px
# border suppression, the 560 px crops) are all written at 0.12, so the
# window is resampled to that rather than the thresholds rescaled.
WORK_GSD = float(os.environ.get("DRONE_V4_GSD", "0.12"))
CLIP = 1008
# The package tiles run_geotiff() on a 896 px step, which leaves consecutive
# clips overlapping by CLIP - STEP = 112 px, 13.4 m at the trained resolution.
# A roof longer than that overlap can straddle the band where one clip ends
# before it does and the next starts after it began: both see a partial, and
# _resolve_across_clips keeps both halves, because it deduplicates and does
# not merge. Houses are shorter than 13.4 m and never hit it; a 60 m shed hits
# it at roughly two boundaries in five.
#
# Raising that overlap is NOT free, and it is not the default for a measured
# reason. On 273 m of Repalle, dropping the step to 633 (45 m of overlap) lost
# 28 of 348 normal buildings and changed the area of 68 more by over 5%, some
# by nearly 40%: the extra overlap yields more near-duplicate detections of
# one roof, and any pair overlapping at 18% or less goes down the
# subtract-rather-than-drop path above and gets nibbled instead of
# deduplicated. That test area held no roof over 45 m, so it paid the whole
# cost for none of the benefit.
#
# So the package's 896 stays, and the overlap is opt-in per job through
# v4_step (or DRONE_V4_STEP here) for an area known to hold long roofs:
#   896 -> 13.4 m   633 -> 45.0 m   504 -> 60.5 m   336 -> 80.6 m
# Splits at clip seams want a seam-merge, not more overlap - see the note on
# _resolve_across_clips, which deduplicates and does not merge.
STEP = int(os.environ.get("DRONE_V4_STEP", "896"))

# The package's defaults, overridable per request but never silently.
FULL_CONF = float(os.environ.get("DRONE_V4_FULL_CONF", "0.24"))
ZOOM_CONF = float(os.environ.get("DRONE_V4_ZOOM_CONF", "0.35"))
UNMERGE_CONF = float(os.environ.get("DRONE_V4_UNMERGE_CONF", "0.44"))
MIN_PX = int(os.environ.get("DRONE_V4_MIN_PX", "450"))
EXG_MAX = float(os.environ.get("DRONE_V4_EXG_MAX", "0.14"))

# The margin a window keeps out of its own edge, in metres. 192 px at the
# trained 0.12 m/px, which is what the seamless path uses: a roof longer
# than twice this sitting on a window boundary would be cut.
MARGIN_M = 192 * WORK_GSD
# Biggest window, in SOURCE pixels, we will ask a caller to read at once.
# 6144 px of 0.03 m imagery is 113 MB of RGB; beyond that the read, not the
# forward pass, becomes the cost.
MAX_WINDOW = int(os.environ.get("DRONE_V4_MAX_WINDOW", "6144"))


def window_for(gsd):
    """Window size and edge margin, in source pixels, for imagery at `gsd`.

    extract_buildings resamples the window to WORK_GSD and tiles THAT into
    CLIP px clips on a STEP px step, so a window has to be chosen in ground
    metres - a fixed pixel size cannot hold across resolutions. At 0.12 m/px
    a 1536 px window is 184 m and tiles cleanly; at 0.03 m/px the same 1536
    px is 46 m, under half a clip, so most of what the detector saw was
    mirrored padding rather than ground.

    Returns (window_px, margin_px), the window being the largest whole
    number of clips that still fits MAX_WINDOW source pixels.
    """
    gsd = float(gsd)
    if gsd <= 0:
        raise ValueError("gsd must be positive")
    work = CLIP
    for k in (2, 1, 0):
        cand = CLIP + k * STEP
        if int(round(cand * WORK_GSD / gsd)) <= MAX_WINDOW:
            work = cand
            break
    win = max(CLIP, int(round(work * WORK_GSD / gsd)))
    margin = max(8, int(round(MARGIN_M / gsd)))
    # The kept band has to stay a real fraction of the window, or the grid
    # advances too slowly to finish.
    if win - 2 * margin < win // 4:
        margin = max(8, win // 8)
    return win, margin

_LOCK = threading.Lock()
_MODEL = None
_PROMPT = None
LOAD_INFO = {"loaded": False, "weights": WEIGHTS, "device": None}


# --------------------------------------------------------------------------
# Lifted verbatim from test_final_sam3.py. Do not edit: if the package is
# re-delivered, regenerate rather than patch.
# --------------------------------------------------------------------------

def load_detector_low_mem(ckpt_path: str, device: str = "cuda"):
    """Load fine-tuned SAM 3.1 detector (FP16 backbone + FP32 heads)."""
    model = build_sam3_image_model(
        load_from_HF=False,
        device="cpu",
        enable_segmentation=True,
        enable_inst_interactivity=False,
    )
    model.backbone = model.backbone.half()
    sd = safetensors.torch.load_file(ckpt_path, device="cpu")
    det_sd = {}
    for k, v in sd.items():
        if k.startswith("detector."):
            nk = k.replace("detector.", "", 1)
            if nk.startswith("backbone."):
                det_sd[nk] = v.half() if v.is_floating_point() else v
            else:
                det_sd[nk] = v.float() if v.is_floating_point() else v
    del sd
    model.load_state_dict(det_sd, strict=False)
    del det_sd
    return model.to(device).eval()


def _infer_window(model, txt_out, fs, geom, rgb_sub, device="cuda", conf_thresh=0.24):
    sh, sw = rgb_sub.shape[:2]
    inp = cv2.resize(rgb_sub, (1008, 1008), interpolation=cv2.INTER_LINEAR) if (sh, sw) != (1008, 1008) else rgb_sub
    img_t = (torch.from_numpy(inp).to(device=device, dtype=torch.float16).permute(2, 0, 1) / 127.5 - 1.0).unsqueeze(0)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        bb_out = model.backbone.forward_image(img_t)
        bb_out.update({k: v for k, v in txt_out.items()})
        out = model.forward_grounding(bb_out, fs, None, geom)
    out_probs = (out["pred_logits"].sigmoid() * out["presence_logit_dec"].sigmoid().unsqueeze(1)).squeeze(-1)[0]
    keep = out_probs > conf_thresh
    if not keep.any():
        return np.zeros((0, 1, sh, sw), dtype=bool), np.zeros((0,), dtype=np.float32)
    masks_np = (torch.nn.functional.interpolate(
        out["pred_masks"][0, keep].unsqueeze(1).float(), size=(sh, sw), mode="bilinear", align_corners=False
    ).sigmoid() > 0.5).cpu().numpy()
    return masks_np, out_probs[keep].float().cpu().numpy()


def _dominant_angle_deg(poly: Polygon) -> float:
    mrr = poly.minimum_rotated_rectangle
    mcoords = np.array(mrr.exterior.coords)[:-1]
    if len(mcoords) >= 4:
        e0 = mcoords[1] - mcoords[0]
        e1 = mcoords[2] - mcoords[1]
        longest = e0 if np.hypot(e0[0], e0[1]) >= np.hypot(e1[0], e1[1]) else e1
        return float(np.degrees(np.arctan2(longest[1], longest[0]))) % 90.0
    return 0.0


def _snap_rectilinear_lshape(rot_poly: Polygon, simp_tol: float = 2.4) -> Polygon:
    p_s = rot_poly.simplify(simp_tol, preserve_topology=True)
    if not p_s.is_valid or p_s.is_empty:
        return rot_poly
    if isinstance(p_s, MultiPolygon):
        p_s = max(p_s.geoms, key=lambda g: g.area)
    coords = np.array(p_s.exterior.coords)[:-1]
    n_pts = len(coords)
    if n_pts < 4:
        return rot_poly

    diffs = np.roll(coords, -1, axis=0) - coords
    angles = (np.degrees(np.arctan2(diffs[:, 1], diffs[:, 0])) + 360.0) % 360.0
    edge_lines = []
    for i in range(n_pts):
        p1, p2 = coords[i], coords[(i + 1) % n_pts]
        ang = angles[i]
        d0, d90, d180, d270 = min(ang, 360.0 - ang), abs(ang - 90.0), abs(ang - 180.0), abs(ang - 270.0)
        if min(d0, d90, d180, d270) in (d0, d180):
            edge_lines.append(("h", 0.5 * (p1[1] + p2[1])))
        else:
            edge_lines.append(("v", 0.5 * (p1[0] + p2[0])))

    new_pts = []
    for i in range(n_pts):
        l1 = edge_lines[(i - 1 + n_pts) % n_pts]
        l2 = edge_lines[i]
        if l1[0] == "h" and l2[0] == "v":
            pt = (l2[1], l1[1])
        elif l1[0] == "v" and l2[0] == "h":
            pt = (l1[1], l2[1])
        elif l1[0] == "h" and l2[0] == "h":
            pt = (coords[i][0], 0.5 * (l1[1] + l2[1]))
        else:
            pt = (0.5 * (l1[1] + l2[1]), coords[i][1])
        new_pts.append(pt)

    try:
        cand = Polygon(new_pts)
        if not cand.is_valid:
            cand = cand.buffer(0)
            if isinstance(cand, MultiPolygon):
                cand = max(cand.geoms, key=lambda g: g.area)
        cand = cand.simplify(1.0, preserve_topology=True)
        if isinstance(cand, MultiPolygon):
            cand = max(cand.geoms, key=lambda g: g.area)
        cand = cand.intersection(sbox(*rot_poly.bounds))
        if isinstance(cand, MultiPolygon):
            cand = max(cand.geoms, key=lambda g: g.area)
        if cand.is_valid and cand.area > 20:
            return cand
    except Exception:
        pass
    return rot_poly


def crisp_gentle(poly: Polygon, rect_iou_thresh: float = 0.70) -> Polygon:
    if poly is None or poly.is_empty or not poly.is_valid or poly.area < 25:
        return poly
    centroid = poly.centroid
    ang = _dominant_angle_deg(poly)
    rot_poly = rotate(poly, -ang, origin=centroid)
    if not rot_poly.is_valid:
        rot_poly = rot_poly.buffer(0)
        if isinstance(rot_poly, MultiPolygon):
            rot_poly = max(rot_poly.geoms, key=lambda g: g.area)
    minx, miny, maxx, maxy = rot_poly.bounds
    w_f, h_f = maxx - minx, maxy - miny
    if w_f < 3.0 or h_f < 3.0:
        return poly
    W = int(np.ceil(w_f)) + 2
    H = int(np.ceil(h_f)) + 2
    coords = np.array(rot_poly.exterior.coords) - np.array([minx - 1.0, miny - 1.0])
    mask = np.zeros((H, W), dtype=np.uint8)
    cv2.fillPoly(mask, [np.round(coords).astype(np.int32)], 1)
    rc, cc = mask.sum(axis=1), mask.sum(axis=0)
    mr, mc = max(1, int(rc.max())), max(1, int(cc.max()))
    best_rect = sbox(minx, miny, maxx, maxy)
    best_iou = rot_poly.intersection(best_rect).area / (rot_poly.union(best_rect).area + 1e-6)
    for frac in (0.15, 0.25, 0.35):
        ys = np.where(rc >= frac * mr)[0]
        xs = np.where(cc >= frac * mc)[0]
        if len(ys) < 2 or len(xs) < 2:
            continue
        cand = sbox(
            minx - 1.0 + float(xs[0]),
            miny - 1.0 + float(ys[0]),
            minx - 1.0 + float(xs[-1] + 1),
            miny - 1.0 + float(ys[-1] + 1),
        )
        inter = rot_poly.intersection(cand).area
        iou = inter / (rot_poly.area + cand.area - inter + 1e-6)
        if iou > best_iou:
            best_iou, best_rect = iou, cand
    if best_iou >= rect_iou_thresh:
        out = rotate(best_rect, ang, origin=centroid)
        return out if out.is_valid else poly
    l_poly = _snap_rectilinear_lshape(rot_poly)
    inter = rot_poly.intersection(l_poly).area
    l_iou = inter / (rot_poly.area + l_poly.area - inter + 1e-6)
    chosen = l_poly if l_iou >= max(0.76, best_iou) else best_rect
    out = rotate(chosen, ang, origin=centroid)
    if not out.is_valid:
        out = out.buffer(0)
        if isinstance(out, MultiPolygon):
            out = max(out.geoms, key=lambda g: g.area)
    return out if (out.is_valid and out.area >= 20) else poly


def masks_to_polys_exg(masks_np, scores_np, exg_sub, min_px=450, rect_th=0.70, exg_max=0.14):
    out = []
    for i in range(len(scores_np)):
        m = masks_np[i, 0]
        area = int(m.sum())
        if area < min_px or area > 120000:
            continue
        if float(exg_sub[m].mean()) > exg_max:
            continue
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in cnts:
            if cv2.contourArea(cnt) < min_px:
                continue
            pts = cnt.squeeze(1)
            if len(pts) < 3:
                continue
            p = Polygon(np.concatenate([pts, pts[:1]]))
            if not p.is_valid:
                p = p.buffer(0)
            if isinstance(p, MultiPolygon):
                p = max(p.geoms, key=lambda g: g.area)
            if p.is_valid and p.area >= min_px and (p.area / max(1e-5, p.minimum_rotated_rectangle.area)) >= 0.48:
                pc = crisp_gentle(p, rect_iou_thresh=rect_th)
                if pc.is_valid and pc.area >= min_px:
                    out.append((float(scores_np[i]), pc))
    return out


def resolve_clean(full_items, zoom_items, min_px=450, dup_frac=0.18, unmerge=True, unmerge_conf=0.44):
    drop_full = set()
    if unmerge and zoom_items:
        z_polys = [p for _, p in zoom_items]
        z_tree = STRtree(z_polys)
        for fi, (_, fp) in enumerate(full_items):
            inside = []
            for zi in z_tree.query(fp):
                zsc, zp = zoom_items[zi]
                if zsc < unmerge_conf:
                    continue
                if zp.intersection(fp).area / (zp.area + 1e-6) >= 0.65 and zp.area < 0.80 * fp.area:
                    inside.append((zsc, zp))
            if len(inside) >= 2:
                inside.sort(key=lambda x: x[0], reverse=True)
                sel = []
                for _, zp in inside:
                    if all(zp.intersection(sp).area / min(zp.area, sp.area) < 0.20 for sp in sel):
                        sel.append(zp)
                if len(sel) >= 2:
                    cov = sum(sp.intersection(fp).area for sp in sel) / (fp.area + 1e-6)
                    if cov >= 0.60:
                        drop_full.add(fi)

    cands = [(sc + 0.30, p) for i, (sc, p) in enumerate(full_items) if i not in drop_full] + zoom_items
    cands.sort(key=lambda x: x[0], reverse=True)
    kept, kept_scores = [], []
    for sc, p in cands:
        if not p.is_valid or p.area < min_px:
            continue
        cur = p
        dup = False
        for other in kept:
            if not cur.intersects(other):
                continue
            if other.contains(cur.centroid) or cur.contains(other.centroid):
                dup = True
                break
            inter = cur.intersection(other).area
            if inter / (min(cur.area, other.area) + 1e-6) > dup_frac:
                dup = True
                break
            if inter > 2.0:
                cur = cur.difference(other.buffer(0.3))
                if cur.is_empty:
                    dup = True
                    break
                if isinstance(cur, MultiPolygon):
                    cur = max(cur.geoms, key=lambda q: q.area)
                if not isinstance(cur, Polygon) or cur.area < min_px:
                    dup = True
                    break
        if not dup and cur.is_valid and cur.area >= min_px:
            if cur.area < 0.90 * p.area and (cur.area < 550 or cur.area < 0.45 * p.area):
                continue
            if cur.area < 0.94 * p.area:
                rc = crisp_gentle(cur, rect_iou_thresh=0.70)
                if rc.is_valid and rc.area >= min_px:
                    for other in kept:
                        if rc.intersects(other) and rc.intersection(other).area > 2.0:
                            rc = rc.difference(other.buffer(0.3))
                            if rc.is_empty:
                                break
                            if isinstance(rc, MultiPolygon):
                                rc = max(rc.geoms, key=lambda q: q.area)
                    if isinstance(rc, Polygon) and not rc.is_empty and rc.is_valid and rc.area >= min_px:
                        cur = rc
            if cur.is_valid and cur.area >= min_px:
                kept.append(cur)
                kept_scores.append(min(1.0, float(sc)))
    return kept, kept_scores


def infer_clip_1008(model, txt_out, fs, geom, rgb_1008, device="cuda",
                    full_conf=0.24, zoom_conf=0.35, unmerge_conf=0.44, min_px=450, exg_max=0.14):
    """Run final SAM 3.1 5-crop + ExG + un-merge + zero-overlap pipeline on a 1008x1008 RGB clip."""
    H, W = rgb_1008.shape[:2]
    if (H, W) != (1008, 1008):
        rgb = cv2.resize(rgb_1008, (1008, 1008), interpolation=cv2.INTER_LINEAR)
    else:
        rgb = rgb_1008

    rf, gf, bf = rgb[..., 0].astype(np.float32), rgb[..., 1].astype(np.float32), rgb[..., 2].astype(np.float32)
    exg = (2.0 * gf - rf - bf) / (rf + gf + bf + 1.0)

    mf, sf = _infer_window(model, txt_out, fs, geom, rgb, device, full_conf)
    f_items = masks_to_polys_exg(mf, sf, exg, min_px=min_px, rect_th=0.70, exg_max=exg_max)

    z_items = []
    for r0, c0 in [(0, 0), (0, 448), (448, 0), (448, 448), (224, 224)]:
        ms, ss = _infer_window(model, txt_out, fs, geom, rgb[r0:r0 + 560, c0:c0 + 560], device, zoom_conf)
        keep_idx = [
            k for k in range(len(ss))
            if not (
                (c0 > 0 and ms[k, 0][:, :10].any())
                or (c0 + 560 < 1008 and ms[k, 0][:, -10:].any())
                or (r0 > 0 and ms[k, 0][:10, :].any())
                or (r0 + 560 < 1008 and ms[k, 0][-10:, :].any())
            )
        ]
        if keep_idx:
            for sc, p in masks_to_polys_exg(
                ms[keep_idx], ss[keep_idx], exg[r0:r0 + 560, c0:c0 + 560],
                min_px=min_px, rect_th=0.70, exg_max=exg_max
            ):
                z_items.append((sc, translate(p, xoff=c0, yoff=r0)))

    polys, scores = resolve_clean(f_items, z_items, min_px=min_px, dup_frac=0.18, unmerge=True, unmerge_conf=unmerge_conf)
    if (H, W) != (1008, 1008):
        sx, sy = W / 1008.0, H / 1008.0
        polys = [Polygon([(x * sx, y * sy) for x, y in p.exterior.coords]) for p in polys]
    return polys, scores


# --------------------------------------------------------------------------
# This platform's own: everything below here is the server, not the package.
# --------------------------------------------------------------------------


def _load(device=None):
    """Build the detector once and keep it. Returns (model, (txt_out, fs, geom))."""
    global _MODEL, _PROMPT
    dev = device or DEVICE
    with _LOCK:
        if _MODEL is not None:
            return _MODEL, _PROMPT
        if not os.path.exists(WEIGHTS):
            raise FileNotFoundError(
                "Version 4 drone weights are not on this node: %s. They are "
                "1.7 GB and are not in git - sync them as the other "
                "checkpoints are." % WEIGHTS)
        model = load_detector_low_mem(WEIGHTS, device=dev)
        with torch.inference_mode(), torch.autocast(
                "cuda" if dev == "cuda" else "cpu", dtype=torch.float16):
            txt_out = model.backbone.forward_text(["building"], device=dev)
        fs = FindStage(
            img_ids=torch.tensor([0], device=dev),
            text_ids=torch.tensor([0], device=dev),
            input_boxes=None, input_boxes_mask=None, input_boxes_label=None,
            input_points=None, input_points_mask=None,
        )
        geom = model._get_dummy_prompt(1)
        _MODEL, _PROMPT = model, (txt_out, fs, geom)
        LOAD_INFO.update(loaded=True, device=dev)
        print("[drone-v4] ready - fine-tuned detector on %s" % dev, flush=True)
        return _MODEL, _PROMPT


def unload():
    """Drop the model and its memory. Used when a node needs the card back."""
    global _MODEL, _PROMPT
    with _LOCK:
        _MODEL, _PROMPT = None, None
        LOAD_INFO.update(loaded=False, device=None)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _resolve_across_clips(items):
    """The package's cross-tile rule from run_geotiff(), in pixel space.

    Lifted in behaviour from that function's global deduplication block: the
    same 0.18 minimum-area overlap test, the same centroid-containment test,
    and the same subtract-rather-than-drop fallback, applied in the window's
    pixel frame instead of world coordinates.
    """
    items.sort(key=lambda x: x[0], reverse=True)
    kept, kept_sc, tree = [], [], None
    for sc, p in items:
        cur, dup = p, False
        if tree is not None:
            for idx in tree.query(cur):
                other = kept[int(idx)]
                if not cur.intersects(other):
                    continue
                if other.contains(cur.centroid) or cur.contains(other.centroid):
                    dup = True
                    break
                inter = cur.intersection(other).area
                if inter / (min(cur.area, other.area) + 1e-6) > 0.18:
                    dup = True
                    break
                cur = cur.difference(other)
                if cur.is_empty:
                    dup = True
                    break
                if isinstance(cur, MultiPolygon):
                    cur = max(cur.geoms, key=lambda q: q.area)
        if not dup and isinstance(cur, Polygon) and cur.is_valid and cur.area > 0:
            kept.append(cur)
            kept_sc.append(sc)
            tree = STRtree(kept)
    return list(zip(kept, kept_sc))


def extract_buildings(rgb, gsd, device=None, full_conf=None, zoom_conf=None,
                      unmerge_conf=None, min_px=None, exg_max=None, step=None):
    """Buildings in one drawn window.

    `rgb` is HxWx3 uint8 at `gsd` metres per pixel. Returns
    [(shapely Polygon, score)] in the pixel frame of `rgb`, which is the
    contract buildings._to_shapely produces and buildings._dedup consumes.
    """
    model, (txt_out, fs, geom) = _load(device)
    dev = device or DEVICE
    H, W = rgb.shape[:2]

    # To the resolution the checkpoint was trained at.
    f = float(gsd) / WORK_GSD
    if abs(f - 1.0) < 0.02:
        work, invx, invy = rgb, 1.0, 1.0
    else:
        # To the trained resolution, exactly. Clamping these up to CLIP, as
        # the first version did, served the model a different resolution
        # from the one it was trained at AND then mapped the polygons back
        # with a factor that no longer matched the resize. On 0.03 m drone
        # imagery in a 1536 px window it showed the detector 0.046 m/px
        # instead of 0.12 and inflated every footprint 6.89x in area. A
        # window smaller than one clip is handled by the padding below,
        # which is what that clamp was reaching for.
        ww = max(1, int(round(W * f)))
        hh = max(1, int(round(H * f)))
        work = cv2.resize(
            rgb, (ww, hh),
            interpolation=(cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC))
        # Taken from the size actually produced, not from 1/f, so rounding
        # in the line above cannot leak into the geometry.
        invx, invy = W / float(ww), H / float(hh)
    Hw, Ww = work.shape[:2]

    # Pad rather than refuse when the drawn area is smaller than one clip:
    # the package always sees 1008 px, and reflected edges beat black ones.
    if Hw < CLIP or Ww < CLIP:
        work = cv2.copyMakeBorder(work, 0, max(0, CLIP - Hw), 0,
                                  max(0, CLIP - Ww), cv2.BORDER_REFLECT_101)
        Hw, Ww = work.shape[:2]

    kw = dict(full_conf=FULL_CONF if full_conf is None else float(full_conf),
              zoom_conf=ZOOM_CONF if zoom_conf is None else float(zoom_conf),
              unmerge_conf=UNMERGE_CONF if unmerge_conf is None else float(unmerge_conf),
              min_px=MIN_PX if min_px is None else int(min_px),
              exg_max=EXG_MAX if exg_max is None else float(exg_max))

    items = []
    # Consecutive clips overlap by CLIP - st. A building is guaranteed to sit
    # wholly inside SOME clip only if it is shorter than that overlap: longer
    # than it, and it can straddle the band where one clip ends before the
    # roof does and the next begins after it started, so both see a partial
    # and _resolve_across_clips keeps both halves - it deduplicates, it does
    # not merge. At the package's 896 the overlap is 112 px, 13.4 m at the
    # trained resolution, which is why long roofs come back cut in half while
    # houses do not. Lowering st widens that guarantee at the cost of
    # (STEP/st)^2 forward passes.
    st = STEP if step is None else max(64, min(CLIP, int(step)))
    for r in range(0, max(1, Hw - CLIP + st), st):
        for c in range(0, max(1, Ww - CLIP + st), st):
            r0 = min(r, max(0, Hw - CLIP))
            c0 = min(c, max(0, Ww - CLIP))
            sub = work[r0:r0 + CLIP, c0:c0 + CLIP]
            if sub.shape[0] < CLIP or sub.shape[1] < CLIP:
                continue
            polys, scores = infer_clip_1008(model, txt_out, fs, geom, sub,
                                            device=dev, **kw)
            for p, sc in zip(polys, scores):
                items.append((float(sc), translate(p, xoff=c0, yoff=r0)))

    resolved = _resolve_across_clips(items)

    # Back to the caller's pixel frame, and drop anything the padding
    # invented outside the real window.
    out = []
    frame = sbox(0, 0, W, H)
    for g, sc in resolved:
        if invx != 1.0 or invy != 1.0:
            g = Polygon([(x * invx, y * invy) for x, y in g.exterior.coords])
        if not g.is_valid:
            g = g.buffer(0)
        if isinstance(g, MultiPolygon):
            g = max(g.geoms, key=lambda q: q.area)
        if g.is_empty or not g.is_valid:
            continue
        if not frame.contains(g):
            g = g.intersection(frame)
            if isinstance(g, MultiPolygon):
                g = max(g.geoms, key=lambda q: q.area)
            if g.is_empty or not isinstance(g, Polygon) or not g.is_valid:
                continue
        if g.area > 4:
            out.append((g, float(sc)))
    return out


def health():
    return {"version": 4, "weights": os.path.basename(WEIGHTS),
            "weights_present": os.path.exists(WEIGHTS),
            "loaded": LOAD_INFO["loaded"], "device": LOAD_INFO["device"],
            "work_gsd": WORK_GSD, "clip_px": CLIP, "step_px": STEP,
            "full_conf": FULL_CONF, "zoom_conf": ZOOM_CONF,
            "unmerge_conf": UNMERGE_CONF, "min_px": MIN_PX, "exg_max": EXG_MAX,
            # Tied to the file actually being served: a node carrying the
            # retrained checkpoint must not report the earlier one's score.
            "note": _NOTES.get(os.path.basename(WEIGHTS), _NOTES[None])}


_NOTES = {
    "sam3.1_ongole_drone_best_fp16.safetensors":
        "fine-tuned drone detector, F1@50 0.7544 on 48 unseen clips",
    "sam3.1_ongole_full_best_fp16.safetensors":
        "fine-tuned drone detector, retrained on the full Ongole survey; "
        "not yet scored on a held-out set",
    None: "fine-tuned drone detector; this checkpoint has no recorded score",
}
