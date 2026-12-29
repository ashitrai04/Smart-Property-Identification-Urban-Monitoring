"""
Final Standalone Testing & Inference Script — Fine-Tuned SAM 3.1 (Ongole Drone)
=============================================================================
Self-contained production script incorporating every final post-processing fix:
  1. Fine-tuned SAM 3.1 detector (FP16 backbone + FP32 heads).
  2. Dual-scale 5-crop zoomed inference: full 1008x1008 (conf=0.24) plus five
     560x560 zoomed crops [(0,0), (0,448), (448,0), (448,448), (224,224)]
     at conf=0.35 with 10 px interior border suppression.
  3. Excess Green (ExG > 0.14) vegetation rejection filter.
  4. CAD-rectilinear gentle snapping (`crisp_gentle`, rect_iou_thresh=0.70,
     core trim frac=(0.15, 0.25, 0.35)) preserving L-wings and corners.
  5. Automatic un-merging (`unmerge_conf=0.44`, >=2 zoom splits covering >=60%
     replace coarse merged blocks).
  6. Strict zero-overlap resolution (`>1%` overlap = 0) + clipped-sliver guard
     (`min_px=450`, remnant drop `<550 px` or `<45%` pre-subtraction area).

Usage examples:
  # Run standalone check on bundled sample clips (with GT metrics + PNG + GPKG):
  python test_final_sam3.py

  # Run on a custom folder of PNG/JPG clips or a single image:
  python test_final_sam3.py --input path/to/images_or_file.png --out-dir outputs

  # Run with ground-truth .npz folder for accuracy + overlap/miss/merge audit:
  python test_final_sam3.py --input path/to/images --gt-dir path/to/annotations

  # Run on a GeoTIFF orthomosaic clip/raster:
  python test_final_sam3.py --input path/to/drone.tif --out-dir outputs
"""

import os
import sys
import json
import time
import glob
import argparse

# Support running from either technomania conda env or system Python314
TECH_SP = r"C:\Users\TRAINER\anaconda3\envs\technomania\Lib\site-packages"
TECH_BIN = r"C:\Users\TRAINER\anaconda3\envs\technomania\Library\bin"
if os.path.isdir(TECH_SP) and TECH_SP not in sys.path:
    sys.path.append(TECH_SP)
if hasattr(os, "add_dll_directory"):
    if os.path.isdir(TECH_BIN):
        os.add_dll_directory(TECH_BIN)
    torch_lib = os.path.join(TECH_SP, "torch", "lib")
    if os.path.isdir(torch_lib):
        os.add_dll_directory(torch_lib)

import numpy as np
import cv2
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import geopandas as gpd
import safetensors.torch
from affine import Affine
from shapely import wkt as shapely_wkt
from shapely.geometry import Polygon, MultiPolygon, box as sbox
from shapely.affinity import rotate, translate
from shapely.strtree import STRtree

from sam3.model_builder import build_sam3_image_model
from sam3.model.data_misc import FindStage

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_WEIGHTS = os.path.join(HERE, "weights", "sam3.1_ongole_drone_best_fp16.safetensors")
DEFAULT_SAMPLES = os.path.join(HERE, "sample_clips")
DEFAULT_OUT = os.path.join(HERE, "test_outputs")

PALETTE = [
    "#FF3366", "#33CCFF", "#33FF66", "#FF9933", "#CC33FF",
    "#FFFF33", "#00E5FF", "#FF00CC", "#76FF03", "#FF6D00",
    "#E040FB", "#00E676", "#FFD600", "#FF1744", "#1DE9B6", "#FF9100",
]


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


def audit_tile(preds_list, gt_polys, H=1008, W=1008):
    ov1 = ov5 = 0
    for i in range(len(preds_list)):
        for j in range(i + 1, len(preds_list)):
            if preds_list[i].intersects(preds_list[j]):
                r = preds_list[i].intersection(preds_list[j]).area / (min(preds_list[i].area, preds_list[j].area) + 1e-6)
                if r > 0.01:
                    ov1 += 1
                if r > 0.05:
                    ov5 += 1

    gt_mask = np.zeros((H, W), dtype=np.uint8)
    for g in gt_polys:
        cv2.fillPoly(gt_mask, [np.round(np.array(g.exterior.coords)).astype(np.int32)], 1)
    pred_mask = np.zeros((H, W), dtype=np.uint8)
    rect4 = 0
    for p in preds_list:
        cv2.fillPoly(pred_mask, [np.round(np.array(p.exterior.coords)).astype(np.int32)], 1)
        if len(p.exterior.coords) == 5:
            rect4 += 1
    ipx = int(np.logical_and(gt_mask > 0, pred_mask > 0).sum())
    upx = int(np.logical_or(gt_mask > 0, pred_mask > 0).sum())

    missed = incomplete = merged = tp = 0
    matched_ious = []
    tree_p = STRtree(preds_list) if preds_list else None
    for g in gt_polys:
        bi, bc, ba = 0.0, 0.0, 0.0
        if tree_p is not None:
            for j in tree_p.query(g):
                p = preds_list[j]
                inter = g.intersection(p).area
                if inter <= 0:
                    continue
                cov = inter / (g.area + 1e-6)
                iou = inter / (g.area + p.area - inter + 1e-6)
                if iou > bi:
                    bi, bc, ba = iou, cov, p.area
        if bi >= 0.50:
            tp += 1
            matched_ious.append(bi)
        elif bc < 0.25:
            missed += 1
        elif ba < 0.72 * g.area:
            incomplete += 1

    tree_g = STRtree(gt_polys)
    for p in preds_list:
        if sum(1 for gi in tree_g.query(p) if p.intersection(gt_polys[gi]).area / (gt_polys[gi].area + 1e-6) > 0.50) >= 2:
            merged += 1

    return {
        "tp": tp, "pred": len(preds_list), "gt": len(gt_polys),
        "ov1": ov1, "ov5": ov5, "missed": missed, "incomplete": incomplete, "merged": merged,
        "ipx": ipx, "upx": upx, "rect4": rect4, "matched_ious": matched_ious,
    }


def draw_overlay(rgb, polys, gt_polys=None):
    canvas = rgb.copy()
    overlay = rgb.copy()
    if gt_polys:
        for g in gt_polys:
            pts = np.round(np.array(g.exterior.coords)).astype(np.int32)
            cv2.polylines(canvas, [pts], True, (0, 255, 140), 1, cv2.LINE_AA)
    for i, p in enumerate(polys):
        c_hex = PALETTE[i % len(PALETTE)].lstrip("#")
        col = tuple(int(c_hex[k:k + 2], 16) for k in (0, 2, 4))
        pts = np.round(np.array(p.exterior.coords)).astype(np.int32)
        cv2.fillPoly(overlay, [pts], col)
        cv2.polylines(canvas, [pts], True, col, 2, cv2.LINE_AA)
        for pt in pts[:-1]:
            cv2.circle(canvas, (int(pt[0]), int(pt[1])), 2, (255, 255, 255), -1)
    return cv2.addWeighted(overlay, 0.25, canvas, 0.75, 0)


def run_geotiff(model, txt_out, fs, geom, tif_path, out_dir, args, device):
    import rasterio
    import rasterio.windows
    print(f"[*] Running tiled GeoTIFF inference on: {tif_path}", flush=True)
    with rasterio.open(tif_path) as src:
        crs = src.crs
        transform = src.transform
        W_full, H_full = src.width, src.height
        step = 896
        all_world_polys = []
        all_scores = []
        for r in range(0, max(1, H_full - 1008 + step), step):
            for c in range(0, max(1, W_full - 1008 + step), step):
                r0 = min(r, max(0, H_full - 1008))
                c0 = min(c, max(0, W_full - 1008))
                win = rasterio.windows.Window(c0, r0, min(1008, W_full - c0), min(1008, H_full - r0))
                arr = src.read([1, 2, 3], window=win)
                rgb = np.transpose(arr, (1, 2, 0))
                if rgb.dtype != np.uint8:
                    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
                polys_px, scores = infer_clip_1008(
                    model, txt_out, fs, geom, rgb, device=device,
                    full_conf=args.full_conf, zoom_conf=args.zoom_conf,
                    unmerge_conf=args.unmerge_conf, min_px=args.min_px, exg_max=args.exg_max,
                )
                tf_w = rasterio.windows.transform(win, transform)
                for p, sc in zip(polys_px, scores):
                    wp = Polygon([tf_w * pt for pt in p.exterior.coords])
                    if wp.is_valid and not wp.is_empty:
                        all_world_polys.append((sc, wp))

    # Global cross-tile zero-overlap deduplication
    all_world_polys.sort(key=lambda x: x[0], reverse=True)
    kept_w, kept_sc = [], []
    tree = None
    for sc, p in all_world_polys:
        cur = p
        dup = False
        if tree is not None:
            for idx in tree.query(cur):
                other = kept_w[idx]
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
            kept_w.append(cur)
            kept_sc.append(sc)
            tree = STRtree(kept_w)

    stem = os.path.splitext(os.path.basename(tif_path))[0]
    gpkg_path = os.path.join(out_dir, f"{stem}_sam3_buildings.gpkg")
    gdf = gpd.GeoDataFrame(
        {
            "score": [round(float(s), 4) for s in kept_sc],
            "area_sqm": [round(float(p.area), 2) for p in kept_w],
            "vertices": [len(p.exterior.coords) - 1 for p in kept_w],
            "geometry": kept_w,
        },
        crs=crs,
    )
    gdf.to_file(gpkg_path, driver="GPKG")
    print(f"[+] Saved GeoTIFF footprints ({len(kept_w)} buildings): {gpkg_path}", flush=True)


def parse_args():
    p = argparse.ArgumentParser(description="Final Standalone SAM 3.1 Testing & Inference")
    p.add_argument("--input", type=str, default=DEFAULT_SAMPLES, help="Image file, folder of clips, sample_clips dir, or GeoTIFF (.tif)")
    p.add_argument("--gt-dir", type=str, default="", help="Optional folder of .npz GT annotations")
    p.add_argument("--weights", type=str, default=DEFAULT_WEIGHTS, help="Path to fine-tuned FP16 safetensors")
    p.add_argument("--out-dir", type=str, default=DEFAULT_OUT, help="Output folder for PNGs, JSON, and GPKG")
    p.add_argument("--full-conf", type=float, default=0.24)
    p.add_argument("--zoom-conf", type=float, default=0.35)
    p.add_argument("--unmerge-conf", type=float, default=0.44)
    p.add_argument("--min-px", type=int, default=450)
    p.add_argument("--exg-max", type=float, default=0.14)
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[*] Loading weights: {args.weights} on {device}", flush=True)
    model = load_detector_low_mem(args.weights, device=device)
    with torch.inference_mode(), torch.autocast("cuda" if device == "cuda" else "cpu", dtype=torch.float16):
        txt_out = model.backbone.forward_text(["building"], device=device)
    fs = FindStage(
        img_ids=torch.tensor([0], device=device),
        text_ids=torch.tensor([0], device=device),
        input_boxes=None, input_boxes_mask=None, input_boxes_label=None,
        input_points=None, input_points_mask=None,
    )
    geom = model._get_dummy_prompt(1)

    if os.path.isfile(args.input) and args.input.lower().endswith((".tif", ".tiff")):
        run_geotiff(model, txt_out, fs, geom, args.input, args.out_dir, args, device)
        return

    # Collect RGB clips (+ optional manifest transforms + optional .npz GT)
    items = []
    manifest_file = os.path.join(args.input, "sample_manifest.json")
    if os.path.isdir(args.input) and os.path.isfile(manifest_file):
        m = json.load(open(manifest_file, "r", encoding="utf-8"))
        crs_str = m.get("crs", "EPSG:32644")
        gt_dir = args.gt_dir or os.path.join(args.input, "annotations")
        img_dir = os.path.join(args.input, "images")
        for clip in m["clips"]:
            tid = clip["tile_id"]
            items.append({
                "tile_id": tid,
                "img_path": os.path.join(img_dir, f"{tid}.png"),
                "gt_path": os.path.join(gt_dir, f"{tid}.npz"),
                "transform": clip.get("transform"),
                "zone": clip.get("group", "sample"),
            })
    elif os.path.isfile(args.input):
        tid = os.path.splitext(os.path.basename(args.input))[0]
        crs_str = None
        gt_cand = os.path.join(args.gt_dir, f"{tid}.npz") if args.gt_dir else ""
        items.append({"tile_id": tid, "img_path": args.input, "gt_path": gt_cand, "transform": None, "zone": "custom"})
    else:
        crs_str = None
        gt_dir = args.gt_dir or (os.path.join(os.path.dirname(args.input.rstrip("\\/")), "annotations"))
        exts = ("*.png", "*.jpg", "*.jpeg")
        files = sorted(f for ext in exts for f in glob.glob(os.path.join(args.input, ext)))
        for fp in files:
            tid = os.path.splitext(os.path.basename(fp))[0]
            items.append({"tile_id": tid, "img_path": fp, "gt_path": os.path.join(gt_dir, f"{tid}.npz"), "transform": None, "zone": "custom"})

    if not items:
        raise FileNotFoundError(f"No input images found at: {args.input}")

    t0 = time.time()
    agg = {"tp": 0, "pred": 0, "gt": 0, "ov1": 0, "ov5": 0, "missed": 0, "incomplete": 0, "merged": 0, "ipx": 0, "upx": 0, "rect4": 0, "ious": []}
    has_gt_any = False
    gpkg_rows = []
    vis_panels = []

    for it in items:
        tid = it["tile_id"]
        rgb = np.array(Image.open(it["img_path"]).convert("RGB"))
        polys, scores = infer_clip_1008(
            model, txt_out, fs, geom, rgb, device=device,
            full_conf=args.full_conf, zoom_conf=args.zoom_conf,
            unmerge_conf=args.unmerge_conf, min_px=args.min_px, exg_max=args.exg_max,
        )

        gt_polys = None
        if it["gt_path"] and os.path.isfile(it["gt_path"]):
            has_gt_any = True
            ann = np.load(it["gt_path"], allow_pickle=True)
            gt_polys = [shapely_wkt.loads(w) for w in ann["polys_wkt"]]
            ann.close()
            a = audit_tile(polys, gt_polys, H=rgb.shape[0], W=rgb.shape[1])
            for k in ("tp", "pred", "gt", "ov1", "ov5", "missed", "incomplete", "merged", "ipx", "upx", "rect4"):
                agg[k] += a[k]
            agg["ious"].extend(a["matched_ious"])
            p_i = a["tp"] / max(1, a["pred"])
            r_i = a["tp"] / max(1, a["gt"])
            f1_i = 2 * p_i * r_i / max(1e-6, p_i + r_i)
            msg = f"  [{tid}] Pred={a['pred']} GT={a['gt']} TP={a['tp']} F1={f1_i:.3f} | ov1={a['ov1']} mis={a['missed']} inc={a['incomplete']} mrg={a['merged']}"
        else:
            msg = f"  [{tid}] Detected {len(polys)} non-overlapping buildings"
        print(msg, flush=True)

        overlay_rgb = draw_overlay(rgb, polys, gt_polys=gt_polys)
        out_png = os.path.join(args.out_dir, f"{tid}_pred.png")
        Image.fromarray(overlay_rgb).save(out_png)
        if len(vis_panels) < 4:
            vis_panels.append((tid, it["zone"], rgb, gt_polys, overlay_rgb, len(polys)))

        tf = Affine(*it["transform"]) if it["transform"] is not None else None
        for gp_px, gsc in zip(polys, scores):
            geom_out = Polygon([tf * pt for pt in gp_px.exterior.coords]) if tf is not None else gp_px
            gpkg_rows.append({
                "tile_id": tid,
                "zone": it["zone"],
                "score": round(float(gsc), 4),
                "area": round(float(geom_out.area), 2),
                "vertices": len(geom_out.exterior.coords) - 1,
                "geometry": geom_out,
            })

    if gpkg_rows:
        gpkg_path = os.path.join(args.out_dir, "predictions.gpkg")
        gdf = gpd.GeoDataFrame(gpkg_rows, crs=crs_str)
        gdf.to_file(gpkg_path, driver="GPKG")
        print(f"[+] Saved GPKG ({len(gpkg_rows)} polygons): {gpkg_path}", flush=True)

    if vis_panels:
        fig, axes = plt.subplots(len(vis_panels), 2, figsize=(12, 5.5 * len(vis_panels)), facecolor="#111111")
        if len(vis_panels) == 1:
            axes = np.expand_dims(axes, 0)
        for row_i, (tid, zone, rgb, gts, ov_img, n_pred) in enumerate(vis_panels):
            ax0, ax1 = axes[row_i, 0], axes[row_i, 1]
            gt_vis = rgb.copy()
            if gts:
                ov0 = rgb.copy()
                for g in gts:
                    pts = np.round(np.array(g.exterior.coords)).astype(np.int32)
                    cv2.fillPoly(ov0, [pts], (0, 230, 120))
                    cv2.polylines(gt_vis, [pts], True, (0, 255, 140), 2)
                gt_vis = cv2.addWeighted(ov0, 0.25, gt_vis, 0.75, 0)
            ax0.imshow(gt_vis)
            ax0.set_title(f"{tid} ({zone}) | GT={len(gts) if gts else 'N/A'}", color="white", fontsize=11, fontweight="bold")
            ax0.axis("off")
            ax1.imshow(ov_img)
            ax1.set_title(f"Final Fixed SAM 3.1 ({n_pred} buildings, ov=0)", color="#55FF99", fontsize=11, fontweight="bold")
            ax1.axis("off")
        plt.tight_layout()
        grid_png = os.path.join(args.out_dir, "test_summary_grid.png")
        fig.savefig(grid_png, dpi=150, bbox_inches="tight", facecolor="#111111")
        plt.close(fig)
        print(f"[+] Saved summary grid: {grid_png}", flush=True)

    if has_gt_any:
        prec = agg["tp"] / max(1, agg["pred"])
        rec = agg["tp"] / max(1, agg["gt"])
        f1 = 2 * prec * rec / max(1e-6, prec + rec)
        summary = {
            "clips": len(items),
            "elapsed_s": round(time.time() - t0, 2),
            "tp": agg["tp"],
            "pred": agg["pred"],
            "gt": agg["gt"],
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_at_50": round(f1, 4),
            "pixel_iou": round(agg["ipx"] / max(1, agg["upx"]), 4),
            "mean_matched_iou": round(float(np.mean(agg["ious"])) if agg["ious"] else 0.0, 4),
            "rect_4pt_pct": round(100.0 * agg["rect4"] / max(1, agg["pred"]), 1),
            "ov_gt1pct": agg["ov1"],
            "ov_gt5pct": agg["ov5"],
            "missed": agg["missed"],
            "incomplete": agg["incomplete"],
            "merged_blocks": agg["merged"],
        }
        sum_path = os.path.join(args.out_dir, "test_metrics.json")
        json.dump(summary, open(sum_path, "w", encoding="utf-8"), indent=2)
        print(
            f"[*] DONE in {summary['elapsed_s']}s | F1={summary['f1_at_50']} (P={summary['precision']}, R={summary['recall']}) "
            f"| PxIoU={summary['pixel_iou']} | ov>1%={summary['ov_gt1pct']} | mis={summary['missed']} inc={summary['incomplete']} mrg={summary['merged_blocks']}",
            flush=True,
        )
        print(f"[+] Saved metrics JSON: {sum_path}", flush=True)


if __name__ == "__main__":
    main()
