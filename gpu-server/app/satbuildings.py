"""Satellite building delineation with HiSup alone, as the v2 package does it.

The three functions below are taken VERBATIM from the package's own
`core/run_clean_change_detection.py`: predict_prob_map_at_scale,
watershed_instances and extract_clean_buildings. Nothing in them is
rewritten, retuned or "improved" - the point is that what this platform
draws is what that script produces.

What that pipeline is, and why it is not the other one:

  * HiSup's mask probability, read at 1x and 2x and mean-fused. Two
    scales because one scale's noise does not survive being averaged
    with the other's.
  * Instances by WATERSHED on that probability, not by a segmenter.
    Every connected component above `lo` is guaranteed a seed, so a
    medium-confidence roof between 0.45 and 0.72 cannot be silently
    erased - which is the under-detection this replaces.
  * Then the package's own shadow / vegetation / shape filter, given
    the probability map, so its confidence floor works as intended.

No SAM. The satellite half of this platform previously took its
instances from SAM 3.1 with HiSup as a prior; this is HiSup weights
only, end to end.

Only `tile` and `overlap` are reachable from outside, because the
caller works in windows and the script assumes a whole AOI. The
thresholds - lo 0.45, core 0.72, scales 1x and 2x - are the script's
own and are left alone.
"""
import cv2
import numpy as np
import torch
from scipy import ndimage as ndi
from shapely.geometry import MultiPolygon, Polygon
from skimage.measure import regionprops
from skimage.segmentation import watershed

from shadow_shape_filter import filter_and_regularize_buildings

IMAGENET_MEAN = np.array([123.675, 116.280, 103.530], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([58.395, 57.120, 57.375], dtype=np.float32).reshape(3, 1, 1)


@torch.no_grad()
def predict_prob_map_at_scale(rgb, model, device, scale_factor=1.0, tile=512, overlap=128):
    H0, W0 = rgb.shape[:2]
    if abs(scale_factor - 1.0) > 0.02:
        Ws = max(tile, int(round(W0 * scale_factor)))
        Hs = max(tile, int(round(H0 * scale_factor)))
        interp = cv2.INTER_CUBIC if scale_factor > 1.0 else cv2.INTER_AREA
        im = cv2.resize(rgb, (Ws, Hs), interpolation=interp)
    else:
        im = rgb
        Hs, Ws = H0, W0

    step = tile - overlap
    r_starts = [0] if Hs <= tile else list(range(0, Hs - tile + 1, step))
    if Hs > tile and r_starts[-1] + tile < Hs:
        r_starts.append(Hs - tile)
    c_starts = [0] if Ws <= tile else list(range(0, Ws - tile + 1, step))
    if Ws > tile and c_starts[-1] + tile < Ws:
        c_starts.append(Ws - tile)

    # Smooth distance weight window avoids seam artifacts
    w_pad = np.ones((tile + 2, tile + 2), dtype=np.float32)
    w_pad[0, :] = w_pad[-1, :] = w_pad[:, 0] = w_pad[:, -1] = 0
    win_w = ndi.distance_transform_edt(w_pad)[1:-1, 1:-1].astype(np.float32) + 1e-3

    prob_acc = np.zeros((Hs, Ws), dtype=np.float32)
    w_acc = np.zeros((Hs, Ws), dtype=np.float32)
    mean_t = torch.from_numpy(IMAGENET_MEAN).to(device).unsqueeze(0)
    std_t = torch.from_numpy(IMAGENET_STD).to(device).unsqueeze(0)

    for r in r_starts:
        for c in c_starts:
            crop = im[r:r + tile, c:c + tile]
            ch, cw = crop.shape[:2]
            if ch < tile or cw < tile:
                crop_pad = cv2.copyMakeBorder(crop, 0, tile - ch, 0, tile - cw, cv2.BORDER_REFLECT)
            else:
                crop_pad = crop
            t = torch.from_numpy(np.ascontiguousarray(crop_pad.transpose(2, 0, 1))).float().to(device).unsqueeze(0)
            t = (t - mean_t) / std_t
            out, _ = model(t, [{"height": tile, "width": tile, "filename": "t.png"}])
            mp = np.asarray(out["mask_pred"][0], dtype=np.float32)
            if mp.shape != (tile, tile):
                mp = cv2.resize(mp, (tile, tile), interpolation=cv2.INTER_LINEAR)
            prob_acc[r:r + ch, c:c + cw] += mp[:ch, :cw] * win_w[:ch, :cw]
            w_acc[r:r + ch, c:c + cw] += win_w[:ch, :cw]

    prob = prob_acc / np.maximum(w_acc, 1e-6)
    if (Hs, Ws) != (H0, W0):
        prob = cv2.resize(prob, (W0, H0), interpolation=cv2.INTER_LINEAR)
    return prob


def watershed_instances(prob_map, lo=0.45, core=0.72, min_px=40):
    fg = prob_map > lo
    if not fg.any():
        return []
    fg = ndi.binary_fill_holes(fg)
    fg_cc, n_cc = ndi.label(fg)

    seeds = ndi.binary_opening(prob_map > core, np.ones((3, 3), dtype=bool))
    lbl, k = ndi.label(seeds)
    if k > 0:
        sz = ndi.sum(np.ones(lbl.shape, np.uint8), lbl, range(1, k + 1))
        drop = [i + 1 for i, v in enumerate(sz) if v < max(10, min_px // 4)]
        if drop:
            lbl, k = ndi.label(seeds & ~np.isin(lbl, drop))

    # Guarantee every connected component of fg has at least one seed so
    # medium-confidence roofs (0.45..0.72) are never silently erased by watershed.
    next_id = k + 1
    for cc_id in range(1, n_cc + 1):
        cc_mask = (fg_cc == cc_id)
        if int(cc_mask.sum()) < min_px:
            continue
        if not (lbl[cc_mask] > 0).any():
            sub_thr = max(lo, float(np.percentile(prob_map[cc_mask], 65)))
            lbl[cc_mask & (prob_map >= sub_thr)] = next_id
            next_id += 1

    lab = watershed(-prob_map, lbl, mask=fg)

    polys = []
    for prop in regionprops(lab):
        if prop.area < min_px:
            continue
        inst_mask = (lab == prop.label).astype(np.uint8)
        cnts, _ = cv2.findContours(inst_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in cnts:
            if cv2.contourArea(cnt) < min_px:
                continue
            pts = cnt.squeeze(1)
            if len(pts) >= 3:
                p = Polygon(pts)
                if not p.is_valid:
                    p = p.buffer(0)
                if isinstance(p, MultiPolygon):
                    p = max(p.geoms, key=lambda g: g.area)
                if isinstance(p, Polygon) and p.is_valid and p.area >= min_px:
                    polys.append(p)
    return polys


def extract_clean_buildings(
    rgb,
    model,
    device,
    gsd_m=0.30,
    ndvi=None,
    scales=(1.0, 2.0),
    lo=0.45,
    core=0.72,
    min_area_m2=12.0,
):
    # Fuse 1x native and 2x upsampled probability maps (mean fusion kills single-scale noise!)
    prob_maps = [predict_prob_map_at_scale(rgb, model, device, scale_factor=s) for s in scales]
    prob = np.mean(prob_maps, axis=0) if len(prob_maps) > 1 else prob_maps[0]

    min_px = max(20, int(round(min_area_m2 / (gsd_m ** 2))))
    raw_polys = watershed_instances(prob, lo=lo, core=core, min_px=min_px)
    clean_polys, stats = filter_and_regularize_buildings(
        raw_polys,
        rgb,
        prob_map=prob,
        ndvi_map=ndvi,
        gsd_m=gsd_m,
        min_area_m2=min_area_m2,
        regularize=True,
    )
    return clean_polys, prob, stats


