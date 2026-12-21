"""Satellite building delineation and change - the HiSup satellite V3 package.

The functions below are copied UNCHANGED from the package's
test_hisup_change.py (lines 111-718): probability-domain co-registration,
shadow-gated raw + CLAHE probability fusion at 1x and 2x, smoothed watershed
instances, the 3-tier CAD regulariser, the eroded-core shadow / vegetation
filter with strict overlap removal, and shift-tolerant change matching.

Only extract_buildings() at the bottom is this platform's: it runs the
package's per-epoch steps on one window - exactly what the script's main()
does for each date - and moves the result to pixel centres (+0.5 px), as the
script does when it writes map coordinates.
"""
import numpy as np
import cv2
import torch
from scipy import ndimage as ndi
from skimage.measure import regionprops
from skimage.segmentation import watershed
from shapely.geometry import Polygon, MultiPolygon, box as sbox
from shapely.affinity import rotate, affine_transform, translate
from shapely.ops import unary_union
from shapely.strtree import STRtree

IMAGENET_MEAN = np.array([123.675, 116.280, 103.530], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([58.395, 57.120, 57.375], dtype=np.float32).reshape(3, 1, 1)


def _ncc_score(a, b):
    am, bm = a - a.mean(), b - b.mean()
    denom = float(np.sqrt((am * am).sum() * (bm * bm).sum()))
    return float((am * bm).sum() / (denom + 1e-8))


def align_epoch1_by_prob(prob1, prob2, rgb1_raw, gsd_m=0.30, max_shift_m=18.0):
    """Co-register 2017 -> 2026 using HiSup building probability maps (shadow/color invariant)
    via global NCC + bounded ECC Affine + smooth local blockwise residual refinement."""
    H, W = prob2.shape
    if (prob1 > 0.35).sum() < 300 or (prob2 > 0.35).sum() < 300:
        return prob1, rgb1_raw, 0.0, 0.0, _ncc_score(prob1, prob2), "skip_sparse"

    pad = max(16, min(H // 4, W // 4, int(round(max_shift_m / max(gsd_m, 0.1)))))
    res = cv2.matchTemplate(prob2.astype(np.float32), prob1[pad:-pad, pad:-pad].astype(np.float32), cv2.TM_CCOEFF_NORMED)
    _, ncc0, _, loc = cv2.minMaxLoc(res)
    if ncc0 < 0.25:
        return prob1, rgb1_raw, 0.0, 0.0, float(ncc0), "skip_low_ncc"
    dy0, dx0 = float(loc[1] - pad), float(loc[0] - pad)
    py, px = loc[1], loc[0]
    if 0 < px < res.shape[1] - 1:
        den = 2.0 * (res[py, px - 1] - 2.0 * res[py, px] + res[py, px + 1])
        if abs(den) > 1e-6:
            dx0 += float(np.clip((res[py, px - 1] - res[py, px + 1]) / den, -0.5, 0.5))
    if 0 < py < res.shape[0] - 1:
        den = 2.0 * (res[py - 1, px] - 2.0 * res[py, px] + res[py + 1, px])
        if abs(den) > 1e-6:
            dy0 += float(np.clip((res[py - 1, px] - res[py + 1, px]) / den, -0.5, 0.5))

    M_best = np.array([[1.0, 0.0, dx0], [0.0, 1.0, dy0]], dtype=np.float32)
    p1_trans = cv2.warpAffine(prob1, M_best, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    best_score = _ncc_score(p1_trans[pad:-pad, pad:-pad], prob2[pad:-pad, pad:-pad])
    mode = "prob_trans"

    # Only refine to 6-DOF ECC Affine if buildings cover ALL 4 quadrants (>= 5% each; prevents corner-tilt)
    hh, hw = H // 2, W // 2
    n_quads = sum(
        1 for qr in (0, hh) for qc in (0, hw)
        if (prob2[qr:qr + hh, qc:qc + hw] > 0.40).sum() >= max(150, int(0.05 * hh * hw))
    )
    if n_quads == 4:
        p1_s = cv2.GaussianBlur(prob1.astype(np.float32), (5, 5), 1.2)
        p2_s = cv2.GaussianBlur(prob2.astype(np.float32), (5, 5), 1.2)
        W_ecc = np.array([[1.0, 0.0, -dx0], [0.0, 1.0, -dy0]], dtype=np.float32)
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-4)
        try:
            cv2.findTransformECC(p2_s, p1_s, W_ecc, cv2.MOTION_AFFINE, crit)
            M_ecc = cv2.invertAffineTransform(W_ecc).astype(np.float32)
            if np.abs(M_ecc[:, :2] - np.eye(2)).max() < 0.04 and abs(M_ecc[0, 2]) <= pad + 4 and abs(M_ecc[1, 2]) <= pad + 4:
                p1_ecc = cv2.warpAffine(prob1, M_ecc, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
                score_ecc = _ncc_score(p1_ecc[pad:-pad, pad:-pad], prob2[pad:-pad, pad:-pad])
                if score_ecc > best_score + 0.002:
                    M_best, best_score, mode = M_ecc, score_ecc, "prob_affine"
        except cv2.error:
            pass

    p1_aff = cv2.warpAffine(prob1, M_best, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    # Smooth 3x3 local residual refinement (handles intra-tile ECW shear)
    res_dx = np.zeros((3, 3), dtype=np.float32)
    res_dy = np.zeros((3, 3), dtype=np.float32)
    res_w = np.zeros((3, 3), dtype=np.float32)
    if H >= 420 and W >= 420:
        lpad = max(8, min(14, int(round(3.5 / max(gsd_m, 0.1)))))
        xs_b = np.linspace(0, W, 4, dtype=int)
        ys_b = np.linspace(0, H, 4, dtype=int)
        for gy in range(3):
            for gx in range(3):
                r0, r1 = int(ys_b[gy]), int(ys_b[gy + 1])
                c0, c1 = int(xs_b[gx]), int(xs_b[gx + 1])
                a = p1_aff[r0 + lpad:r1 - lpad, c0 + lpad:c1 - lpad].astype(np.float32)
                b = prob2[r0:r1, c0:c1].astype(np.float32)
                if a.shape[0] > 32 and a.shape[1] > 32 and (a > 0.35).sum() >= 150 and (b > 0.35).sum() >= 150:
                    rq = cv2.matchTemplate(b, a, cv2.TM_CCOEFF_NORMED)
                    _, qm, _, ql = cv2.minMaxLoc(rq)
                    ldy, ldx = float(ql[1] - lpad), float(ql[0] - lpad)
                    # Sub-pixel parabolic refinement
                    py, px = ql[1], ql[0]
                    if 0 < px < rq.shape[1] - 1:
                        den = 2.0 * (rq[py, px - 1] - 2.0 * rq[py, px] + rq[py, px + 1])
                        if abs(den) > 1e-6:
                            ldx += float(np.clip((rq[py, px - 1] - rq[py, px + 1]) / den, -0.5, 0.5))
                    if 0 < py < rq.shape[0] - 1:
                        den = 2.0 * (rq[py - 1, px] - 2.0 * rq[py, px] + rq[py + 1, px])
                        if abs(den) > 1e-6:
                            ldy += float(np.clip((rq[py - 1, px] - rq[py + 1, px]) / den, -0.5, 0.5))
                    if qm >= 0.55 and np.hypot(ldx, ldy) <= 6.0:
                        res_dx[gy, gx] = ldx
                        res_dy[gy, gx] = ldy
                        res_w[gy, gx] = float(qm)

    # Single combined remap from 2026 pixel grid back to raw 2017 coordinates
    gx_f, gy_f = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    if res_w.sum() > 0:
        # Extrapolate valid anchor blocks smoothly so edge buildings next to empty parks keep local shift
        valid = (res_w > 0).astype(np.float32)
        num_x = cv2.GaussianBlur(res_dx * res_w, (3, 3), 1.0)
        num_y = cv2.GaussianBlur(res_dy * res_w, (3, 3), 1.0)
        den_w = cv2.GaussianBlur(res_w, (3, 3), 1.0)
        filled_x = np.where(den_w > 1e-5, num_x / np.maximum(den_w, 1e-5), 0.0).astype(np.float32)
        filled_y = np.where(den_w > 1e-5, num_y / np.maximum(den_w, 1e-5), 0.0).astype(np.float32)
        dx_grid = cv2.resize(filled_x, (W, H), interpolation=cv2.INTER_LINEAR)
        dy_grid = cv2.resize(filled_y, (W, H), interpolation=cv2.INTER_LINEAR)
        x_aff = gx_f - dx_grid
        y_aff = gy_f - dy_grid
        mode = f"{mode}+local"
    else:
        x_aff, y_aff = gx_f, gy_f

    W_inv = cv2.invertAffineTransform(M_best).astype(np.float32)
    map_x = W_inv[0, 0] * x_aff + W_inv[0, 1] * y_aff + W_inv[0, 2]
    map_y = W_inv[1, 0] * x_aff + W_inv[1, 1] * y_aff + W_inv[1, 2]

    prob1_aligned = np.clip(cv2.remap(prob1.astype(np.float32), map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT), 0.0, 1.0)
    rgb1_aligned = np.zeros_like(rgb1_raw)
    for c in range(3):
        rgb1_aligned[..., c] = np.clip(cv2.remap(rgb1_raw[..., c], map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT), 0, 255).astype(np.uint8)

    final_ncc = _ncc_score(prob1_aligned[pad:-pad, pad:-pad], prob2[pad:-pad, pad:-pad])
    if final_ncc < best_score - 0.005:
        # Safety fallback to pure affine/trans if local grid degraded NCC
        rgb1_aff = np.zeros_like(rgb1_raw)
        for c in range(3):
            rgb1_aff[..., c] = cv2.warpAffine(rgb1_raw[..., c], M_best, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        return p1_aff, rgb1_aff, float(M_best[1, 2]), float(M_best[0, 2]), best_score, mode.replace("+local", "")

    return prob1_aligned, rgb1_aligned, float(M_best[1, 2]), float(M_best[0, 2]), final_ncc, mode


# ---------------------------------------------------------------------------
# 2. Contrast Enhancement & Tiled Probability Fusion + Smoothed Watershed
# ---------------------------------------------------------------------------
def enhance_contrast(rgb, clip=2.0, gamma=1.0):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
    out = cv2.cvtColor(cv2.merge([clahe.apply(l_ch), a_ch, b_ch]), cv2.COLOR_LAB2RGB)
    if abs(gamma - 1.0) > 0.02:
        lut = np.clip(((np.arange(256) / 255.0) ** gamma) * 255.0, 0, 255).astype(np.uint8)
        out = cv2.LUT(out, lut)
    return out


@torch.no_grad()
def predict_prob_map(rgb, model, device, scales=(1.0, 2.0), tile=512, overlap=128, clahe_gamma=None):
    H0, W0 = rgb.shape[:2]
    mean_t = torch.from_numpy(IMAGENET_MEAN).to(device).unsqueeze(0)
    std_t = torch.from_numpy(IMAGENET_STD).to(device).unsqueeze(0)

    w_pad = np.ones((tile + 2, tile + 2), dtype=np.float32)
    w_pad[0, :] = w_pad[-1, :] = w_pad[:, 0] = w_pad[:, -1] = 0
    win_w = ndi.distance_transform_edt(w_pad)[1:-1, 1:-1].astype(np.float32) + 1e-3

    # Run both Raw + CLAHE-enhanced RGB when clahe_gamma is given (recovers blown-out white glare & dark roofs)
    rgb_variants = [rgb]
    if clahe_gamma is not None:
        rgb_variants.append(enhance_contrast(rgb, clip=2.0, gamma=clahe_gamma))

    # Separate Raw vs CLAHE scale averages so CLAHE recovers glare/bright roofs
    # WITHOUT artificially boosting pitch-black cast shadows into buildings.
    scale_probs = []
    for var_rgb in rgb_variants:
        per_scale = []
        for s in scales:
            if abs(s - 1.0) > 0.02:
                Ws, Hs = max(tile, int(round(W0 * s))), max(tile, int(round(H0 * s)))
                im = cv2.resize(var_rgb, (Ws, Hs), interpolation=cv2.INTER_CUBIC if s > 1.0 else cv2.INTER_AREA)
            else:
                im, Hs, Ws = var_rgb, H0, W0

            step = tile - overlap
            rs = [0] if Hs <= tile else list(range(0, Hs - tile + 1, step))
            if Hs > tile and rs[-1] + tile < Hs:
                rs.append(Hs - tile)
            cs = [0] if Ws <= tile else list(range(0, Ws - tile + 1, step))
            if Ws > tile and cs[-1] + tile < Ws:
                cs.append(Ws - tile)

            p_acc = np.zeros((Hs, Ws), dtype=np.float32)
            w_acc = np.zeros((Hs, Ws), dtype=np.float32)
            for r in rs:
                for c in cs:
                    crop = im[r:r + tile, c:c + tile]
                    ch, cw = crop.shape[:2]
                    pad_im = cv2.copyMakeBorder(crop, 0, tile - ch, 0, tile - cw, cv2.BORDER_REFLECT) if (ch < tile or cw < tile) else crop
                    t = torch.from_numpy(np.ascontiguousarray(pad_im.transpose(2, 0, 1))).float().to(device).unsqueeze(0)
                    t = (t - mean_t) / std_t
                    out, _ = model(t, [{"height": tile, "width": tile, "filename": "t.png"}])
                    mp = np.asarray(out["mask_pred"][0], dtype=np.float32)
                    if mp.shape != (tile, tile):
                        mp = cv2.resize(mp, (tile, tile), interpolation=cv2.INTER_LINEAR)
                    p_acc[r:r + ch, c:c + cw] += mp[:ch, :cw] * win_w[:ch, :cw]
                    w_acc[r:r + ch, c:c + cw] += win_w[:ch, :cw]
            prob = p_acc / np.maximum(w_acc, 1e-6)
            if (Hs, Ws) != (H0, W0):
                prob = cv2.resize(prob, (W0, H0), interpolation=cv2.INTER_LINEAR)
            per_scale.append(prob)
        scale_probs.append(np.mean(per_scale, axis=0) if len(per_scale) > 1 else per_scale[0])

    if len(scale_probs) == 1:
        return scale_probs[0]
    p_raw, p_clh = scale_probs[0], scale_probs[1]
    l_ch = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[:, :, 0]
    v_ch = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 2]
    dark_sh = (l_ch < 45) & (v_ch < 50)
    return np.where(dark_sh, np.minimum(p_raw, p_clh), 0.5 * (p_raw + p_clh))


def prob_to_instances(prob, rgb, ndvi=None, gsd_m=0.30, lo=0.52, core=0.83, min_area_m2=12.0):
    min_px = max(20, int(round(min_area_m2 / (gsd_m ** 2))))
    fg = prob > lo
    if not fg.any():
        return []
    fg = ndi.binary_fill_holes(fg)

    # Recover saturated white/cream roof wings without distorting alleys
    bright_wing = (rgb.mean(axis=2) >= 218) & (rgb.max(axis=2) >= 228) & (prob >= 0.22)
    if bright_wing.any():
        dil_core = ndi.binary_dilation(prob > core, iterations=max(2, int(round(5.0 / max(gsd_m, 0.1)))))
        comb = fg | (bright_wing & dil_core)
        c_lbl, _ = ndi.label(comb)
        keep_ids = np.unique(c_lbl[fg])
        fg = np.isin(c_lbl, keep_ids[keep_ids > 0])
        fg = ndi.binary_fill_holes(fg)

    fg_cc, n_cc = ndi.label(fg)

    prob_s = ndi.gaussian_filter(prob, sigma=0.85)
    seeds = ndi.binary_opening(prob_s > core, np.ones((3, 3), bool))
    lbl, k = ndi.label(seeds)
    if k > 0:
        sz = ndi.sum(np.ones(lbl.shape, np.uint8), lbl, range(1, k + 1))
        drop = [i + 1 for i, v in enumerate(sz) if v < max(10, min_px // 4)]
        if drop:
            lbl, k = ndi.label(seeds & ~np.isin(lbl, drop))

    next_id = k + 1
    for cc_id in range(1, n_cc + 1):
        m = (fg_cc == cc_id)
        if int(m.sum()) >= min_px and not (lbl[m] > 0).any():
            thr = max(lo, float(np.percentile(prob_s[m], 65)))
            sm = ndi.binary_opening(m & (prob_s >= thr), np.ones((3, 3), bool))
            lbl[sm if sm.any() else (m & (prob_s >= thr))] = next_id
            next_id += 1

    lab = watershed(-prob_s, lbl, mask=fg)
    hsv_v = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 2]
    lab_l = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[:, :, 0]
    rf, gf, bf = rgb[:, :, 0].astype(np.float32), rgb[:, :, 1].astype(np.float32), rgb[:, :, 2].astype(np.float32)
    is_veg = ((2.0 * gf - rf - bf) / 255.0 > 0.12) & ((gf - rf) / (gf + rf + 1e-3) > 0.07)
    if ndvi is not None:
        is_veg = is_veg | (ndvi > 0.27)

    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    polys = []
    for prop in regionprops(lab):
        if prop.area < min_px:
            continue
        r0, c0, r1, c1 = prop.bbox
        inst_m = (lab[r0:r1, c0:c1] == prop.label)
        p_sub = prob[r0:r1, c0:c1]
        v_sub, l_sub = hsv_v[r0:r1, c0:c1], lab_l[r0:r1, c0:c1]
        veg_sub = is_veg[r0:r1, c0:c1]

        # Only trim low-probability outer cast shadows / trees; never carve holes inside confident roofs
        v_p85 = float(np.percentile(v_sub[inst_m], 85))
        if v_p85 > 95.0:
            sh_thr = min(64.0, 0.45 * v_p85)
            outer_shadow = (v_sub < sh_thr) & (l_sub < sh_thr) & (p_sub < 0.58)
            outer_veg = veg_sub & (p_sub < 0.58)
            trimmed = inst_m & (~outer_shadow) & (~outer_veg)
            trimmed = cv2.morphologyEx(trimmed.astype(np.uint8), cv2.MORPH_CLOSE, k_close) > 0
            trimmed = ndi.binary_fill_holes(trimmed)
            tc_lbl, tc_n = ndi.label(trimmed)
            if tc_n > 1:
                tc_sz = ndi.sum(np.ones(trimmed.shape, np.uint8), tc_lbl, range(1, tc_n + 1))
                trimmed = (tc_lbl == (int(np.argmax(tc_sz)) + 1))
            if int(trimmed.sum()) >= min_px:
                inst_m = trimmed

        cnts, _ = cv2.findContours(inst_m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in cnts:
            if cv2.contourArea(cnt) >= min_px and len(cnt) >= 3:
                pts = cnt.squeeze(1) + np.array([c0, r0])
                p = Polygon(pts)
                if not p.is_valid:
                    p = p.buffer(0)
                if isinstance(p, MultiPolygon):
                    p = max(p.geoms, key=lambda g: g.area)
                if isinstance(p, Polygon) and p.is_valid and p.area >= min_px:
                    polys.append(p)
    return polys


# ---------------------------------------------------------------------------
# 3. CAD Regularization, Shadow/Veg Filter & Overlap Resolution
# ---------------------------------------------------------------------------
def _largest_poly(g):
    if g is None or g.is_empty:
        return None
    if g.geom_type == "Polygon":
        return g
    polys = [x for x in getattr(g, "geoms", []) if x.geom_type == "Polygon" and x.area > 0]
    return max(polys, key=lambda x: x.area) if polys else None


def _best_axis_rect(rp, mask=None, minx=None, miny=None):
    rp = _largest_poly(rp)
    if rp is None:
        return sbox(0, 0, 1, 1), 0.0
    if mask is None:
        minx, miny, maxx, maxy = rp.bounds
        W, H = int(np.ceil(maxx - minx)) + 2, int(np.ceil(maxy - miny)) + 2
        if maxx - minx < 3 or maxy - miny < 3:
            return sbox(minx, miny, maxx, maxy), 0.0
        mask = np.zeros((H, W), np.uint8)
        pts = np.round(np.array(rp.exterior.coords) - np.array([minx - 1.0, miny - 1.0])).astype(np.int32)
        cv2.fillPoly(mask, [pts], 1)

    rc, cc = mask.sum(1), mask.sum(0)
    mr, mc_v = max(1, int(rc.max())), max(1, int(cc.max()))
    best_r, best_iou = sbox(*rp.bounds), 0.0
    for frac in (0.18, 0.28, 0.38, 0.48):
        ys, xs = np.where(rc >= frac * mr)[0], np.where(cc >= frac * mc_v)[0]
        if len(ys) < 2 or len(xs) < 2:
            continue
        cand = sbox(minx - 1.0 + xs[0], miny - 1.0 + ys[0], minx - 1.0 + xs[-1], miny - 1.0 + ys[-1])
        inter = rp.intersection(cand).area
        iou = inter / (rp.area + cand.area - inter + 1e-6)
        if iou > best_iou:
            best_iou, best_r = iou, cand
    return best_r, best_iou


def _orthogonal_grid_fit(rp, step_px=4.0):
    minx, miny, maxx, maxy = rp.bounds
    gw = max(2, int(np.ceil((maxx - minx) / step_px)) + 2)
    gh = max(2, int(np.ceil((maxy - miny) / step_px)) + 2)
    if gw < 3 or gh < 3:
        return sbox(minx, miny, maxx, maxy)
    sub = 2
    hi = np.zeros((gh * sub, gw * sub), np.uint8)
    coords = np.array(rp.exterior.coords)
    gpts = np.round((coords - np.array([minx - step_px, miny - step_px])) / (step_px / sub)).astype(np.int32)
    cv2.fillPoly(hi, [gpts], 1)
    grid = (hi.reshape(gh, sub, gw, sub).mean(axis=(1, 3)) >= 0.45).astype(np.uint8)
    grid = cv2.morphologyEx(grid, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
    if not grid.any():
        return sbox(minx, miny, maxx, maxy)
    ys, xs = np.where(grid > 0)
    u = unary_union([sbox(minx + (x - 1) * step_px, miny + (y - 1) * step_px, minx + x * step_px, miny + y * step_px) for y, x in zip(ys, xs)])
    u = _largest_poly(u)
    return u.simplify(0.2, preserve_topology=True) if (u is not None and u.is_valid and u.area > 16) else sbox(minx, miny, maxx, maxy)


def _dominant_wall_angle(poly):
    """Circular 4*theta length-squared weighted wall orientation (mod 90 deg) so long roof walls dominate."""
    ps = poly.simplify(1.8, preserve_topology=True)
    coords = np.array(ps.exterior.coords)
    if len(coords) >= 4:
        diffs = np.diff(coords, axis=0)
        lens = np.hypot(diffs[:, 0], diffs[:, 1])
        keep = lens >= 6.0
        if np.any(keep):
            th = np.arctan2(diffs[keep, 1], diffs[keep, 0])
            w = lens[keep] ** 2
            ang4 = np.arctan2(np.sum(w * np.sin(4.0 * th)), np.sum(w * np.cos(4.0 * th)))
            return float(np.degrees(0.25 * ang4)) % 90.0
    mc = np.array(poly.minimum_rotated_rectangle.exterior.coords)[:-1]
    e0, e1 = mc[1] - mc[0], mc[2] - mc[1]
    long_e = e0 if np.hypot(*e0) >= np.hypot(*e1) else e1
    return float(np.degrees(np.arctan2(long_e[1], long_e[0]))) % 90.0


def regularize_footprint(poly, rect_iou_thresh=0.77):
    """Strict CAD regularizer: 1-Rect -> 2-Rect L/T shape -> Coarse 90-deg Grid (zero zigzags/spikes)."""
    if poly.area < 16:
        return poly
    ang = _dominant_wall_angle(poly)
    cen = poly.centroid
    rp = rotate(poly, -ang, origin=cen)
    if not rp.is_valid:
        rp = _largest_poly(rp.buffer(0)) or rp

    minx, miny, maxx, maxy = rp.bounds
    W, H = int(np.ceil(maxx - minx)) + 2, int(np.ceil(maxy - miny)) + 2
    if maxx - minx < 3 or maxy - miny < 3:
        return poly
    mask = np.zeros((H, W), np.uint8)
    pts = np.round(np.array(rp.exterior.coords) - np.array([minx - 1.0, miny - 1.0])).astype(np.int32)
    cv2.fillPoly(mask, [pts], 1)

    best_r, best_iou = _best_axis_rect(rp, mask, minx, miny)
    if best_iou >= rect_iou_thresh:
        out = rotate(best_r, ang, origin=cen)
        return out if out.is_valid else poly

    # Two-rectangle L/T-shape decomposition
    best_2, best_2_iou = best_r, best_iou
    rc, cc = mask.sum(1), mask.sum(0)
    cuts_y = sorted(set([int(len(rc) * f) for f in (0.3, 0.4, 0.5, 0.6, 0.7)] + [int(np.argmax(np.abs(np.diff(rc.astype(float)))))]))
    cuts_x = sorted(set([int(len(cc) * f) for f in (0.3, 0.4, 0.5, 0.6, 0.7)] + [int(np.argmax(np.abs(np.diff(cc.astype(float)))))]))

    def eval_split(g1, g2):
        nonlocal best_2, best_2_iou
        g1, g2 = _largest_poly(g1), _largest_poly(g2)
        if g1 is None or g2 is None or g1.area < 18 or g2.area < 18:
            return
        r1, _ = _best_axis_rect(g1)
        r2, _ = _best_axis_rect(g2)
        b1, b2 = r1.bounds, r2.bounds
        if min(b1[2] - b1[0], b1[3] - b1[1]) < 6.5 or min(b2[2] - b2[0], b2[3] - b2[1]) < 6.5:
            return
        u = r1.union(r2)
        if not u.is_valid or u.geom_type != "Polygon":
            return
        inter = rp.intersection(u).area
        iou = inter / (rp.area + u.area - inter + 1e-6)
        if iou > best_2_iou:
            best_2_iou, best_2 = iou, u

    for cy in cuts_y:
        if 4 < cy < H - 4:
            y_cut = miny - 1.0 + cy
            eval_split(rp.intersection(sbox(minx - 1, miny - 1, maxx + 1, y_cut)), rp.intersection(sbox(minx - 1, y_cut, maxx + 1, maxy + 1)))
    for cx in cuts_x:
        if 4 < cx < W - 4:
            x_cut = minx - 1.0 + cx
            eval_split(rp.intersection(sbox(minx - 1, miny - 1, x_cut, maxy + 1)), rp.intersection(sbox(x_cut, miny - 1, maxx + 1, maxy + 1)))

    if best_2_iou >= 0.75:
        out = rotate(best_2, ang, origin=cen)
        if out.is_valid and out.area >= 16:
            return out

    og = _orthogonal_grid_fit(rp, step_px=4.0)
    inter_o = rp.intersection(og).area
    iou_o = inter_o / (rp.area + og.area - inter_o + 1e-6)
    chosen = og if iou_o >= best_2_iou else best_2
    out = rotate(chosen, ang, origin=cen)
    return out if (out.is_valid and out.area >= 16) else rotate(best_r, ang, origin=cen)


def filter_and_resolve(polys, rgb, prob, ndvi=None, gsd_m=0.30, min_area_m2=12.0):
    if not polys:
        return [], {}
    H, W = rgb.shape[:2]
    hsv_v = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 2]
    lab_l = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[:, :, 0]
    v_img_med = float(np.median(hsv_v[hsv_v > 0])) if np.any(hsv_v > 0) else 90.0
    eff_v_abs = min(42.0, max(24.0, 0.50 * v_img_med))
    eff_v_rel = min(55.0, max(32.0, 0.62 * v_img_med))
    pad = max(8, int(round(3.5 / gsd_m)))
    k_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1))

    kept, rej = [], {}
    def bump(k): rej[k] = rej.get(k, 0) + 1

    for p in polys:
        p = regularize_footprint(p)
        area_m2 = p.area * (gsd_m ** 2)
        if area_m2 < min_area_m2:
            bump("tiny"); continue
        if p.area / max(p.convex_hull.area, 1e-6) < 0.62:
            bump("irregular"); continue
        mc = np.array(p.minimum_rotated_rectangle.exterior.coords)[:-1]
        s0, s1 = np.hypot(*(mc[1] - mc[0])) * gsd_m, np.hypot(*(mc[2] - mc[1])) * gsd_m
        short_m, long_m = min(s0, s1), max(s0, s1)
        if short_m < 2.2 or (area_m2 < 350.0 and long_m / max(short_m, 1e-3) > 5.5):
            bump("sliver"); continue

        b = p.bounds
        x0, y0 = max(0, int(np.floor(b[0])) - pad), max(0, int(np.floor(b[1])) - pad)
        x1, y1 = min(W, int(np.ceil(b[2])) + pad), min(H, int(np.ceil(b[3])) + pad)
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(m, [np.round(np.array(p.exterior.coords)[:, :2] - np.array([x0, y0])).astype(np.int32)], 1)
        mb = m > 0
        if int(mb.sum()) < 9:
            continue
        ring = (cv2.dilate(m, k_ring) > 0) & (~mb)

        p_mean = float(np.mean(prob[y0:y1, x0:x1][mb]))
        p_p80 = float(np.percentile(prob[y0:y1, x0:x1][mb], 80))
        if p_mean < 0.42 or p_p80 < 0.52:
            bump("low_prob"); continue

        # Evaluate shadow brightness inside the eroded interior core so neighboring white walls never taint it
        core_m = cv2.erode(m, np.ones((5, 5), np.uint8)) > 0
        if int(core_m.sum()) < 9:
            core_m = cv2.erode(m, np.ones((3, 3), np.uint8)) > 0
        if int(core_m.sum()) < 9:
            core_m = mb

        v_in, l_in = hsv_v[y0:y1, x0:x1][core_m], lab_l[y0:y1, x0:x1][core_m]
        v_med, v_p75, v_p90 = float(np.median(v_in)), float(np.percentile(v_in, 75)), float(np.percentile(v_in, 90))
        l_med = float(np.median(l_in))
        frac_dark = float(np.mean((v_in < 48) & (l_in < 38)))
        ring_v80 = float(np.percentile(hsv_v[y0:y1, x0:x1][ring], 80)) if ring.any() else v_p75

        if (
            (l_med < 23.0)
            or (v_med < 36.0 and l_med < 31.0)
            or (l_med < 26.0 and p_mean < 0.82)
            or (frac_dark >= 0.52 and p_mean < 0.78 and ring_v80 > 1.65 * max(v_med, 1.0))
            or (v_p75 < eff_v_abs and l_med < eff_v_abs and p_mean < 0.80)
            or (
                p_mean < 0.74 and v_med < eff_v_rel and l_med < eff_v_rel
                and ring_v80 > 1.90 * max(v_med, 1.0) and v_p90 < max(90.0, 0.98 * v_img_med)
            )
        ):
            bump("shadow"); continue

        if ndvi is not None:
            ndvi_m = float(np.mean(ndvi[y0:y1, x0:x1][mb]))
            if ndvi_m > 0.24 or (ndvi_m > 0.218 and (p_mean < 0.75 or l_med < 65.0)):
                bump("veg_ndvi"); continue
        rgb_in = rgb[y0:y1, x0:x1][mb].astype(np.float32)
        exg = float(np.mean((2.0 * rgb_in[:, 1] - rgb_in[:, 0] - rgb_in[:, 2]) / 255.0))
        gr = float(np.mean((rgb_in[:, 1] - rgb_in[:, 0]) / (rgb_in[:, 1] + rgb_in[:, 0] + 1e-3)))
        if exg > 0.09 and gr > 0.05:
            bump("veg_rgb"); continue

        kept.append(p)

    # Strict overlap removal + clean CAD re-regularization of clipped shapes
    min_px = min_area_m2 / (gsd_m ** 2)
    final = []
    for p in sorted(kept, key=lambda g: g.area, reverse=True):
        if not final:
            final.append(p); continue
        tree = STRtree(final)
        cur, drop = p, False
        overlaps = []
        for idx in tree.query(cur):
            other = final[int(idx)]
            if not cur.intersects(other):
                continue
            inter = cur.intersection(other).area
            if inter / max(min(cur.area, other.area), 1e-6) >= 0.35:
                drop = True; break
            if inter > 0.01:
                overlaps.append(other)
        if not drop and overlaps:
            u_ov = unary_union(overlaps)
            diff = _largest_poly(cur.difference(u_ov).buffer(-0.2).buffer(0.2))
            if diff is None or not diff.is_valid or diff.area < min_px:
                drop = True
            else:
                reg_raw = regularize_footprint(diff)
                near_ov = [final[int(idx)] for idx in tree.query(reg_raw) if reg_raw.intersects(final[int(idx)])]
                reg_d = reg_raw.difference(unary_union(near_ov)) if near_ov else reg_raw
                if not reg_d.is_valid:
                    reg_d = reg_d.buffer(0)
                reg_d = _largest_poly(reg_d)
                if reg_d is None or not reg_d.is_valid or reg_d.area < min_px or (reg_d.area / max(reg_d.convex_hull.area, 1e-6) < 0.65):
                    drop = True
                else:
                    cur = reg_d
        if not drop and cur.is_valid and cur.area >= min_px:
            final.append(cur)
    return final, rej


# ---------------------------------------------------------------------------
# 4. Change Matching & Export
# ---------------------------------------------------------------------------
def classify_changes(polys1, polys2, gsd_m=0.30, tol_m=2.5):
    tol_px = tol_m / gsd_m
    b1 = [p.buffer(tol_px) for p in polys1]
    b2 = [p.buffer(tol_px) for p in polys2]
    t1, t2 = (STRtree(b1) if b1 else None), (STRtree(b2) if b2 else None)

    out = []
    for p2 in polys2:
        best_ov, tot_ov, ma1, mids = 0.0, 0.0, 0.0, []
        if t1 is not None:
            for idx in t1.query(p2):
                ov_raw = p2.intersection(polys1[idx]).area / (p2.area + 1e-6)
                ov_buf = p2.intersection(b1[idx]).area / (p2.area + 1e-6)
                if ov_buf > 0.10:
                    mids.append(idx)
                    tot_ov = min(1.0, tot_ov + ov_buf)
                sc = max(ov_raw, 0.75 * ov_buf)
                if sc > best_ov:
                    best_ov, ma1 = sc, polys1[idx].area
        sum_a1 = sum(polys1[i].area for i in mids) if mids else ma1
        if best_ov < 0.18:
            ct = "NEW_CONSTRUCTION"
        elif p2.area > 1.40 * max(sum_a1, 1.0) and (p2.area - sum_a1) * (gsd_m ** 2) > 15.0:
            ct = "EXPANDED"
        elif tot_ov < 0.65 and p2.area < 0.65 * max(ma1, 1.0) and (ma1 - p2.area) * (gsd_m ** 2) > 18.0:
            if len(mids) == 1 and t2 is not None:
                cov1 = sum(polys1[mids[0]].intersection(b2[j]).area for j in t2.query(polys1[mids[0]])) / (polys1[mids[0]].area + 1e-6)
                ct = "PERSISTENT" if cov1 >= 0.65 else "SHRANK"
            else:
                ct = "SHRANK"
        else:
            ct = "PERSISTENT"
        out.append({"polygon": p2, "change_type": ct, "epoch": 2026})

    for p1 in polys1:
        best_ov = 0.0
        if t2 is not None:
            for idx in t2.query(p1):
                best_ov = max(best_ov, p1.intersection(polys2[idx]).area / (p1.area + 1e-6), 0.75 * p1.intersection(b2[idx]).area / (p1.area + 1e-6))
        if best_ov < 0.18:
            out.append({"polygon": p1, "change_type": "REDEVELOPED", "epoch": 2017})
    return out


def extract_buildings(rgb, model, device, gsd_m=0.30, ndvi=None, year=None, min_area_m2=12.0):
    """One window, one date: the package's own steps, in its own order.

    The CLAHE gamma follows the package: 1.15 for the hazy 2017 scene, 0.92
    for 2026. Returns (polygons in the window's pixel frame, at pixel
    centres; rejected counts by reason).
    """
    gamma = 1.15 if (year is not None and int(year) < 2020) else 0.92
    prob = predict_prob_map(rgb, model, device, clahe_gamma=gamma)
    polys = prob_to_instances(prob, rgb, ndvi=ndvi, gsd_m=gsd_m, min_area_m2=min_area_m2)
    final, rej = filter_and_resolve(polys, rgb, prob, ndvi=ndvi, gsd_m=gsd_m, min_area_m2=min_area_m2)
    return [translate(p, 0.5, 0.5) for p in final], rej
