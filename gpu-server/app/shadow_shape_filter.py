"""
Shadow, Vegetation, & Irregular-Detection Filter + Strict 3-Tier CAD Regularizer
================================================================================
Eliminates:
  1. Cast building/tree shadows mistaken for roofs (eroded interior LAB L + HSV V
     + dark-pixel fraction + ring contrast, immune to bright parapet bleed)
  2. Tree canopy / scrub / shaded foliage false positives (NDVI + Excess Green)
  3. Irregular, zigzag, jagged, or overlapping masks via:
     - 4*theta length^2-weighted dominant wall orientation
     - 3-tier CAD regularizer (1-Rect -> 2-Rect L/T -> 1.2 m Orthogonal Grid)
     - Re-regularized strict zero-overlap resolution
"""

import numpy as np
import cv2
from shapely.geometry import Polygon, MultiPolygon, box as sbox
from shapely.affinity import rotate
from shapely.ops import unary_union


def _largest_poly(g):
    if g is None or g.is_empty:
        return None
    if g.geom_type == "Polygon":
        return g
    polys = [x for x in getattr(g, "geoms", []) if x.geom_type == "Polygon" and x.area > 0]
    return max(polys, key=lambda x: x.area) if polys else None


def _dominant_angle_deg(poly: Polygon) -> float:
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
    mrr = poly.minimum_rotated_rectangle
    mc = np.array(mrr.exterior.coords)[:-1]
    if len(mc) >= 4:
        e0, e1 = mc[1] - mc[0], mc[2] - mc[1]
        longest = e0 if np.hypot(*e0) >= np.hypot(*e1) else e1
        return float(np.degrees(np.arctan2(longest[1], longest[0]))) % 90.0
    return 0.0


def _optimal_core_rectangle(rot_poly: Polygon, mask=None, minx=None, miny=None):
    rot_poly = _largest_poly(rot_poly)
    if rot_poly is None:
        return sbox(0, 0, 1, 1), 0.0
    if mask is None:
        minx, miny, maxx, maxy = rot_poly.bounds
        w_f, h_f = maxx - minx, maxy - miny
        if w_f < 3.0 or h_f < 3.0:
            r = sbox(minx, miny, maxx, maxy)
            return r, rot_poly.intersection(r).area / (rot_poly.union(r).area + 1e-6)
        W, H = int(np.ceil(w_f)) + 2, int(np.ceil(h_f)) + 2
        pts = np.round(np.array(rot_poly.exterior.coords) - np.array([minx - 1.0, miny - 1.0])).astype(np.int32)
        mask = np.zeros((H, W), dtype=np.uint8)
        cv2.fillPoly(mask, [pts], 1)

    rc, cc = mask.sum(axis=1), mask.sum(axis=0)
    max_r, max_c = max(1, int(rc.max())), max(1, int(cc.max()))
    best_rect = sbox(*rot_poly.bounds)
    best_iou = 0.0

    for frac in (0.18, 0.28, 0.38, 0.48):
        ys = np.where(rc >= frac * max_r)[0]
        xs = np.where(cc >= frac * max_c)[0]
        if len(ys) < 2 or len(xs) < 2:
            continue
        x0, x1 = minx - 1.0 + float(xs[0]), minx - 1.0 + float(xs[-1])
        y0, y1 = miny - 1.0 + float(ys[0]), miny - 1.0 + float(ys[-1])
        if x1 - x0 < 3.0 or y1 - y0 < 3.0:
            continue
        cand = sbox(x0, y0, x1, y1)
        inter = rot_poly.intersection(cand).area
        iou = inter / (rot_poly.area + cand.area - inter + 1e-6)
        if iou > best_iou:
            best_iou, best_rect = iou, cand
    return best_rect, float(best_iou)


def _orthogonal_grid_fit(rp: Polygon, step_px: float = 4.0) -> Polygon:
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


def crisp_regularize_building(poly: Polygon, rect_iou_thresh: float = 0.77) -> Polygon:
    if poly is None or poly.is_empty or not poly.is_valid or poly.area < 16:
        return poly
    cen = poly.centroid
    ang = _dominant_angle_deg(poly)
    rp = rotate(poly, -ang, origin=cen)
    if not rp.is_valid:
        rp = _largest_poly(rp.buffer(0)) or rp

    minx, miny, maxx, maxy = rp.bounds
    if maxx - minx < 3.0 or maxy - miny < 3.0:
        return poly
    W, H = int(np.ceil(maxx - minx)) + 2, int(np.ceil(maxy - miny)) + 2
    pts = np.round(np.array(rp.exterior.coords) - np.array([minx - 1.0, miny - 1.0])).astype(np.int32)
    mask = np.zeros((H, W), dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 1)

    core_rect, rect_iou = _optimal_core_rectangle(rp, mask, minx, miny)
    if rect_iou >= rect_iou_thresh:
        out = rotate(core_rect, ang, origin=cen)
        return out if out.is_valid else poly

    # Two-rectangle L/T-shape decomposition
    best_2, best_2_iou = core_rect, rect_iou
    rc, cc = mask.sum(1), mask.sum(0)
    cuts_y = sorted(set([int(len(rc) * f) for f in (0.3, 0.4, 0.5, 0.6, 0.7)] + [int(np.argmax(np.abs(np.diff(rc.astype(float)))))]))
    cuts_x = sorted(set([int(len(cc) * f) for f in (0.3, 0.4, 0.5, 0.6, 0.7)] + [int(np.argmax(np.abs(np.diff(cc.astype(float)))))]))

    def eval_split(g1, g2):
        nonlocal best_2, best_2_iou
        g1, g2 = _largest_poly(g1), _largest_poly(g2)
        if g1 is None or g2 is None or g1.area < 18 or g2.area < 18:
            return
        r1, _ = _optimal_core_rectangle(g1)
        r2, _ = _optimal_core_rectangle(g2)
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
            yc = miny - 1.0 + cy
            eval_split(rp.intersection(sbox(minx - 1, miny - 1, maxx + 1, yc)), rp.intersection(sbox(minx - 1, yc, maxx + 1, maxy + 1)))
    for cx in cuts_x:
        if 4 < cx < W - 4:
            xc = minx - 1.0 + cx
            eval_split(rp.intersection(sbox(minx - 1, miny - 1, xc, maxy + 1)), rp.intersection(sbox(xc, miny - 1, maxx + 1, maxy + 1)))

    if best_2_iou >= 0.75:
        out = rotate(best_2, ang, origin=cen)
        if out.is_valid and out.area >= 16:
            return out

    og = _orthogonal_grid_fit(rp, step_px=4.0)
    inter_o = rp.intersection(og).area
    iou_o = inter_o / (rp.area + og.area - inter_o + 1e-6)
    chosen = og if iou_o >= best_2_iou else best_2
    out = rotate(chosen, ang, origin=cen)
    if not out.is_valid:
        out = _largest_poly(out.buffer(0))
    return out if (out is not None and out.is_valid and out.area >= 16) else rotate(core_rect, ang, origin=cen)


def resolve_polygon_overlaps(polys, gsd_m: float = 0.30, min_area_m2: float = 12.0, dedup_iom: float = 0.35):
    """Deduplicates high-overlap footprints and re-regularizes minor overlaps so zero polygons overlap."""
    if len(polys) < 2:
        return list(polys)
    from shapely.strtree import STRtree

    min_px = min_area_m2 / (gsd_m ** 2)
    ordered = sorted(polys, key=lambda p: p.area, reverse=True)
    kept = []
    for p in ordered:
        if not kept:
            kept.append(p)
            continue
        tree = STRtree(kept)
        drop = False
        cur = p
        overlaps = []
        for idx in tree.query(cur):
            other = kept[int(idx)]
            if not cur.intersects(other):
                continue
            inter = cur.intersection(other).area
            min_a = min(cur.area, other.area)
            if min_a <= 0:
                continue
            if (inter / min_a) >= dedup_iom:
                drop = True
                break
            if inter > 0.01:
                overlaps.append(other)
        if not drop and overlaps:
            u_ov = unary_union(overlaps)
            diff = _largest_poly(cur.difference(u_ov).buffer(-0.2).buffer(0.2))
            if diff is None or not diff.is_valid or diff.area < min_px:
                drop = True
            else:
                reg_raw = crisp_regularize_building(diff)
                near_ov = [kept[int(idx)] for idx in tree.query(reg_raw) if reg_raw.intersects(kept[int(idx)])]
                reg_d = reg_raw.difference(unary_union(near_ov)) if near_ov else reg_raw
                if not reg_d.is_valid:
                    reg_d = reg_d.buffer(0)
                reg_d = _largest_poly(reg_d)
                if reg_d is None or not reg_d.is_valid or reg_d.area < min_px or (reg_d.area / max(reg_d.convex_hull.area, 1e-6) < 0.65):
                    drop = True
                else:
                    cur = reg_d
        if not drop and cur.is_valid and cur.area >= min_px:
            kept.append(cur)
    return kept


def is_regular_building_shape(
    poly: Polygon,
    gsd_m: float = 0.30,
    min_area_m2: float = 16.0,
    min_width_m: float = 2.2,
    max_aspect: float = 5.5,
    min_solidity: float = 0.62,
) -> tuple[bool, str]:
    if poly is None or poly.is_empty or not poly.is_valid:
        return False, "invalid_geom"

    area_m2 = poly.area * (gsd_m ** 2)
    if area_m2 < min_area_m2:
        return False, f"tiny_area({area_m2:.1f}m2)"

    ch_area = poly.convex_hull.area
    solidity = poly.area / max(ch_area, 1e-6)
    if solidity < min_solidity:
        return False, f"low_solidity({solidity:.2f})"

    mrr = poly.minimum_rotated_rectangle
    mc = np.array(mrr.exterior.coords)[:-1]
    if len(mc) >= 4:
        e0 = np.hypot(*(mc[1] - mc[0])) * gsd_m
        e1 = np.hypot(*(mc[2] - mc[1])) * gsd_m
        short_m = min(e0, e1)
        long_m = max(e0, e1)
        if short_m < min_width_m:
            return False, f"thin_sliver({short_m:.2f}m)"
        aspect = long_m / max(short_m, 1e-3)
        if area_m2 < 350.0 and aspect > max_aspect:
            return False, f"high_aspect({aspect:.1f})"

    return True, "ok"


def compute_poly_photometrics(
    poly: Polygon,
    rgb_img: np.ndarray,
    hsv_v: np.ndarray,
    lab_l: np.ndarray,
    prob_map: np.ndarray = None,
    ndvi_map: np.ndarray = None,
    gsd_m: float = 0.30,
) -> dict:
    H, W = rgb_img.shape[:2]
    pad = max(8, int(round(3.5 / gsd_m)))
    minx, miny, maxx, maxy = poly.bounds
    x0 = max(0, int(np.floor(minx)) - pad)
    y0 = max(0, int(np.floor(miny)) - pad)
    x1 = min(W, int(np.ceil(maxx)) + pad)
    y1 = min(H, int(np.ceil(maxy)) + pad)
    if x1 <= x0 + 2 or y1 <= y0 + 2:
        return {"valid": False}

    cw, ch = x1 - x0, y1 - y0
    mask = np.zeros((ch, cw), dtype=np.uint8)
    pts = np.round(np.array(poly.exterior.coords)[:, :2] - np.array([x0, y0])).astype(np.int32)
    cv2.fillPoly(mask, [pts], 1)
    m_bool = mask > 0
    if int(m_bool.sum()) < 9:
        return {"valid": False}

    # Erode 5x5 core so white neighboring roof walls do not taint interior shadow statistics
    core_bool = cv2.erode(mask, np.ones((5, 5), np.uint8)) > 0
    if int(core_bool.sum()) < 9:
        core_bool = cv2.erode(mask, np.ones((3, 3), np.uint8)) > 0
    if int(core_bool.sum()) < 9:
        core_bool = m_bool

    k_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1))
    dil = cv2.dilate(mask, k_ring) > 0
    ring_bool = dil & (~m_bool)

    v_in = hsv_v[y0:y1, x0:x1][core_bool]
    l_in = lab_l[y0:y1, x0:x1][core_bool]
    rgb_in = rgb_img[y0:y1, x0:x1][m_bool].astype(np.float32)

    v_med = float(np.median(v_in))
    v_p75 = float(np.percentile(v_in, 75))
    v_p90 = float(np.percentile(v_in, 90))
    l_med = float(np.median(l_in))
    frac_dark = float(np.mean((v_in < 48) & (l_in < 38)))
    v_std = float(np.std(v_in))

    ring_v_p80 = float(np.percentile(hsv_v[y0:y1, x0:x1][ring_bool], 80)) if ring_bool.any() else v_p75

    r_m, g_m, b_m = rgb_in[:, 0], rgb_in[:, 1], rgb_in[:, 2]
    exg = float(np.mean((2.0 * g_m - r_m - b_m) / 255.0))
    gr_ratio = float(np.mean((g_m - r_m) / (g_m + r_m + 1e-3)))

    prob_mean = float(np.mean(prob_map[y0:y1, x0:x1][m_bool])) if prob_map is not None else 1.0
    prob_p80 = float(np.percentile(prob_map[y0:y1, x0:x1][m_bool], 80)) if prob_map is not None else 1.0
    ndvi_mean = float(np.mean(ndvi_map[y0:y1, x0:x1][m_bool])) if ndvi_map is not None else None

    return {
        "valid": True,
        "v_med": v_med,
        "v_p75": v_p75,
        "v_p90": v_p90,
        "l_med": l_med,
        "frac_dark": frac_dark,
        "v_std": v_std,
        "ring_v_p80": ring_v_p80,
        "exg": exg,
        "gr_ratio": gr_ratio,
        "prob_mean": prob_mean,
        "prob_p80": prob_p80,
        "ndvi_mean": ndvi_mean,
    }


def filter_and_regularize_buildings(
    polygons,
    rgb_img: np.ndarray,
    prob_map: np.ndarray = None,
    ndvi_map: np.ndarray = None,
    gsd_m: float = 0.30,
    min_area_m2: float = 12.0,
    min_prob_mean: float = 0.42,
    shadow_v_p75_abs: float = 42.0,
    shadow_v_med_rel: float = 55.0,
    shadow_contrast_ratio: float = 1.90,
    veg_exg_thresh: float = 0.09,
    veg_ndvi_thresh: float = 0.24,
    regularize: bool = True,
):
    """
    Filters candidate building polygons for shadows, vegetation, low-confidence noise,
    and irregular geometry, returning clean CAD-regularized Polygon objects + rejection stats.
    """
    if not polygons:
        return [], {"input": 0, "kept": 0, "rejected": {}}

    hsv_v = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2HSV)[:, :, 2]
    lab_l = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2LAB)[:, :, 0]
    v_img_med = float(np.median(hsv_v[hsv_v > 0])) if np.any(hsv_v > 0) else 90.0
    eff_v_abs = min(shadow_v_p75_abs, max(24.0, 0.50 * v_img_med))
    eff_v_rel = min(shadow_v_med_rel, max(32.0, 0.62 * v_img_med))

    kept = []
    rej = {}

    def bump(reason):
        rej[reason] = rej.get(reason, 0) + 1

    for p in polygons:
        if p is None or p.is_empty:
            continue
        if not p.is_valid:
            p = p.buffer(0)
        p = _largest_poly(p)
        if p is None or not p.is_valid:
            continue

        if regularize:
            p = crisp_regularize_building(p, rect_iou_thresh=0.77)

        ok_geom, reason = is_regular_building_shape(p, gsd_m=gsd_m, min_area_m2=min_area_m2)
        if not ok_geom:
            bump(reason.split("(")[0])
            continue

        ph = compute_poly_photometrics(p, rgb_img, hsv_v, lab_l, prob_map=prob_map, ndvi_map=ndvi_map, gsd_m=gsd_m)
        if not ph.get("valid"):
            bump("invalid_crop")
            continue

        if prob_map is not None and (ph["prob_mean"] < min_prob_mean or ph["prob_p80"] < max(min_prob_mean + 0.10, 0.52)):
            bump("low_prob")
            continue

        if (
            (ph["l_med"] < 23.0)
            or (ph["v_med"] < 36.0 and ph["l_med"] < 31.0)
            or (ph["l_med"] < 26.0 and ph["prob_mean"] < 0.82)
            or (ph["frac_dark"] >= 0.52 and ph["prob_mean"] < 0.78 and ph["ring_v_p80"] > 1.65 * max(ph["v_med"], 1.0))
            or (ph["v_p75"] < eff_v_abs and ph["l_med"] < eff_v_abs and ph["prob_mean"] < 0.80)
            or (
                ph["prob_mean"] < 0.74
                and ph["v_med"] < eff_v_rel
                and ph["l_med"] < eff_v_rel
                and ph["ring_v_p80"] > shadow_contrast_ratio * max(ph["v_med"], 1.0)
                and ph["v_p90"] < max(90.0, 0.98 * v_img_med)
            )
        ):
            bump("shadow")
            continue

        if ph["ndvi_mean"] is not None:
            if ph["ndvi_mean"] > veg_ndvi_thresh or (ph["ndvi_mean"] > 0.218 and (ph["prob_mean"] < 0.75 or ph["l_med"] < 65.0)):
                bump("veg_ndvi")
                continue
        if ph["exg"] > veg_exg_thresh and ph["gr_ratio"] > 0.05:
            bump("veg_rgb")
            continue

        kept.append(p)

    kept = resolve_polygon_overlaps(kept, gsd_m=gsd_m, min_area_m2=min_area_m2)
    return kept, {"input": len(polygons), "kept": len(kept), "rejected": rej}
