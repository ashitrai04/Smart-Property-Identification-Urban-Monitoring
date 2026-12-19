"""
Shadow, Vegetation, & Irregular-Detection Filter + Crisp CAD Regularizer
========================================================================
Eliminates:
  1. Cast building/tree shadows mistaken for roofs (LAB L + HSV V + roof-ring contrast)
  2. Tree canopy / scrub / crop false positives (NDVI when available + Excess Green)
  3. Irregular, jagged, or sliver masks (min area, min width, aspect ratio, solidity,
     probability core support, and 90-degree CAD rectilinear snapping)
"""

import numpy as np
import cv2
from shapely.geometry import Polygon, MultiPolygon
from shapely.affinity import rotate
from shapely.geometry import box as sbox


def _dominant_angle_deg(poly: Polygon) -> float:
    mrr = poly.minimum_rotated_rectangle
    mcoords = np.array(mrr.exterior.coords)[:-1]
    if len(mcoords) >= 4:
        e0 = mcoords[1] - mcoords[0]
        e1 = mcoords[2] - mcoords[1]
        longest = e0 if np.hypot(e0[0], e0[1]) >= np.hypot(e1[0], e1[1]) else e1
        return float(np.degrees(np.arctan2(longest[1], longest[0]))) % 90.0
    return 0.0


def _optimal_core_rectangle(rot_poly: Polygon):
    minx, miny, maxx, maxy = rot_poly.bounds
    w_f = maxx - minx
    h_f = maxy - miny
    if w_f < 3.0 or h_f < 3.0:
        r = sbox(minx, miny, maxx, maxy)
        return r, rot_poly.intersection(r).area / (rot_poly.union(r).area + 1e-6)

    W = int(np.ceil(w_f)) + 2
    H = int(np.ceil(h_f)) + 2
    coords = np.array(rot_poly.exterior.coords) - np.array([minx - 1.0, miny - 1.0])
    pts = np.round(coords).astype(np.int32)
    mask = np.zeros((H, W), dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 1)

    row_cov = mask.sum(axis=1)
    col_cov = mask.sum(axis=0)
    max_r = max(1, int(row_cov.max()))
    max_c = max(1, int(col_cov.max()))

    best_rect = sbox(minx, miny, maxx, maxy)
    best_iou = rot_poly.intersection(best_rect).area / (rot_poly.union(best_rect).area + 1e-6)

    for frac in (0.20, 0.30, 0.40, 0.50):
        ys = np.where(row_cov >= frac * max_r)[0]
        xs = np.where(col_cov >= frac * max_c)[0]
        if len(ys) < 2 or len(xs) < 2:
            continue
        x0 = minx - 1.0 + float(xs[0])
        x1 = minx - 1.0 + float(xs[-1] + 1)
        y0 = miny - 1.0 + float(ys[0])
        y1 = miny - 1.0 + float(ys[-1] + 1)
        if x1 - x0 < 3.0 or y1 - y0 < 3.0:
            continue
        cand = sbox(x0, y0, x1, y1)
        inter = rot_poly.intersection(cand).area
        iou = inter / (rot_poly.area + cand.area - inter + 1e-6)
        if iou > best_iou:
            best_iou = iou
            best_rect = cand
    return best_rect, float(best_iou)


def _snap_rectilinear_lshape(rot_poly: Polygon, simp_tol: float = 2.4) -> Polygon:
    p_s = rot_poly.simplify(simp_tol, preserve_topology=True)
    if not p_s.is_valid or p_s.is_empty:
        return rot_poly
    if isinstance(p_s, MultiPolygon):
        p_s = max(p_s.geoms, key=lambda g: g.area)

    coords = np.array(p_s.exterior.coords)[:-1]
    N = len(coords)
    if N < 4:
        return rot_poly

    diffs = np.roll(coords, -1, axis=0) - coords
    angles = (np.degrees(np.arctan2(diffs[:, 1], diffs[:, 0])) + 360.0) % 360.0
    edge_lines = []
    for i in range(N):
        p1, p2 = coords[i], coords[(i + 1) % N]
        ang = angles[i]
        d0 = min(ang, 360.0 - ang)
        d90 = abs(ang - 90.0)
        d180 = abs(ang - 180.0)
        d270 = abs(ang - 270.0)
        if min(d0, d90, d180, d270) in (d0, d180):
            edge_lines.append(("h", 0.5 * (p1[1] + p2[1])))
        else:
            edge_lines.append(("v", 0.5 * (p1[0] + p2[0])))

    new_pts = []
    for i in range(N):
        l1 = edge_lines[(i - 1 + N) % N]
        l2 = edge_lines[i]
        if l1[0] == "h" and l2[0] == "v":
            pt = (l2[1], l1[1])
        elif l1[0] == "v" and l2[0] == "h":
            pt = (l1[1], l2[1])
        elif l1[0] == "h" and l2[0] == "h":
            pt = (float(coords[i][0]), 0.5 * (l1[1] + l2[1]))
        else:
            pt = (0.5 * (l1[1] + l2[1]), float(coords[i][1]))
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


def crisp_regularize_building(poly: Polygon, rect_iou_thresh: float = 0.74) -> Polygon:
    if poly is None or poly.is_empty or not poly.is_valid or poly.area < 16:
        return poly
    centroid = poly.centroid
    ang = _dominant_angle_deg(poly)
    rot_poly = rotate(poly, -ang, origin=centroid)
    if not rot_poly.is_valid:
        rot_poly = rot_poly.buffer(0)
        if isinstance(rot_poly, MultiPolygon):
            rot_poly = max(rot_poly.geoms, key=lambda g: g.area)

    core_rect, rect_iou = _optimal_core_rectangle(rot_poly)
    if rect_iou >= rect_iou_thresh:
        out = rotate(core_rect, ang, origin=centroid)
        return out if out.is_valid else poly

    l_poly = _snap_rectilinear_lshape(rot_poly)
    inter = rot_poly.intersection(l_poly).area
    l_iou = inter / (rot_poly.area + l_poly.area - inter + 1e-6)
    chosen = l_poly if l_iou >= max(0.75, rect_iou) else core_rect
    out = rotate(chosen, ang, origin=centroid)
    if not out.is_valid:
        out = out.buffer(0)
        if isinstance(out, MultiPolygon):
            out = max(out.geoms, key=lambda g: g.area)
    return out if (out.is_valid and out.area >= 16) else poly


def is_regular_building_shape(
    poly: Polygon,
    gsd_m: float = 0.30,
    min_area_m2: float = 16.0,
    min_width_m: float = 2.2,
    max_aspect: float = 5.5,
    min_solidity: float = 0.60,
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

    k_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1))
    dil = cv2.dilate(mask, k_ring) > 0
    ring_bool = dil & (~m_bool)

    v_in = hsv_v[y0:y1, x0:x1][m_bool]
    l_in = lab_l[y0:y1, x0:x1][m_bool]
    rgb_in = rgb_img[y0:y1, x0:x1][m_bool].astype(np.float32)

    v_med = float(np.median(v_in))
    v_p75 = float(np.percentile(v_in, 75))
    v_p90 = float(np.percentile(v_in, 90))
    l_med = float(np.median(l_in))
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
    min_area_m2: float = 16.0,
    min_prob_mean: float = 0.45,
    shadow_v_p75_abs: float = 42.0,
    shadow_v_med_rel: float = 55.0,
    shadow_contrast_ratio: float = 1.95,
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
        if isinstance(p, MultiPolygon):
            p = max(p.geoms, key=lambda g: g.area)
        if not isinstance(p, Polygon) or not p.is_valid:
            continue

        if regularize:
            p = crisp_regularize_building(p, rect_iou_thresh=0.74)

        ok_geom, reason = is_regular_building_shape(p, gsd_m=gsd_m, min_area_m2=min_area_m2)
        if not ok_geom:
            bump(reason.split("(")[0])
            continue

        ph = compute_poly_photometrics(p, rgb_img, hsv_v, lab_l, prob_map=prob_map, ndvi_map=ndvi_map, gsd_m=gsd_m)
        if not ph.get("valid"):
            bump("invalid_crop")
            continue

        if prob_map is not None and (ph["prob_mean"] < min_prob_mean or ph["prob_p80"] < max(min_prob_mean + 0.08, 0.54)):
            bump("low_prob")
            continue

        # Shadow rejection (brightness-adaptive + confidence-aware so dark concrete roofs aren't dropped):
        # 1) Pitch-dark void (always shadow unless ultra-high probability & bright spots)
        if ph["v_p75"] < eff_v_abs and ph["l_med"] < eff_v_abs and ph["prob_mean"] < 0.80:
            bump("shadow_dark")
            continue
        # 2) Dark low-confidence patch immediately adjacent to a bright roof/wall
        if (
            ph["prob_mean"] < 0.72
            and ph["v_med"] < eff_v_rel
            and ph["l_med"] < eff_v_rel
            and ph["ring_v_p80"] > shadow_contrast_ratio * max(ph["v_med"], 1.0)
            and ph["v_p90"] < max(85.0, 0.95 * v_img_med)
        ):
            bump("shadow_cast")
            continue

        # Vegetation / canopy rejection
        if ph["ndvi_mean"] is not None and ph["ndvi_mean"] > veg_ndvi_thresh:
            bump("veg_ndvi")
            continue
        if ph["exg"] > veg_exg_thresh and ph["gr_ratio"] > 0.05:
            bump("veg_rgb")
            continue

        kept.append(p)

    return kept, {"input": len(polygons), "kept": len(kept), "rejected": rej}
