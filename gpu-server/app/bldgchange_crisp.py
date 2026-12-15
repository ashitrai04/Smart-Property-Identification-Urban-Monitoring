"""
Cadastral rectangle / L-shape snapper for the building change model.

Copied unchanged from the Satellite_Change_Detection_Suite
(core/crisp_regularizer.py). It is what gives the change polygons their
square corners, and its thresholds are tuned against the 30 cm satellite
imagery the change model runs on - so it is kept verbatim rather than merged
into the project's own regularize.py, which works at drone resolution on a
different set of assumptions.

Source of truth: ml/building-change-suite/core/crisp_regularizer.py
"""

import numpy as np
import cv2
from shapely.geometry import Polygon, MultiPolygon, box as sbox
from shapely.affinity import rotate


def _dominant_angle_deg(poly: Polygon) -> float:
    mrr = poly.minimum_rotated_rectangle
    mcoords = np.array(mrr.exterior.coords)[:-1]
    if len(mcoords) >= 4:
        e0 = mcoords[1] - mcoords[0]
        e1 = mcoords[2] - mcoords[1]
        longest = e0 if np.hypot(e0[0], e0[1]) >= np.hypot(e1[0], e1[1]) else e1
        ang = float(np.degrees(np.arctan2(longest[1], longest[0]))) % 90.0
        return ang
    return 0.0


def _optimal_core_rectangle(rot_poly: Polygon) -> tuple[Polygon, float]:
    """
    Finds an axis-aligned rectangle inside the rotated building frame that
    maximizes IoU with rot_poly by trimming peripheral shadow/ear spurs (<35% row/col support).
    """
    minx, miny, maxx, maxy = rot_poly.bounds
    w_f = maxx - minx
    h_f = maxy - miny
    if w_f < 3.0 or h_f < 3.0:
        r = sbox(minx, miny, maxx, maxy)
        return r, rot_poly.intersection(r).area / (rot_poly.union(r).area + 1e-6)

    # Rasterize rot_poly onto a crisp local grid (1 px = 1 grid unit) for fast support profiling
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


def _snap_rectilinear_lshape(rot_poly: Polygon, simp_tol: float = 2.4, min_jog_px: float = 4.0) -> Polygon:
    """
    Converts a rotated L/U/T building polygon into clean 90-degree orthogonal segments
    without jagged micro-steps.
    """
    p_s = rot_poly.simplify(simp_tol, preserve_topology=True)
    if not p_s.is_valid or p_s.is_empty:
        return rot_poly
    if isinstance(p_s, MultiPolygon):
        p_s = max(p_s.geoms, key=lambda g: g.area)

    coords = np.array(p_s.exterior.coords)[:-1]
    N = len(coords)
    if N < 4:
        return rot_poly

    # Snap each edge to horizontal or vertical (if within 30 deg of cardinal)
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
        md = min(d0, d90, d180, d270)
        if md in (d0, d180):
            edge_lines.append(("h", 0.5 * (p1[1] + p2[1]), p1, p2))
        else:
            edge_lines.append(("v", 0.5 * (p1[0] + p2[0]), p1, p2))

    # Merge tiny edge steps (< min_jog_px) into neighbors when same axis repeats
    new_pts = []
    for i in range(N):
        l1 = edge_lines[(i - 1 + N) % N]
        l2 = edge_lines[i]
        if l1[0] == "h" and l2[0] == "v":
            pt = (l2[1], l1[1])
        elif l1[0] == "v" and l2[0] == "h":
            pt = (l1[1], l2[1])
        elif l1[0] == "h" and l2[0] == "h":
            pt = (coords[i][0], 0.5 * (l1[1] + l2[1]))
        elif l1[0] == "v" and l2[0] == "v":
            pt = (0.5 * (l1[1] + l2[1]), coords[i][1])
        else:
            pt = (float(coords[i][0]), float(coords[i][1]))
        new_pts.append(pt)

    # Remove short zig-zag segments cleanly via slight simplify & re-snap
    try:
        cand = Polygon(new_pts)
        if not cand.is_valid:
            cand = cand.buffer(0)
            if isinstance(cand, MultiPolygon):
                cand = max(cand.geoms, key=lambda g: g.area)
        cand = cand.simplify(1.0, preserve_topology=True)
        if isinstance(cand, MultiPolygon):
            cand = max(cand.geoms, key=lambda g: g.area)
        # Clamp strictly within rot_poly bounding box so no edge can hang outside
        cand = cand.intersection(sbox(*rot_poly.bounds))
        if isinstance(cand, MultiPolygon):
            cand = max(cand.geoms, key=lambda g: g.area)
        if cand.is_valid and cand.area > 20:
            return cand
    except Exception:
        pass
    return rot_poly


def crisp_regularize_building(poly: Polygon, rect_iou_thresh: float = 0.73) -> Polygon:
    """
    Converts a raw building contour into a CAD-crisp 90-degree rectangular
    or clean L/U rectilinear polygon without gradient-snap drift.
    """
    if poly is None or poly.is_empty or not poly.is_valid or poly.area < 25:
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

    # True L / U / courtyard shape: orthogonalize cleanly
    l_poly = _snap_rectilinear_lshape(rot_poly)
    inter = rot_poly.intersection(l_poly).area
    l_iou = inter / (rot_poly.area + l_poly.area - inter + 1e-6)

    chosen = l_poly if l_iou >= max(0.74, rect_iou) else core_rect
    out = rotate(chosen, ang, origin=centroid)
    if not out.is_valid:
        out = out.buffer(0)
        if isinstance(out, MultiPolygon):
            out = max(out.geoms, key=lambda g: g.area)
    return out if (out.is_valid and out.area >= 20) else poly
