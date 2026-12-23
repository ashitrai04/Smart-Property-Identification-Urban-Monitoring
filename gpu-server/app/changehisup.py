"""Two-epoch building change, differenced from the delineation the map shows.

Why this sits next to bldgchange.py
-----------------------------------
Both read the same satellite checkpoint. The difference is everything around
it. `bldgchange.detect_change` warps the earlier epoch onto the later one's
pixel grid (bilinear), CLAHE-stretches it, shifts it by a correlation peak
that is flat to about two pixels, and only then shows it to the model; it then
merges the two sets of polygons with a single duplicate test at IoU 0.35 and
skips the regularizer. The delineation task reads each raster on its own grid,
regularizes, and resolves seams window by window - and that is the result that
looks right on screen.

So this module takes the delineation output of each epoch as given and does
the comparison in vector space:

    repair(T1) , repair(T2)  ->  align  ->  classify

Three consequences worth naming:

* Nothing is resampled across epochs. 2017 is read at 0.2792 m and 2026 at
  0.30 m, each by the pass that was swept for it. A co-registration error is
  corrected once, on the footprints, as a median translation - a flat
  correlation peak moves polygons by a known number of metres instead of
  moving pixels by a guess.
* Overlaps are resolved rather than tolerated. A duplicate is dropped, a
  contained footprint is dropped, and a partial overlap is *cut*: the
  lower-ranked polygon gives up the shared strip, so what the ULB downloads
  has one footprint per building and areas that can be summed. The old
  IoU-0.35 merge left every overlap under that threshold in place, which is
  why two roofs could be reported where there is one.
* "New" is a statement about a building, not about pixels. A small 2017 shed
  replaced by a large 2026 house matches on containment and is reported as
  expanded, not as one demolition plus one new build.

Everything here is pure geometry: no GPU, no raster reads except the optional
vegetation check. That makes it cheap to re-run with different thresholds on
delineation output that is already on disk.
"""
from __future__ import annotations

import math

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import Polygon
from shapely.ops import unary_union
from shapely.strtree import STRtree

# --- repair -----------------------------------------------------------------
# The floor is the satellite variant's own: 35 px2 at 30 cm is 3.15 m2, and
# anything under about 6 m2 on a 30 cm roof is a fragment rather than a
# building. Holes smaller than a 2x2 m courtyard are decoding noise.
MIN_AREA_M2 = 6.0
HOLE_M2 = 4.0
# Two polygons agreeing this well are the same roof seen twice.
DUP_IOU = 0.55
# ... and one lying this far inside another is a piece of it.
CONTAIN_FRAC = 0.80
# Two footprints sharing this much of the SMALLER one are the same building
# found twice, not two buildings.
#
# The rules either side of it miss that case from opposite ends. IoU is
# computed over the union, so a tight footprint and a loose one covering the
# same roof plus a strip of yard score well under 0.55. CONTAIN_FRAC is
# measured against the candidate's own area, so it only fires when the
# candidate is the smaller one; when the candidate is the larger of the two,
# nothing fired at all and the pair fell through to the cut rule. Cutting
# does make them mutually exclusive - which is why a geometric overlap test
# reports zero and looks fine - but it resolves a duplicate by carving one
# of them into an L around the other, and the map still shows two buildings
# standing on one roof. Normalising by the smaller area catches it whichever
# way round the pair arrives.
#
# The figure is measured, not chosen. Over a 200 m block of Ongole drone
# ortho, detected with the repair switched off so the raw pairs survive:
# 212 footprints, 38 overlapping pairs, and they fall into two populations
# with nothing between them. Two pairs share 0.61 and 0.40 of the smaller
# footprint - 155 m2 and 21 m2 of roof, the same building twice. The other
# 36 share under 0.22, and 1-11 m2: the seam where two chips each caught
# part of one roof, which is what the cut rule is for and should stay.
#
# 0.35 sits in the empty gap between those two groups, so it separates them
# without a judgement call. 0.50, tried first, fell above both duplicates
# and changed nothing at all - the run was identical to the one before it,
# which is how the figure came to be measured instead of guessed.
#
# Terraces are not at risk: two houses sharing a wall overlap by a sliver of
# that wall, and every sliver measured here is under a quarter.
SAME_FRAC = 0.35
# Shared area is cut, however little there is of it: measured over fourteen
# delineation runs, a 2 % tolerance left 0.05 % of the drawn area reported
# twice and no tolerance left none, for 11 % more vertices and a tenth of a
# second on 431 footprints. An areas column that can be summed is worth more
# than the vertices. CUT_M2 only stops two polygons that merely touch from
# being rebuilt for a square centimetre of overlap.
CUT_FRAC = 0.0
CUT_M2 = 0.01
# area / convex-hull area. A cut can leave an L-shaped rind along a wall;
# below this it is a sliver, not a building.
MIN_FILL = 0.35

# --- matching ---------------------------------------------------------------
# A roof leans with off-nadir angle, so the same building across two passes
# does not land on itself. 0.30 is what the pair survives at 30 cm.
MATCH_IOU = 0.30
# ... or, for very unequal footprints, the smaller lying mostly inside the
# larger. This is what keeps "rebuilt bigger" out of the new/demolished pile.
COVER_MATCH = 0.65
# Any shared ground above this fraction of the smaller footprint means the
# two epochs are talking about the same plot, whether or not they agree on
# how many buildings are on it.
LINK_FRAC = 0.20
GROW_FRAC = 0.25
GROW_M2 = 20.0
# The furthest a shift measured from matched roofs alone, or from the image
# correlation, is believed. Beyond it the estimate is taken as a mismatch.
MAX_SHIFT_M = 4.0

# --- co-registration beyond one median ---------------------------------------
# A pair from two different suppliers can be several metres apart, which no
# roof-pair median sees: at 8 m an ordinary house no longer overlaps itself, so
# there are no confident pairs to take a median of, and the old path applied
# no correction at all - every building then reported as demolished beside a
# new one. The footprint layers themselves are correlated first, at 1 m, over
# this radius; that needs no matched pairs, only the same city on both dates.
SEARCH_M = 30.0
SEARCH_RES_M = 1.0
SEARCH_MAX_PX = 4096
# A coarse shift larger than MAX_SHIFT_M is only applied when it overlaps the
# two layers this much better than no shift at all. A real 8 m offset more
# than doubles the overlap; a scene with nothing in common moves it by noise.
COARSE_GAIN = 1.25
# The offset between two passes is not one number across a city: terrain,
# a different orthorectification and the seams of a stitched mosaic move it
# from block to block. Each building gets the median of the matched roofs
# within LOCAL_R_M of it, on top of the global shift, once there are
# LOCAL_MIN of them; a local answer further than LOCAL_DEV_M from the global
# one is a cluster of bad matches, not a real distortion, and is not used.
LOCAL_R_M = 250.0
LOCAL_MIN = 12
LOCAL_DEV_M = 1.5
# The same small building, still displaced after alignment - a shed narrower
# than the leftover offset, or a tall roof leaning differently in the two
# passes - shares no ground with itself and reads as a demolition beside a new
# build. A "demolished" and a "new" footprint this close, and this alike in
# size, are one building seen twice.
TWIN_M = 3.0
TWIN_RATIO = 0.6
# If matched roofs still disagree by more than this after alignment, the two
# images are not registered well enough to call anything new or demolished:
# those claims are held back as `unconfirmed` and the run says why.
RESID_MAX_M = 2.0


def _parts(g):
    if g is None or g.is_empty:
        return []
    return [p for p in shapely.get_parts(g)
            if p is not None and not p.is_empty and p.geom_type == "Polygon"]


def _largest(g):
    ps = _parts(g)
    return max(ps, key=lambda p: p.area) if ps else None


def as_polygon(g):
    """One valid Polygon, or None. Self-intersections are mended, a multipart
    result keeps its largest piece - a detection that decoded into two lobes
    joined at a point is one building, and the pinch is the artefact."""
    if g is None or g.is_empty:
        return None
    if not g.is_valid:
        try:
            g = shapely.make_valid(g)
        except Exception:
            try:
                g = g.buffer(0)
            except Exception:
                return None
    if g is None or g.is_empty:
        return None
    return g if g.geom_type == "Polygon" else _largest(g)


def fill_holes(g, hole_m2=HOLE_M2):
    if g is None or hole_m2 <= 0 or not g.interiors:
        return g
    keep = [r for r in g.interiors if Polygon(r).area >= hole_m2]
    if len(keep) == len(g.interiors):
        return g
    out = as_polygon(Polygon(g.exterior, keep))
    return out if out is not None else g


def is_sliver(g, min_fill=MIN_FILL):
    try:
        h = g.convex_hull.area
    except Exception:
        return False
    return h > 0 and (g.area / h) < min_fill


def repair(geoms, scores=None, *, min_area_m2=MIN_AREA_M2, hole_m2=HOLE_M2,
           dup_iou=DUP_IOU, contain_frac=CONTAIN_FRAC, cut_frac=CUT_FRAC,
           cut_m2=CUT_M2, min_fill=MIN_FILL, same_frac=SAME_FRAC):
    """Make one epoch's footprints valid, hole-free and mutually exclusive.

    Returns (geoms, scores, report), the geometries in the caller's own order
    with report["index"] saying which input each survivor came from - a
    footprint carries a ward and a parcel id by the time it gets here, and
    dropping the polygon without dropping its attributes would mis-attribute
    every row after it. The report counts what each rule removed,
    because "2,314 footprints" means something different before and after
    1,100 of them turn out to be the same roof found twice.

    Rank decides who wins an overlap: the caller's score if it has one, the
    area otherwise - the larger roof keeps the shared strip, which is the rule
    the delineation path's own dedup already uses.
    """
    rep = {"input": len(geoms), "invalid": 0, "tiny": 0, "holes": 0,
           "duplicate": 0, "contained": 0, "cut": 0, "sliver": 0,
           "overlap_m2_before": 0.0}
    items = []
    src_idx = []                  # items[k] came from geoms[src_idx[k]]
    for i, g in enumerate(geoms):
        s = None if scores is None else scores[i]
        g0 = g
        g = as_polygon(g)
        if g is None:
            rep["invalid"] += 1
            continue
        if g0 is not None and not g0.is_empty and not g0.is_valid:
            rep["invalid"] += 1
        h = fill_holes(g, hole_m2)
        if h is not g:
            rep["holes"] += 1
            g = h
        if g.area < min_area_m2:
            rep["tiny"] += 1
            continue
        items.append((g, float(g.area if s is None else s)))
        src_idx.append(i)

    if not items:
        rep["kept"] = 0
        rep["index"] = []
        return [], [], rep

    geos = [it[0] for it in items]
    tree = STRtree(geos)
    # How much double-counted area came in, so the fix can be quantified.
    seen = set()
    for i, g in enumerate(geos):
        for j in (int(x) for x in tree.query(g)):
            if j <= i or (i, j) in seen:
                continue
            seen.add((i, j))
            try:
                rep["overlap_m2_before"] += g.intersection(geos[j]).area
            except Exception:
                pass

    order = sorted(range(len(items)), key=lambda k: -items[k][1])
    cur = {}                      # accepted index -> its current geometry
    out = []
    for k in order:
        g, s = items[k]
        cutters, inter_tot, drop = [], 0.0, None
        for j in (int(x) for x in tree.query(g)):
            if j == k or j not in cur:
                continue
            h = cur[j]
            try:
                inter = g.intersection(h).area
            except Exception:
                continue
            if inter <= 0:
                continue
            iou = inter / max(g.area + h.area - inter, 1e-9)
            if iou >= dup_iou:
                drop = "duplicate"
                break
            if inter / g.area >= contain_frac:
                drop = "contained"
                break
            # The same roof twice. Dropped rather than cut: cutting would
            # leave this one as an L wrapped round the other and report two
            # buildings where there is one.
            if inter / max(min(g.area, h.area), 1e-9) >= same_frac:
                drop = "duplicate"
                break
            cutters.append(h)
            inter_tot += inter
        if drop:
            rep[drop] += 1
            continue
        if cutters and inter_tot > max(cut_frac * g.area, cut_m2):
            try:
                g2 = as_polygon(g.difference(unary_union(cutters)))
            except Exception:
                g2 = None
            if g2 is not None:
                g2 = fill_holes(g2, hole_m2)
            if g2 is None or g2.area < min_area_m2 or is_sliver(g2, min_fill):
                rep["sliver"] += 1
                continue
            rep["cut"] += 1
            g = g2
        cur[k] = g
        out.append((src_idx[k], g, s))

    # Back into the order the caller gave, so a parallel list of attributes
    # can be filtered with rep["index"] and still line up.
    out.sort(key=lambda t: t[0])
    rep["kept"] = len(out)
    rep["index"] = [o[0] for o in out]
    return [o[1] for o in out], [o[2] for o in out], rep


def overlap_area(geoms):
    """Total double-counted area, for checking that repair() actually worked."""
    if not geoms:
        return 0.0
    tree = STRtree(geoms)
    tot, seen = 0.0, set()
    for i, g in enumerate(geoms):
        for j in (int(x) for x in tree.query(g)):
            if j <= i or (i, j) in seen:
                continue
            seen.add((i, j))
            try:
                tot += g.intersection(geoms[j]).area
            except Exception:
                pass
    return tot


# --- matching ----------------------------------------------------------------

def pairs(a, b, *, iou_min=MATCH_IOU, cover_min=COVER_MATCH):
    """One-to-one greedy matches between two epochs, best agreement first.

    Greedy on IoU rather than a global optimum: with a 2 m lean the ambiguous
    cases are neighbours in a terrace, and a Hungarian assignment there buys
    nothing a human reviewer would agree with.
    """
    if not a or not b:
        return []
    tree = STRtree(b)
    cand = []
    for i, g in enumerate(a):
        for j in (int(x) for x in tree.query(g)):
            h = b[j]
            try:
                inter = g.intersection(h).area
            except Exception:
                continue
            if inter <= 0:
                continue
            iou = inter / max(g.area + h.area - inter, 1e-9)
            cover = inter / max(min(g.area, h.area), 1e-9)
            if iou >= iou_min or cover >= cover_min:
                cand.append((iou, cover, i, j))
    cand.sort(key=lambda t: (-t[0], -t[1]))
    ua, ub, out = set(), set(), []
    for iou, cover, i, j in cand:
        if i in ua or j in ub:
            continue
        ua.add(i)
        ub.add(j)
        out.append((i, j, iou, cover))
    return out


def align(a, b, *, max_shift_m=MAX_SHIFT_M, iou_min=0.5, min_pairs=8):
    """The median translation from T1 footprints to their T2 partners.

    Measured on confident pairs only, and on the polygons rather than the
    pixels: the image correlation the old path used is flat across about four
    pixels, so it reports a shift to a precision it does not have. A median
    over tens of matched roofs is both more stable and in the units the
    correction is applied in.

    Returns (dx, dy, n_pairs). A shift beyond max_shift_m is treated as a
    failed estimate and dropped rather than applied - at that size it is a
    mismatch, not a co-registration error.
    """
    ps = pairs(a, b, iou_min=iou_min, cover_min=2.0)
    if len(ps) < min_pairs:
        return 0.0, 0.0, len(ps)
    dx = float(np.median([b[j].centroid.x - a[i].centroid.x for i, j, _, _ in ps]))
    dy = float(np.median([b[j].centroid.y - a[i].centroid.y for i, j, _, _ in ps]))
    if math.hypot(dx, dy) > max_shift_m:
        return 0.0, 0.0, len(ps)
    return dx, dy, len(ps)


def coarse_shift(a, b, *, search_m=SEARCH_M, res_m=SEARCH_RES_M,
                 max_px=SEARCH_MAX_PX):
    """Translation of T1's footprint layer onto T2's, by cross-correlating the
    two as 1 m masks. -> (dx, dy, gain) or None.

    `gain` is the overlap at the peak over the overlap with no shift; it is
    what says a large answer is a real offset rather than noise.
    """
    if len(a) < 5 or len(b) < 5:
        return None
    try:
        from affine import Affine
        from rasterio.features import rasterize
    except Exception:
        return None
    x0, y0, x1, y1 = unary_union([shapely.box(*shapely.total_bounds(a)),
                                  shapely.box(*shapely.total_bounds(b))]).bounds
    res = max(res_m, (x1 - x0 + 2 * search_m) / max_px,
              (y1 - y0 + 2 * search_m) / max_px)
    pad = int(math.ceil(search_m / res)) + 1
    w = int(math.ceil((x1 - x0) / res)) + 2 * pad
    h = int(math.ceil((y1 - y0) / res)) + 2 * pad
    tr = Affine(res, 0, x0 - pad * res, 0, -res, y1 + pad * res)
    try:
        ma = rasterize([(g, 1) for g in a if not g.is_empty], (h, w),
                       transform=tr, dtype="uint8").astype(np.float32)
        mb = rasterize([(g, 1) for g in b if not g.is_empty], (h, w),
                       transform=tr, dtype="uint8").astype(np.float32)
    except Exception:
        return None
    if ma.sum() < 1 or mb.sum() < 1:
        return None
    # C[k] = sum A[x] * B[x + k]: the overlap when A is moved by k pixels.
    # The padding is wider than the search, so the circular wrap of the FFT
    # never reaches an offset that is read.
    c = np.fft.irfft2(np.fft.rfft2(mb) * np.conj(np.fft.rfft2(ma)), s=(h, w))
    r = pad - 1
    rows = np.r_[0:r + 1, h - r:h]
    cols = np.r_[0:r + 1, w - r:w]
    sub = c[np.ix_(rows, cols)]
    ki, kj = np.unravel_index(int(np.argmax(sub)), sub.shape)
    peak, zero = float(sub[ki, kj]), float(c[0, 0])
    di = int(rows[ki]); dj = int(cols[kj])
    di = di - h if di > h // 2 else di
    dj = dj - w if dj > w // 2 else dj
    dx, dy = dj * res, -di * res          # a row down the grid is south
    if math.hypot(dx, dy) > search_m:
        return None
    gain = peak / zero if zero > 0 else float("inf")
    return float(dx), float(dy), float(gain)


def register(a, b, *, shift_hint=None, max_shift_m=MAX_SHIFT_M,
             min_pairs=8):
    """Where T1 has to move to sit on T2, globally and building by building.

    Coarse first (the footprint layers correlated over SEARCH_M), then fine
    (the median over confidently matched roofs once the coarse shift is
    applied), then local (the median of the nearby matched roofs, per
    building). Falls back to the image-measured `shift_hint` when there are
    too few buildings for either footprint estimate.

    -> dict with dx, dy (global), per (list of (dx, dy) per T1 building,
    global included), n_pairs, source, residual_m and coarse.
    """
    out = {"dx": 0.0, "dy": 0.0, "per": [(0.0, 0.0)] * len(a), "n_pairs": 0,
           "source": "none", "residual_m": None, "coarse": None,
           "local": 0}
    if not a or not b:
        return out
    cx = cy = 0.0
    far = False
    c = coarse_shift(a, b)
    if c is not None:
        out["coarse"] = {"dx": round(c[0], 2), "dy": round(c[1], 2),
                         "gain": round(c[2], 3) if math.isfinite(c[2]) else None}
        if math.hypot(c[0], c[1]) <= max_shift_m:
            cx, cy = c[0], c[1]
        elif c[2] >= COARSE_GAIN:
            cx, cy, far = c[0], c[1], True
    a0 = [affinity.translate(g, cx, cy) for g in a] if (cx or cy) else a
    ps = pairs(a0, b, iou_min=0.5, cover_min=2.0)
    out["n_pairs"] = len(ps)
    if len(ps) >= min_pairs:
        fx = float(np.median([b[j].centroid.x - a0[i].centroid.x for i, j, _, _ in ps]))
        fy = float(np.median([b[j].centroid.y - a0[i].centroid.y for i, j, _, _ in ps]))
        dx, dy = cx + fx, cy + fy
        if math.hypot(dx, dy) <= (SEARCH_M if far else max_shift_m):
            out.update(dx=dx, dy=dy, source="coarse+pairs" if far else "pairs")
    elif far:
        out.update(dx=cx, dy=cy, source="coarse")
    if out["source"] == "none" and shift_hint:
        hx, hy = float(shift_hint[0]), float(shift_hint[1])
        if math.hypot(hx, hy) <= max_shift_m and (hx or hy):
            out.update(dx=hx, dy=hy, source="image")
    gdx, gdy = out["dx"], out["dy"]
    out["per"] = [(gdx, gdy)] * len(a)
    if out["source"] == "none":
        return out

    # Local refinement and the leftover disagreement, from the roofs that
    # match confidently once the global shift is in.
    ag = [affinity.translate(g, gdx, gdy) for g in a]
    ps = pairs(ag, b, iou_min=0.5, cover_min=2.0)
    if not ps:
        return out
    P = np.array([(ag[i].centroid.x, ag[i].centroid.y) for i, _, _, _ in ps])
    V = np.array([(b[j].centroid.x - ag[i].centroid.x,
                   b[j].centroid.y - ag[i].centroid.y) for i, j, _, _ in ps])
    local = np.zeros((len(a), 2))
    if len(ps) >= 2 * LOCAL_MIN:
        try:
            from scipy.spatial import cKDTree
            tree = cKDTree(P)
            C = np.array([(g.centroid.x, g.centroid.y) for g in ag])
            for k, idx in enumerate(tree.query_ball_point(C, LOCAL_R_M)):
                if len(idx) >= LOCAL_MIN:
                    v = np.median(V[idx], axis=0)
                    if math.hypot(v[0], v[1]) <= LOCAL_DEV_M:
                        local[k] = v
        except Exception:
            local[:] = 0.0
    out["local"] = int(np.count_nonzero(np.any(local != 0, axis=1)))
    out["per"] = [(gdx + float(lx), gdy + float(ly)) for lx, ly in local]
    # Residual: how far a matched roof still sits from its partner after the
    # correction each building actually gets.
    pi = {i: n for n, (i, _, _, _) in enumerate(ps)}
    res = [math.hypot(V[n][0] - local[i][0], V[n][1] - local[i][1])
           for i, n in pi.items()]
    out["residual_m"] = float(np.median(res)) if res else None
    return out


def merge_twins(recs, *, twin_m=TWIN_M, ratio=TWIN_RATIO):
    """Fold a "demolished" and a "new" footprint that are one building, still
    displaced after alignment, back into one unchanged record. -> (recs, n)."""
    dem = [k for k, r in enumerate(recs) if r["change"] == "demolished"]
    new = [k for k, r in enumerate(recs) if r["change"] == "new"]
    if not dem or not new:
        return recs, 0
    geoms = [recs[k]["geometry"] for k in new]
    tree = STRtree(geoms)
    cand = []
    for k in dem:
        g = recs[k]["geometry"]
        gc = g.centroid
        for n in (int(x) for x in tree.query(g.buffer(twin_m))):
            h = geoms[n]
            d = gc.distance(h.centroid)
            r = min(g.area, h.area) / max(g.area, h.area, 1e-9)
            if d <= twin_m and r >= ratio:
                cand.append((d, k, new[n]))
    cand.sort()
    used, drop = set(), set()
    for d, k, n in cand:
        if k in used or n in used:
            continue
        used.update((k, n))
        drop.add(k)
        ra, rb = recs[k], recs[n]
        rb.update({"change": "unchanged", "area_t1_m2": ra["area_t1_m2"],
                   "delta_m2": rb["area_t2_m2"] - ra["area_t1_m2"],
                   "added_m2": 0.0, "n_t1": 1, "n_t2": 1,
                   "t1_idx": ra.get("t1_idx", []), "twin_m": round(d, 2),
                   "confidence": 0.5, "match_score": 0.0})
    return [r for k, r in enumerate(recs) if k not in drop], len(drop)


def _cover_by(geoms, others):
    """For each geometry, the largest fraction of it covered by any one of
    `others`, and how many of them overlap it at all. This is the evidence a
    "new" building is really new: nothing of the other epoch stands there."""
    if not geoms:
        return [], []
    if not others:
        return [0.0] * len(geoms), [0] * len(geoms)
    tree = STRtree(others)
    cov, cnt = [], []
    for g in geoms:
        best, n = 0.0, 0
        for j in (int(x) for x in tree.query(g)):
            try:
                inter = g.intersection(others[j]).area
            except Exception:
                continue
            if inter <= 0:
                continue
            f = inter / max(g.area, 1e-9)
            if f >= 0.10:
                n += 1
            best = max(best, f)
        cov.append(best)
        cnt.append(n)
    return cov, cnt


def _link(a, b, link_frac=LINK_FRAC):
    """Every pair of footprints across the two epochs that share ground.

    Deliberately looser than a match: this is the question "is there anything
    of the other epoch standing here", not "is this the same building".
    """
    if not a or not b:
        return []
    tree = STRtree(b)
    out = []
    for i, g in enumerate(a):
        for j in (int(x) for x in tree.query(g)):
            h = b[j]
            try:
                inter = g.intersection(h).area
            except Exception:
                continue
            if inter <= 0:
                continue
            if inter / max(min(g.area, h.area), 1e-9) >= link_frac:
                iou = inter / max(g.area + h.area - inter, 1e-9)
                out.append((i, j, iou, inter))
    return out


def _components(n_a, n_b, links):
    """Connected groups of the bipartite overlap graph, by union-find."""
    parent = list(range(n_a + n_b))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j, _, _ in links:
        ri, rj = find(i), find(n_a + j)
        if ri != rj:
            parent[ri] = rj
    groups = {}
    for x in range(n_a + n_b):
        groups.setdefault(find(x), ([], []))[0 if x < n_a else 1].append(
            x if x < n_a else x - n_a)
    return list(groups.values())


def classify(a, b, *, link_frac=LINK_FRAC, grow_frac=GROW_FRAC,
             grow_m2=GROW_M2, **_ignored):
    """new / demolished / expanded / reduced / redeveloped / unchanged.

    `a` is the earlier epoch, `b` the later one, both already repaired and
    co-registered.

    The classes come from connected groups of the two epochs' overlap graph,
    not from a best-match pairing, and that is the whole point. At 30 cm a
    terrace is delineated differently from one pass to the next: three roofs
    in 2017 can come back as one in 2026, or the reverse. Pair them one to one
    and the leftovers are reported as a demolition and three new builds on the
    same ground - which is wrong twice over. It invents change where a plot
    merely got re-drawn, and it stacks polygons from two epochs on one
    building, which is what makes the downloaded layer overlap itself.

    So a group with buildings from both epochs is one finding about one plot.
    One-to-one is the ordinary case and keeps the familiar classes; anything
    many-to-one or many-to-many is "redeveloped", with how many stood before
    and after. Only a group that has nothing at all from the other epoch is a
    genuine new build or demolition, and that is the claim the imagery and the
    survey can be asked to confirm.

    Geometry reported is the later epoch's wherever there is one; a demolition
    can only be reported as the footprint that is gone.
    """
    links = _link(a, b, link_frac)
    best = {}
    for i, j, iou, inter in links:
        if iou > best.get((i, j), (0.0,))[0]:
            best[(i, j)] = (iou, inter)
    recs = []
    for ia, ib in _components(len(a), len(b), links):
        ar1 = sum(a[i].area for i in ia)
        ar2 = sum(b[j].area for j in ib)
        if ia and not ib:
            for i in ia:
                recs.append({"geometry": a[i], "change": "demolished",
                             "area_m2": a[i].area, "area_t1_m2": a[i].area,
                             "area_t2_m2": 0.0, "delta_m2": -a[i].area,
                             "added_m2": 0.0, "iou": 0.0, "cover": 0.0,
                             "match_score": 0.0, "confidence": 1.0,
                             "n_t1": 1, "n_t2": 0, "t1_idx": [i]})
            continue
        if ib and not ia:
            for j in ib:
                recs.append({"geometry": b[j], "change": "new",
                             "area_m2": b[j].area, "area_t1_m2": 0.0,
                             "area_t2_m2": b[j].area, "delta_m2": b[j].area,
                             "added_m2": b[j].area, "iou": 0.0, "cover": 0.0,
                             "match_score": 0.0, "confidence": 1.0,
                             "n_t1": 0, "n_t2": 1, "t1_idx": []})
            continue
        def one(i, j):
            """The same building on both dates: unchanged, grown or shrunk."""
            iou = best.get((i, j), (0.0, 0.0))[0]
            r1, r2 = a[i].area, b[j].area
            d = r2 - r1
            if d >= grow_m2 and r2 >= r1 * (1.0 + grow_frac):
                ch = "expanded"
            elif -d >= grow_m2 and r2 <= r1 * (1.0 - grow_frac):
                ch = "reduced"
            else:
                ch = "unchanged"
            try:
                added = b[j].difference(a[i]).area if ch == "expanded" else 0.0
            except Exception:
                added = max(d, 0.0)
            recs.append({"geometry": b[j], "change": ch, "area_m2": r2,
                         "area_t1_m2": r1, "area_t2_m2": r2, "delta_m2": d,
                         "added_m2": added, "iou": iou, "cover": 0.0,
                         "match_score": iou, "confidence": iou,
                         "n_t1": 1, "n_t2": 1, "t1_idx": [i]})

        # As many buildings on both dates, and every one with a partner of
        # similar size close by: not a re-divided plot, but neighbours whose
        # roofs touch across the dates - a roof leaning differently in the two
        # passes lands on the house next door and links them. Judged pair by
        # pair. Measured on Ongole blocks with a 2-3 m lean on 15 % of roofs,
        # these groups were most of the false "redeveloped" calls.
        if len(ia) > 1 and len(ia) == len(ib):
            cand = sorted((a[i].centroid.distance(b[j].centroid), i, j) for i in ia for j in ib)
            ui, uj, twin = set(), set(), []
            for dd, i, j in cand:
                if i in ui or j in uj or dd > TWIN_M:
                    continue
                if min(a[i].area, b[j].area) / max(a[i].area, b[j].area, 1e-9) < TWIN_RATIO:
                    continue
                ui.add(i); uj.add(j); twin.append((i, j))
            if len(twin) == len(ia):
                for i, j in twin:
                    one(i, j)
                continue

        if len(ia) == 1 and len(ib) == 1:
            i, j = ia[0], ib[0]
            iou = best.get((i, j), (0.0, 0.0))[0]
            d = ar2 - ar1
            if d >= grow_m2 and ar2 >= ar1 * (1.0 + grow_frac):
                ch = "expanded"
            elif -d >= grow_m2 and ar2 <= ar1 * (1.0 - grow_frac):
                ch = "reduced"
            else:
                ch = "unchanged"
            try:
                added = b[j].difference(a[i]).area if ch == "expanded" else 0.0
            except Exception:
                added = max(d, 0.0)
            recs.append({"geometry": b[j], "change": ch, "area_m2": ar2,
                         "area_t1_m2": ar1, "area_t2_m2": ar2, "delta_m2": d,
                         "added_m2": added, "iou": iou, "cover": 0.0,
                         "match_score": iou, "confidence": iou,
                         "n_t1": 1, "n_t2": 1, "t1_idx": [i]})
            continue
        # Many to one, or many to many: one plot, re-drawn between the two
        # dates. Reported per current building, so the layer still has one row
        # per thing standing today, each carrying what the whole group was.
        for j in ib:
            iou = max([best.get((i, j), (0.0, 0.0))[0] for i in ia] or [0.0])
            recs.append({"geometry": b[j], "change": "redeveloped",
                         "area_m2": b[j].area, "area_t1_m2": ar1,
                         "area_t2_m2": ar2, "delta_m2": ar2 - ar1,
                         "added_m2": max(ar2 - ar1, 0.0), "iou": iou,
                         "cover": 0.0, "match_score": iou, "confidence": iou,
                         "n_t1": len(ia), "n_t2": len(ib),
                         "t1_idx": list(ia)})
    return recs


# A candidate is vetoed when this much of it is covered by a building the
# other epoch's recall pass found. Deliberately under half: the recall pass
# over-segments, so one roof often comes back as two or three pieces, and
# requiring a majority from any single piece would veto almost nothing.
VETO_COVER = 0.40


def veto(recs, present_a=None, present_b=None, cover=VETO_COVER):
    """Hold back the findings the other epoch's recall pass contradicts.

    A demolition says nothing stands here now; a new build says nothing stood
    here then. Both are claims about absence, and absence is exactly what a
    missed detection looks like. So each is put to a second, deliberately
    over-eager pass of the *other* epoch, and a candidate that pass finds a
    building under is not published as a finding - it is reclassified as
    `unconfirmed`, which is an honest thing to hand an engineer and a wrong
    thing to put in a demolition count.

    `present_a` is the recall pass over the earlier epoch, which vetoes new
    builds; `present_b` the later one, which vetoes demolitions.
    """
    trees = {}
    if present_b:
        trees["demolished"] = (STRtree(present_b), present_b)
    if present_a:
        trees["new"] = (STRtree(present_a), present_a)
    if not trees:
        return recs, {}
    held = {}
    for r in recs:
        hit = trees.get(r["change"])
        if hit is None:
            continue
        tree, geoms = hit
        g = r["geometry"]
        best = 0.0
        for j in (int(x) for x in tree.query(g)):
            try:
                best = max(best, g.intersection(geoms[j]).area / max(g.area, 1e-9))
            except Exception:
                pass
        r["recall_cover"] = round(best, 3)
        if best >= cover:
            held[r["change"]] = held.get(r["change"], 0) + 1
            r["was"] = r["change"]
            r["change"] = "unconfirmed"
            r["confidence"] = round(1.0 - best, 3)
    return recs, held


def detect(geoms_a, geoms_b, *, scores_a=None, scores_b=None, clip=None,
           present_a=None, present_b=None, repair_kw=None, match_kw=None,
           do_align=True, shift_hint=None):
    """The whole comparison, from two epochs of delineation to change records.

    `clip`, if given, is a polygon in the same CRS: a footprint is kept whole
    when its centroid falls inside, matching the delineation task's own rule,
    so areas stay building areas rather than clipped areas.
    """
    rk = dict(repair_kw or {})
    mk = dict(match_kw or {})
    a, sa, rep_a = repair(geoms_a, scores_a, **rk)
    b, sb, rep_b = repair(geoms_b, scores_b, **rk)

    dx = dy = 0.0
    npair = 0
    src_shift = "none"
    reg = None
    per = [(0.0, 0.0)] * len(a)
    if do_align and a and b:
        # Coarse (footprint layers correlated over SEARCH_M), fine (median of
        # matched roofs), local (median of the roofs near each building).
        # The image-measured shift is the fallback when there are too few
        # buildings for either footprint estimate - on a 2017 scene where the
        # detector finds a couple of dozen, the common case - because the
        # offset nobody measured is exactly what turns one building into a
        # demolition beside a new build.
        reg = register(a, b, shift_hint=shift_hint)
        dx, dy, npair, src_shift = reg["dx"], reg["dy"], reg["n_pairs"], reg["source"]
        per = reg["per"]
        if src_shift != "none":
            a = [affinity.translate(g, px, py) for g, (px, py) in zip(a, per)]

    recs = classify(a, b, **mk)
    recs, n_twins = merge_twins(recs)

    # Registration check. Matched roofs that still sit RESID_MAX_M apart after
    # the correction mean the two images do not line up well enough to claim
    # a building appeared or vanished; those claims are held back, not
    # counted, and the run says why.
    resid = reg["residual_m"] if reg else None
    if resid is not None and resid > RESID_MAX_M:
        reg_state = "poor"
    elif src_shift == "none" and len(a) >= 20 and len(b) >= 20:
        reg_state = "unmeasured"
    else:
        reg_state = "good" if src_shift != "none" else "not_needed"
    n_reg_held = 0
    if reg_state == "poor":
        for r in recs:
            if r["change"] in ("new", "demolished"):
                r["was"], r["change"] = r["change"], "unconfirmed"
                r["held_by"] = "registration"
                n_reg_held += 1

    # The correction each record's earlier-date footprint got, so a height
    # read off the earlier surface can be read where that surface actually
    # shows the building, not where the later image does.
    near = STRtree(a) if a else None
    for r in recs:
        ia = r.get("t1_idx") or []
        if ia:
            sx = float(np.mean([per[i][0] for i in ia]))
            sy = float(np.mean([per[i][1] for i in ia]))
        elif near is not None:
            k = int(near.nearest(r["geometry"]))
            sx, sy = per[k]
        else:
            sx, sy = dx, dy
        r["shift_m"] = (round(sx, 3), round(sy, 3))

    # The recall passes are shifted with their epoch, so a veto is tested on
    # the same ground the finding sits on.
    if present_a and (dx or dy):
        present_a = [affinity.translate(g, dx, dy) for g in present_a]
    recs, held = veto(recs, present_a=present_a, present_b=present_b)
    if clip is not None and not clip.is_empty:
        recs = [r for r in recs if clip.contains(r["geometry"].centroid)]

    counts = {}
    areas = {}
    for r in recs:
        counts[r["change"]] = counts.get(r["change"], 0) + 1
        areas[r["change"]] = areas.get(r["change"], 0.0) + r["area_m2"]
    stats = {
        "t1": rep_a, "t2": rep_b,
        # `shift_source` says how the number was arrived at, because a
        # measured zero and a failed estimate are different facts and both
        # used to be reported as [0.0, 0.0].
        "shift_m": [round(dx, 3), round(dy, 3)], "shift_pairs": npair,
        "shift_source": src_shift,
        "registration": {
            "state": reg_state,
            "residual_m": round(resid, 2) if resid is not None else None,
            "coarse": (reg or {}).get("coarse"),
            "locally_corrected": (reg or {}).get("local", 0),
            "twins_merged": n_twins,
            "held_new_demolished": n_reg_held,
            "note": {
                "good": "the two dates were aligned automatically",
                "not_needed": "too few buildings to measure an offset",
                "unmeasured": ("no offset could be measured between the two "
                               "dates; small sheds near a real offset may "
                               "show as change"),
                "poor": ("matched buildings still disagree by %.1f m after "
                         "alignment, so the two images are not registered "
                         "well enough: %d new/demolished findings are held "
                         "as unconfirmed. Georeference one image to the other "
                         "and run again." % (resid or 0.0, n_reg_held)),
            }[reg_state],
        },
        "counts": counts, "areas_m2": {k: round(v, 1) for k, v in areas.items()},
        "overlap_m2_after": {"t1": round(overlap_area(a), 2),
                             "t2": round(overlap_area(b), 2)},
    }
    if present_a or present_b:
        stats["held_back"] = dict(
            held,
            note=("Candidates the other epoch's recall pass found a building "
                  "under. Reported as `unconfirmed` rather than counted: a "
                  "demolition and a missed detection are the same absence, "
                  "and only the imagery can tell them apart."),
            recall_pass={"t1": len(present_a or []), "t2": len(present_b or [])})
    return {"records": recs, "t1": a, "t2": b, "stats": stats}
