"""Road network change between two epochs.

Buildings are objects and roads are not, and that difference decides the whole
shape of this module. `changehisup` matches a footprint on one date to a
footprint on the other and reports "this building is new"; a road has no such
identity. Widening a carriageway does not create a second road, resurfacing
does not end one, and a lane added at a junction is a change to a thing that
was already there. Matching road polygons as instances produces a demolition
and a new build for every junction the two passes drew slightly differently.

So the comparison here is spatial, and the finding is attributed to a SEGMENT
of centreline rather than to a whole road:

  * the centrelines of each epoch are cut into short pieces,
  * a piece is "present" on the other date if enough of its corridor sits on
    that date's road SURFACE,
  * a t2 piece absent from t1 is new road; a t1 piece absent from t2 is road
    that is gone; a piece present on both whose measured width grew is
    widening.

Cutting first is what makes a half-built road readable. A 600 m road extended
by 80 m is one geometry in both epochs and "the road is new" is false of it;
reported per 25 m piece, the 80 m is new and the 520 m is not.

Both epochs come from the SAME road extractor at the same threshold - the one
the map draws - so a difference here is a difference in the imagery and not in
two models disagreeing about what a road is.
"""
import math

from shapely import affinity
from shapely.geometry import LineString, MultiLineString, Point
from shapely.ops import unary_union

# How finely the centrelines are cut. 25 m is about the length over which a
# road's identity is still meaningful: shorter and a single missed window
# fragments one road into a row of separate findings; much longer and a short
# new link inside a long road is averaged away into "unchanged".
SEG_M = 25.0

# How much of a segment's corridor has to sit on the other epoch's surface
# before the segment counts as present then. Not 1.0: the two epochs are
# different sensors and the surface edge never falls in the same place twice,
# so demanding full cover would report every road as new. Not 0.1 either, or a
# road crossing the end of another counts as present along its whole length.
COVER = 0.5

# The corridor a centreline is tested in. Half a typical carriageway: wide
# enough that a centreline drawn a metre off still lands on its own surface,
# narrow enough not to reach the next street in a dense colony.
CORRIDOR_M = 4.0

# Width change worth reporting, in metres. The measured width comes from
# edge-to-edge cross sections of a predicted surface, so it carries the
# model's edge error twice over; anything under this is inside that noise.
WIDEN_M = 1.5

# Findings shorter than this are dropped. A 25 m segment is the unit, so this
# only removes the single-segment specks left where two epochs disagree about
# a junction's exact extent.
MIN_RUN_M = 40.0

# The furthest a measured co-registration shift is believed. Beyond this the
# estimate is more likely to be a bad correlation than a real offset, and
# applying it would move every road off its own corridor. Same value as the
# building comparison uses, for the same reason.
MAX_SHIFT_M = 4.0


def _cut(line, seg_m=SEG_M):
    """Cut one LineString into pieces of about seg_m, in order.

    The last piece absorbs the remainder rather than being left as a stub:
    a 3 m tail is not a finding, it is rounding.
    """
    if line.is_empty or line.length <= 0:
        return []
    n = max(1, int(round(line.length / float(seg_m))))
    if n == 1:
        return [line]
    step = line.length / n
    out = []
    for i in range(n):
        a, b = i * step, (i + 1) * step
        if i == n - 1:
            b = line.length
        pts = [line.interpolate(a)]
        # Keep the original vertices between the two cut points, or a curved
        # road becomes a chord and stops lying on its own surface.
        for c in line.coords:
            d = line.project(Point(c))
            if a < d < b:
                pts.append(line.interpolate(d))
        pts.append(line.interpolate(b))
        seg = LineString([(p.x, p.y) for p in pts])
        if seg.length > 0:
            out.append(seg)
    return out


def segments(lines, props=None, seg_m=SEG_M):
    """Cut a whole epoch's centrelines, carrying each one's attributes down."""
    props = props or [{} for _ in lines]
    segs, sprops = [], []
    for g, p in zip(lines, props):
        if g is None or g.is_empty:
            continue
        parts = list(g.geoms) if isinstance(g, MultiLineString) else [g]
        for part in parts:
            for piece in _cut(part, seg_m):
                segs.append(piece)
                sprops.append(dict(p))
    return segs, sprops


def _present(seg, surface, cover=COVER, corridor_m=CORRIDOR_M):
    """Is this segment's corridor on that epoch's road surface?"""
    if surface is None or surface.is_empty:
        return 0.0
    corr = seg.buffer(corridor_m, cap_style=2)
    if corr.is_empty or corr.area <= 0:
        return 0.0
    try:
        inter = corr.intersection(surface)
    except Exception:                                         # noqa: BLE001
        # A self-touching surface polygon from the regularizer. Buffering by
        # zero is the standard repair and is cheaper than prepping every time.
        inter = corr.buffer(0).intersection(surface.buffer(0))
    return float(inter.area / corr.area)


def _surface(seg, width_m, epoch_surface, fallback_w=5.0):
    """The carriageway AREA for a finding, not just its centreline.

    A line says a road changed; it does not say how much road. An operator
    asking "how much new carriageway" wants square metres, and a map drawing
    a hairline over a 12 m highway and over a 3 m lane the same way is
    hiding the thing that matters.

    Taken from the epoch's OWN surface where possible - the segment's
    corridor intersected with what the model actually drew - so the area is
    the detected carriageway rather than an idealised rectangle. The buffer
    is only a fallback for where the surface is missing.
    """
    w = float(width_m) if width_m else float(fallback_w)
    corr = seg.buffer(max(w, 1.0) / 2.0 + 1.0, cap_style=2)
    if epoch_surface is not None and not epoch_surface.is_empty:
        try:
            got = corr.intersection(epoch_surface)
        except Exception:                                     # noqa: BLE001
            got = corr.buffer(0).intersection(epoch_surface.buffer(0))
        if not got.is_empty and got.area > 0:
            return got
    return seg.buffer(max(w, 1.0) / 2.0, cap_style=2)


def _touches_network(seg, lines, tol_m=CORRIDOR_M * 2):
    """Does this segment continue an existing road, or stand alone?

    An extension and a new road are different findings. A colony road
    pushed 80 m further into a field is the same road getting longer; a
    road laid across open ground where none ran is new. Reporting both as
    "new" loses the distinction a planner is actually asking about.

    Decided on the ENDS, not the middle: a new road crossing an old one
    touches it, but is not a continuation of it.
    """
    if not lines:
        return False
    try:
        a = seg.interpolate(0.0)
        b = seg.interpolate(seg.length)
    except Exception:                                         # noqa: BLE001
        return False
    for g in lines:
        if g.distance(a) <= tol_m or g.distance(b) <= tol_m:
            return True
    return False


def _runs(flagged):
    """Total length of the flagged segments, in metres."""
    return float(sum(g.length for g in flagged))


def _drop_specks(segs, props, min_run_m=MIN_RUN_M):
    """Drop isolated single findings, keep the ones that form a run.

    A finding is kept if it touches another finding, so a genuine 200 m of new
    road survives whole while one 25 m piece alone - the signature of two
    epochs disagreeing about where a junction ends - does not.
    """
    if not segs:
        return [], []
    keep = []
    for i, g in enumerate(segs):
        if g.length >= min_run_m:
            keep.append(i)
            continue
        near = g.buffer(1.0)
        if any(j != i and near.intersects(h) for j, h in enumerate(segs)):
            keep.append(i)
    return [segs[i] for i in keep], [props[i] for i in keep]


def detect(cl_a, cl_b, surf_a, surf_b, *, props_a=None, props_b=None,
           surface_a_recall=None, same_platform=True, shift_hint=None,
           seg_m=SEG_M, cover=COVER, widen_m=WIDEN_M, min_run_m=MIN_RUN_M):
    """Compare two epochs of road network.

    cl_a / cl_b:   centreline geometries, earlier and later.
    surf_a/surf_b: the road SURFACE of each epoch (polygons).
    props_a/b:     per-centreline attributes, including width_m.
    same_platform: are both epochs the same sensor? A drone epoch measures
                   width at 3 cm and a satellite epoch at 30 cm, so a width
                   compared ACROSS them says more about the two resolutions
                   than about the road. Widening is therefore only reported
                   when both epochs are the same kind of imagery.
    shift_hint:    (dx, dy) metres to move the earlier epoch by before
                   comparing, measured on the images.

    Returns (records, stats). Each record is {"geometry", "change", ...}.
    """
    a_lines = [g for g in (cl_a or []) if g is not None and not g.is_empty]
    b_lines = [g for g in (cl_b or []) if g is not None and not g.is_empty]
    pa = list(props_a or [{} for _ in a_lines])
    pb = list(props_b or [{} for _ in b_lines])

    dx = dy = 0.0
    src_shift = "none"
    if shift_hint:
        hx, hy = float(shift_hint[0]), float(shift_hint[1])
        if (hx or hy) and math.hypot(hx, hy) <= MAX_SHIFT_M:
            dx, dy, src_shift = hx, hy, "image"
            a_lines = [affinity.translate(g, dx, dy) for g in a_lines]

    sa = unary_union([g for g in (surf_a or []) if g is not None and not g.is_empty])
    sb = unary_union([g for g in (surf_b or []) if g is not None and not g.is_empty])
    # The eager second read of the earlier date. Used ONLY to veto a "new"
    # verdict - never to measure, never to publish - because its job is to
    # answer "was there a road here at all" and it over-detects on purpose.
    sr = unary_union([g for g in (surface_a_recall or [])
                      if g is not None and not g.is_empty])
    if src_shift != "none":
        if not sa.is_empty:
            sa = affinity.translate(sa, dx, dy)
        if not sr.is_empty:
            sr = affinity.translate(sr, dx, dy)

    seg_a, sp_a = segments(a_lines, pa, seg_m)
    seg_b, sp_b = segments(b_lines, pb, seg_m)

    new_g, new_p = [], []
    kept_b, kept_bp, kept_cov = [], [], []
    vetoed = 0
    for g, p in zip(seg_b, sp_b):
        c = _present(g, sa, cover, CORRIDOR_M)
        if c < cover:
            # Absent from the careful read. Before calling it new, ask the
            # eager one - a road the first pass simply did not see is not a
            # road that was built.
            cr = _present(g, sr, cover, CORRIDOR_M) if not sr.is_empty else 0.0
            if cr >= cover:
                vetoed += 1
                kept_b.append(g)
                kept_bp.append(p)
                kept_cov.append(cr)
                continue
            new_g.append(g)
            new_p.append(dict(p, cover_t1=round(c, 3),
                              cover_t1_recall=round(cr, 3)))
        else:
            kept_b.append(g)
            kept_bp.append(p)
            kept_cov.append(c)

    gone_g, gone_p = [], []
    for g, p in zip(seg_a, sp_a):
        c = _present(g, sb, cover, CORRIDOR_M)
        if c < cover:
            gone_g.append(g)
            gone_p.append(dict(p, cover_t2=round(c, 3)))

    new_g, new_p = _drop_specks(new_g, new_p, min_run_m)
    gone_g, gone_p = _drop_specks(gone_g, gone_p, min_run_m)

    # Widening, for segments that exist on both dates. The width of a t2
    # segment is compared with the width of the NEAREST t1 centreline, because
    # the two epochs' centrelines are different geometries and there is no
    # segment-to-segment identity to look it up by.
    wide_g, wide_p = [], []
    if same_platform and widen_m > 0 and seg_a:
        a_index = [(g, p) for g, p in zip(seg_a, sp_a)
                   if p.get("width_m") is not None]
        for g, p, c in zip(kept_b, kept_bp, kept_cov):
            w_b = p.get("width_m")
            if w_b is None or not a_index:
                continue
            mid = g.interpolate(0.5, normalized=True)
            best, best_d = None, None
            for ga, panel in a_index:
                d = ga.distance(mid)
                if best_d is None or d < best_d:
                    best, best_d = panel, d
            if best is None or best_d is None or best_d > CORRIDOR_M * 3:
                continue
            w_a = best.get("width_m")
            if w_a is None:
                continue
            if float(w_b) - float(w_a) >= widen_m:
                wide_g.append(g)
                wide_p.append(dict(p, width_t1_m=round(float(w_a), 2),
                                   width_t2_m=round(float(w_b), 2),
                                   widened_m=round(float(w_b) - float(w_a), 2),
                                   cover_t1=round(c, 3)))
    wide_g, wide_p = _drop_specks(wide_g, wide_p, min_run_m)

    # Every finding carries its carriageway AREA as well as its line, and a
    # new piece is split by whether it continues a road that was already
    # there. Both were asked for, and both change what the result means:
    # "1.2 km of new centreline" and "1.2 km extending roads that existed,
    # 8,400 m2 of carriageway" are different statements about the same
    # ground.
    recs = []
    for g, p in zip(new_g, new_p):
        w = p.get("width_m")
        surf = _surface(g, w, sb)
        verdict = "extended" if _touches_network(g, a_lines) else "new"
        recs.append(dict(p, geometry=g, surface=surf, change=verdict,
                         length_m=round(g.length, 2),
                         width_m=round(float(w), 2) if w else None,
                         area_m2=round(surf.area, 1)))
    for g, p in zip(gone_g, gone_p):
        w = p.get("width_m")
        surf = _surface(g, w, sa)
        recs.append(dict(p, geometry=g, surface=surf, change="demolished",
                         length_m=round(g.length, 2),
                         width_m=round(float(w), 2) if w else None,
                         area_m2=round(surf.area, 1)))
    for g, p in zip(wide_g, wide_p):
        w = p.get("width_m")
        surf = _surface(g, w, sb)
        recs.append(dict(p, geometry=g, surface=surf, change="widened",
                         length_m=round(g.length, 2),
                         width_m=round(float(w), 2) if w else None,
                         area_m2=round(surf.area, 1)))

    stats = {
        "segment_m": seg_m,
        "cover_required": cover,
        "t1": {"centrelines": len(a_lines), "segments": len(seg_a),
               "km": round(sum(g.length for g in a_lines) / 1000, 3)},
        "t2": {"centrelines": len(b_lines), "segments": len(seg_b),
               "km": round(sum(g.length for g in b_lines) / 1000, 3)},
        "new_km": round(sum(r["length_m"] for r in recs
                            if r["change"] == "new") / 1000, 3),
        "extended_km": round(sum(r["length_m"] for r in recs
                                 if r["change"] == "extended") / 1000, 3),
        "demolished_km": round(_runs(gone_g) / 1000, 3),
        "widened_km": round(_runs(wide_g) / 1000, 3),
        # Carriageway area, which is what a length alone cannot say: 300 m
        # of a 12 m highway and 300 m of a 3 m lane are the same number of
        # metres and four times the difference on the ground.
        "new_m2": round(sum(r["area_m2"] for r in recs
                            if r["change"] == "new"), 1),
        "extended_m2": round(sum(r["area_m2"] for r in recs
                                 if r["change"] == "extended"), 1),
        "demolished_m2": round(sum(r["area_m2"] for r in recs
                                   if r["change"] == "demolished"), 1),
        "widened_m2": round(sum(r["area_m2"] for r in recs
                                if r["change"] == "widened"), 1),
        "shift_m": [round(dx, 3), round(dy, 3)],
        "shift_source": src_shift,
        "recall_vetoed_segments": vetoed,
        "recall_used": bool(not sr.is_empty),
        # The gap between what the detector found on each date. A big gap
        # means most "new" road is the detector and not the city, and it is
        # reported rather than buried so nobody reads a recall difference as
        # construction.
        "detected_km_t1": round(sum(g.length for g in a_lines) / 1000, 3),
        "detected_km_t2": round(sum(g.length for g in b_lines) / 1000, 3),
        "width_compared": bool(same_platform and widen_m > 0),
        "width_note": (None if same_platform else
                       "Width was NOT compared: the two epochs are different "
                       "sensors, and a width measured at 3 cm against one "
                       "measured at 30 cm reports the resolution gap, not the "
                       "road."),
    }
    return recs, stats


# ── how the map draws the three verdicts ─────────────────────────
#
# Green for new and red for gone, matching the building product so an operator
# reading both does not have to relearn the colours. Amber for widening,
# because it is a change to a road that is still there and reading it as
# either of the other two would be wrong.
COLOURS = {
    "new_roads":        ("#16a34a", "New road",
                         "Carriageway where none ran on the earlier date"),
    "extended_roads":   ("#0ea5e9", "Extended",
                         "An existing road carried further than it went before"),
    "demolished_roads": ("#dc2626", "Demolished",
                         "Carriageway on the earlier date, gone on the later"),
    "widened_roads":    ("#f59e0b", "Widened",
                         "The same road, measurably wider than it was"),
}


def legend(stats=None):
    """Rows for the map key, with this run's length against each verdict.

    Only the verdicts this run actually produced are listed. A key with three
    rows against a result that found one kind of change invites reading the
    other two as zero when they were never looked for - and widening is not
    looked for at all when the two epochs are different sensors.
    """
    st = stats or {}
    feats = (st.get("features") or {})
    km = {"new_roads": st.get("new_km"),
          "extended_roads": st.get("extended_km"),
          "demolished_roads": st.get("demolished_km"),
          "widened_roads": st.get("widened_km")}
    m2 = {"new_roads": st.get("new_m2"),
          "extended_roads": st.get("extended_m2"),
          "demolished_roads": st.get("demolished_m2"),
          "widened_roads": st.get("widened_m2")}
    rows = []
    for key, (hexc, label, note) in COLOURS.items():
        n = feats.get(key)
        if not n:
            continue
        rows.append({"id": key, "label": label, "color": hexc,
                     "note": note, "features": int(n),
                     "length_km": km.get(key),
                     "area_m2": m2.get(key)})
    if st.get("width_compared") is False and st.get("width_note"):
        rows.append({"id": "width_not_compared", "label": "Width not compared",
                     "color": "#9ca3af", "note": st["width_note"],
                     "features": None, "length_km": None})
    return rows
