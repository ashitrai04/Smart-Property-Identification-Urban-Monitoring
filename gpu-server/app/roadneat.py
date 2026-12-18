"""Draw the road network the way the label polygons are drawn.

A port of the road package's `render_roads.py`, the third stage of its chain:

    ortho_roads.py    model over the image -> probability -> raw network
    stitch_blocks.py  one network across blocks, hanging ends connected
    render_roads.py   clean it, then DRAW it                 <- this file

`roadnet_post.py` next door is the first stage, and it already carries this
script's cleaning rules (its steps 0a-0c) and its flat end caps. What it does
not carry is the drawing, and the drawing is most of the difference:

  * **One road, junction to junction.** The decoder emits links; a road is the
    run between two junctions. Without that step there is no object to give a
    single width to.
  * **One width per road**, the length-weighted median of the measured widths
    along it - so a carriageway does not narrow for fifty metres where a tree
    shaded one cross-section.
  * **One width per stroke.** Roads that continue each other straight through
    a junction share a width, so a highway stays one width across town.
  * **Straight-sided junctions.** Each road is buffered with FLAT ends, and
    the junction itself is filled with the convex hull of the end edges of the
    roads meeting there. Buffering a centreline with round caps puts a half
    disc of radius w/2 at every end: invisible on a 4 m lane, a 25 m blob on a
    50 m road, and a bulge wherever a wide road meets a narrow one.
  * **Short junction pieces and dead-end stubs removed**, because both draw as
    fat blobs at full road width.

WHAT IS LEFT OUT, AND WHY
-------------------------
The script's `--gt`, `--gt_poly`, `--pack` and `--area` paths calibrate and
score against label polygons. They need the labels, they run offline, and
they are not part of producing a result for an operator, so they are not
here. `--width_scale` survives as `width_scale`, which is the only part of
step 3 that applies without labels.

SMALL AREAS
-----------
The script runs on a whole 15 km ortho, where a 300 m fragment with no
neighbour really is a false positive. An operator draws a 300 m box. So the
two "lonely road" lengths are capped against the window's own diagonal, the
same adaptation `roadnet_post.tidy_network` already makes and for the same
reason: unadapted, the script's thresholds delete the one real road in a
small window. Everything else is the script's own constant.
"""
import math

import numpy as np

# ── the script's argparse defaults, as constants ─────────────────────
FILLET = 0.5         # m: rounding of junction corners
LONG_GAP = 150.0     # m: join two dead ends pointing straight at each other
LONG_CONE = 12.0     # deg: how straight "straight at each other" must be
SPUR_DROP = 20.0     # m: drop a piece loose at one end, shorter than this
MIN_ISLAND = 100.0   # m: drop a component connected to nothing, shorter
LONE_LEN = 300.0     # m: ... and one shorter than this with no road near it
LONE_GAP = 50.0      # m: what "near it" means, for that rule
STROKE_DEG = 30.0    # deg: pieces continuing within this share one width
KEEP_LEN = 150.0     # m: a piece longer than this may keep its own width
JUNCTION = 8.0       # m: junction points closer than this become one point
MIN_WIDTH = 2.0      # m: narrowest road drawn
STUB = 1.5           # x width: drop dead-end stubs shorter than this
NODE_TOL = 0.6       # m: how close an end must be to count as ON a line

# Standard widths, for `snap`. Off by default: the measured width is the
# product, and rounding it to a class throws away the measurement.
CLASSES = np.array([3, 3.5, 4, 4.5, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20,
                    24, 28, 32], float)


def _k2(c):
    return (round(c[0], 2), round(c[1], 2))


def _end_count(geoms):
    c = {}
    for g in geoms:
        for e in (g.coords[0], g.coords[-1]):
            k = _k2(e)
            c[k] = c.get(k, 0) + 1
    return c


def _head(g, at_start, back=30.0):
    """Unit vector pointing OUT of the line at one of its ends."""
    d = min(back, g.length)
    e = np.asarray(g.coords[0] if at_start else g.coords[-1], float)[:2]
    q = g.interpolate(d if at_start else g.length - d)
    v = e - np.array([q.x, q.y])
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-6 else None


# ── step 0: a road ending ON another road becomes a shared node ──────
def node_t(geoms, ws, tol=NODE_TOL):
    """Split a line where another line's end touches it, and weld the ends.

    Without this a T-junction is two lines that happen to touch, with no
    shared vertex - so the graph in step 1 sees two unconnected components,
    gives them separate widths, and draws no junction between them. Every
    later stage depends on the network actually being a network.
    """
    from scipy.spatial import cKDTree
    from shapely import STRtree
    from shapely.geometry import LineString, Point
    from shapely.ops import substring

    tree = STRtree(geoms)
    cuts = {}
    for i, g in enumerate(geoms):
        for c in (g.coords[0], g.coords[-1]):
            pt = Point(c)
            for j in tree.query(pt.buffer(tol)):
                j = int(j)
                if j == i:
                    continue
                gj = geoms[j]
                t = gj.project(pt)
                if 0.5 < t < gj.length - 0.5 and gj.distance(pt) < tol:
                    cuts.setdefault(j, []).append(t)

    og, ow = [], []
    for j, g in enumerate(geoms):
        ts = sorted(set(round(t, 2) for t in cuts.get(j, [])))
        if not ts:
            og.append(g)
            ow.append(ws[j])
            continue
        bounds = [0.0] + ts + [g.length]
        for t0, t1 in zip(bounds, bounds[1:]):
            if t1 - t0 > 0.05:
                og.append(substring(g, t0, t1))
                ow.append(ws[j])

    # Move every touching end exactly onto the shared point, so the rounding
    # in _k2 cannot put two coincident ends in different buckets.
    vt = {}
    for g in og:
        for c in (g.coords[0], g.coords[-1]):
            vt[_k2(c)] = c
    keys = np.array(list(vt.keys())) if vt else np.zeros((0, 2))
    kd = cKDTree(keys) if len(keys) else None
    out = []
    for g in og:
        cs = list(g.coords)
        if kd is not None:
            for idx in (0, -1):
                nb = kd.query_ball_point(cs[idx][:2], tol)
                if len(nb) > 1:
                    best = min(nb, key=lambda n: float(
                        np.hypot(*(keys[n] - np.asarray(cs[idx][:2], float)))))
                    cs[idx] = tuple(keys[best])
        out.append(LineString(cs))
    return out, ow


# ── steps 0a-0c: the cleaning rules ──────────────────────────────────
def clean_network(geoms, ws, window_m=None, long_gap=LONG_GAP,
                  long_cone=LONG_CONE, spur_drop=SPUR_DROP):
    """Join long straight gaps, drop short spurs, drop lonely fragments."""
    from scipy.spatial import cKDTree
    from shapely import STRtree
    from shapely.geometry import LineString
    from shapely.ops import unary_union

    stats = {}

    # 0a. two dead ends pointing straight at each other: a road broken where
    #     trees or shadow hid it.
    if long_gap > 0 and geoms:
        cnt = _end_count(geoms)
        D = []
        for i, g in enumerate(geoms):
            if g.length < 20:
                continue
            for st in (True, False):
                if cnt[_k2(g.coords[0 if st else -1])] == 1:
                    h = _head(g, st)
                    if h is not None:
                        D.append((i, np.asarray(
                            g.coords[0 if st else -1][:2], float), h))
        cand = []
        if len(D) > 1:
            kd = cKDTree(np.array([d[1] for d in D]))
            for a, b in kd.query_pairs(long_gap):
                (ia, pa, ha), (ib, pb, hb) = D[a], D[b]
                if ia == ib:
                    continue
                v = pb - pa
                d = float(np.linalg.norm(v))
                if d < 5:
                    continue
                aa = np.degrees(np.arccos(np.clip(ha @ v / d, -1, 1)))
                ab = np.degrees(np.arccos(np.clip(hb @ -v / d, -1, 1)))
                r = ws[ia] / max(ws[ib], 0.1)
                if aa < long_cone and ab < long_cone and 0.5 <= r <= 2.0:
                    cand.append((d * (1 + (aa + ab) / 30), a, b))
        used, nj = set(), 0
        for _sc, a, b in sorted(cand):
            if a in used or b in used:
                continue
            used |= {a, b}
            geoms.append(LineString([tuple(D[a][1]), tuple(D[b][1])]))
            ws.append(min(ws[D[a][0]], ws[D[b][0]]))
            nj += 1
        if nj:
            stats["gaps_joined"] = nj

    # 0b. a piece connected at one end only, shorter than spur_drop.
    if spur_drop > 0 and geoms:
        cnt = _end_count(geoms)
        keep = []
        for g in geoms:
            a, b = cnt[_k2(g.coords[0])], cnt[_k2(g.coords[-1])]
            keep.append(not ((a == 1) != (b == 1) and g.length < spur_drop))
        n = len(keep) - sum(keep)
        if n:
            stats["spurs_dropped"] = int(n)
        geoms = [g for g, k in zip(geoms, keep) if k]
        ws = [w for w, k in zip(ws, keep) if k]

    # 0c. components connected to nothing. The two lengths are capped against
    #     the window so a small AOI does not lose its only road - see the
    #     module docstring.
    min_island, lone_len = MIN_ISLAND, LONE_LEN
    if window_m:
        min_island = min(min_island, 0.15 * float(window_m))
        lone_len = min(lone_len, 0.25 * float(window_m))
    if geoms and (min_island > 0 or lone_len > 0):
        par = list(range(len(geoms)))

        def find(x):
            while par[x] != x:
                par[x] = par[par[x]]
                x = par[x]
            return x

        first = {}
        for i, g in enumerate(geoms):
            for c in (g.coords[0], g.coords[-1]):
                k = _k2(c)
                if k in first:
                    par[find(i)] = find(first[k])
                else:
                    first[k] = i
        comp = {}
        for i in range(len(geoms)):
            comp.setdefault(find(i), []).append(i)
        tree = STRtree(geoms)
        drop = set()
        for mem in comp.values():
            tot = sum(geoms[i].length for i in mem)
            if tot < min_island:
                drop |= set(mem)
                continue
            if tot < lone_len:
                ms = set(mem)
                u = unary_union([geoms[i] for i in mem])
                near = any(int(j) not in ms and geoms[int(j)].distance(u) < LONE_GAP
                           for j in tree.query(u.buffer(LONE_GAP)))
                if not near:
                    drop |= ms
        if drop:
            stats["lonely_dropped"] = len(drop)
        geoms = [g for i, g in enumerate(geoms) if i not in drop]
        ws = [w for i, w in enumerate(ws) if i not in drop]

    return geoms, ws, stats


# ── step 1: roads are the runs between junctions ─────────────────────
def build_roads(geoms, junction=JUNCTION):
    """Split at every shared vertex, consolidate junctions, merge the chains."""
    import networkx as nx
    from scipy.spatial import cKDTree
    from shapely.geometry import LineString

    segs = []
    for g in geoms:
        c = list(g.coords)
        segs += [(_k2(a), _k2(b)) for a, b in zip(c, c[1:])]
    G = nx.Graph()
    G.add_edges_from([s for s in segs if s[0] != s[1]])

    # Junction points within `junction` m become one point, twice: merging a
    # cluster can bring a third point within range of the new centre.
    for _ in range(2):
        J = [n for n in G.nodes if G.degree(n) >= 3]
        if not J:
            break
        par = {n: n for n in J}

        def find(n):
            while par[n] != n:
                par[n] = par[par[n]]
                n = par[n]
            return n

        for i, j in cKDTree(np.array(J)).query_pairs(junction):
            par[find(J[i])] = find(J[j])
        groups = {}
        for n in J:
            groups.setdefault(find(n), []).append(n)
        mapping = {}
        for grp in groups.values():
            if len(grp) < 2:
                continue
            c = tuple(np.round(np.mean(np.array(grp), 0), 2))
            for n in grp:
                mapping[n] = c
            # Degree-2 points on the short links inside the cluster go too,
            # or the junction keeps a little tail of its own former shape.
            for n in grp:
                for m in list(G.neighbors(n)):
                    if (G.degree(m) == 2 and m not in mapping
                            and math.hypot(m[0] - c[0], m[1] - c[1]) < junction):
                        mapping[m] = c
        if not mapping:
            break
        G2 = nx.Graph()
        for u, v in G.edges():
            a, b = mapping.get(u, u), mapping.get(v, v)
            if a != b:
                G2.add_edge(a, b)
        G = G2

    roads = []
    for comp in nx.connected_components(G):
        sub = G.subgraph(comp)
        key = {n for n in sub if sub.degree(n) != 2}
        seen = set()
        starts = key if key else {next(iter(comp))}
        for u in starts:
            for w in sub.neighbors(u):
                if (u, w) in seen:
                    continue
                chain, prev, cur = [u, w], u, w
                seen |= {(u, w), (w, u)}
                while cur not in key and cur != u:
                    nxt = [z for z in sub.neighbors(cur) if z != prev]
                    if not nxt:
                        break
                    prev, cur = cur, nxt[0]
                    chain.append(cur)
                    seen |= {(prev, cur), (cur, prev)}
                if len(chain) > 1:
                    roads.append(LineString(chain))
    return roads


# ── step 2: one width per road ───────────────────────────────────────
def road_widths(roads, src_geoms, src_ws):
    """Median measured width along each road, then fix junction pieces."""
    from shapely import STRtree

    tree = STRtree(src_geoms)
    lw = np.asarray(src_ws, float)
    out = []
    for g in roads:
        ws = []
        for t in np.linspace(0.05, 0.95, max(3, int(g.length / 4))):
            q = g.interpolate(t, normalized=True)
            ws.append(lw[int(tree.nearest(q))])
        out.append(float(np.median(ws)))
    wp = np.asarray(out, float)

    # A short piece at a junction measures the whole junction, not a road, so
    # it comes out far too wide and draws as a bubble. Take the neighbours'
    # width instead, and never let a short piece be wider than what it joins.
    ends = {}
    for i, g in enumerate(roads):
        for c in (g.coords[0], g.coords[-1]):
            ends.setdefault(_k2(c), []).append(i)
    new = wp.copy()
    for i, g in enumerate(roads):
        nb = {j for c in (g.coords[0], g.coords[-1])
              for j in ends[_k2(c)] if j != i}
        if not nb:
            continue
        nw = wp[list(nb)]
        if g.length < max(15.0, 2 * wp[i]):
            new[i] = float(np.median(nw))
        if g.length < 30.0:
            new[i] = min(new[i], 1.3 * float(nw.max()))
    return new


# ── step 2b: one width per stroke ────────────────────────────────────
def stroke_widths(roads, wp, stroke_deg=STROKE_DEG, keep_len=KEEP_LEN):
    """Pieces that continue each other through a junction share one width."""
    if stroke_deg <= 0 or len(roads) < 2:
        return wp, 0

    def out_dir(g, at_start):
        d = min(10.0, g.length / 2)
        p0 = np.asarray(g.coords[0] if at_start else g.coords[-1], float)[:2]
        q = g.interpolate(d if at_start else g.length - d)
        v = np.array([q.x, q.y]) - p0
        n = float(np.linalg.norm(v))
        return v / n if n > 1e-6 else None

    par = list(range(len(roads)))

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i

    node = {}
    for i, g in enumerate(roads):
        for st in (True, False):
            v = out_dir(g, st)
            if v is not None:
                node.setdefault(_k2(g.coords[0 if st else -1]), []).append((i, v))

    lim = math.cos(math.radians(180 - stroke_deg))
    for inc in node.values():
        if len(inc) < 2:
            continue
        pairs = sorted(((float(va @ vb), ia, ib)
                        for k, (ia, va) in enumerate(inc)
                        for (ib, vb) in inc[k + 1:] if ia != ib),
                       key=lambda t: t[0])
        used = set()
        for c, ia, ib in pairs:        # most opposite first = straightest
            if c > lim or ia in used or ib in used:
                continue
            used |= {ia, ib}
            par[find(ia)] = find(ib)

    grp = {}
    for i in range(len(roads)):
        grp.setdefault(find(i), []).append(i)
    wp = wp.copy()
    ln = np.array([g.length for g in roads], float)
    changed = 0
    for mem in grp.values():
        if len(mem) < 2:
            continue
        order = np.argsort(wp[mem])
        cw = np.cumsum(ln[mem][order])
        med = float(wp[mem][order][np.searchsorted(cw, cw[-1] / 2)])
        for i in mem:
            r = wp[i] / max(med, 1e-6)
            keep = ((r > 2.5 or r < 0.4)
                    or (ln[i] > keep_len and (r > 1.4 or r < 0.7)))
            if not keep and abs(wp[i] - med) > 0.05:
                wp[i] = med
                changed += 1
    return wp, changed


# ── step 5: the road surface ─────────────────────────────────────────
def build_surface(roads, widths, caps="flat", fillet=FILLET):
    """Flat-capped buffers plus a straight-sided polygon at each junction."""
    from shapely.geometry import MultiPoint
    from shapely.ops import unary_union

    if caps == "round":
        surf = unary_union([g.buffer(w / 2, quad_segs=8, join_style="mitre",
                                     mitre_limit=2.0)
                            for g, w in zip(roads, widths)])
    else:
        pieces, ends = [], {}
        for g, w in zip(roads, widths):
            if g.length < 0.05:
                continue
            pieces.append(g.buffer(w / 2, cap_style="flat",
                                   join_style="mitre", mitre_limit=2.0))
            d = min(3.0, g.length / 2)
            for p, q in ((g.coords[0], g.interpolate(d)),
                         (g.coords[-1], g.interpolate(g.length - d))):
                dx, dy = p[0] - q.x, p[1] - q.y
                n = math.hypot(dx, dy)
                if n == 0:
                    continue
                px, py = -dy / n * w / 2, dx / n * w / 2
                ends.setdefault(_k2(p), []).extend(
                    [(p[0] + px, p[1] + py), (p[0] - px, p[1] - py)])
        # 4 points = two roads meeting: the hull of their end edges is the
        # junction. A dead end contributes 2 and gets no hull, so it stays
        # square instead of growing a half disc.
        joints = [MultiPoint(v).convex_hull for v in ends.values() if len(v) >= 4]
        surf = unary_union(pieces + joints)
    if fillet > 0:
        surf = surf.buffer(fillet, quad_segs=8).buffer(-fillet, quad_segs=8)
    return surf


# ── the whole thing ──────────────────────────────────────────────────
def neaten(L, crs=None, window_m=None, width_scale=0.0, caps="flat",
           smooth=False, snap=False, min_width=MIN_WIDTH, stub=STUB,
           junction=JUNCTION, clean=True, verbose=True, long_gap=0.0):
    """Centrelines with `width_m` -> (roads, surface), both GeoDataFrames.

    `L` is the first stage's output: a GeoDataFrame of LineStrings in a metric
    CRS with a `width_m` column. Returns a GeoDataFrame of roads with
    `width_m`, `w_pred` and `length_m`, and one of surface polygons with
    `area_m2`.

    `clean=False` skips steps 0a-0c for a caller whose input has already been
    through `roadnet_post.tidy_network`, so the same rules are not applied
    twice. Step 0 (noding) always runs: steps 1 onwards need a real network.

    `long_gap` is OFF here, where the script defaults it to 150 m. That step
    invents a straight line between two dead ends pointing at each other and
    then draws it, at road width, as carriageway - so the output asserts a
    road across ground the model never saw one on, and up to 150 m of it. It
    is a reasonable repair for a road broken by tree cover when a human is
    reviewing the result, and the wrong default for a published surface that
    is measured and reported on. Pass the metres back in to restore it.
    """
    import geopandas as gpd
    from shapely.geometry import LineString

    crs = crs if crs is not None else L.crs
    src = [g for g in L.geometry if g is not None and not g.is_empty
           and g.length > 0.5]
    ws = [float(w) for g, w in zip(L.geometry, L["width_m"])
          if g is not None and not g.is_empty and g.length > 0.5]
    empty = gpd.GeoDataFrame({"width_m": [], "w_pred": [], "length_m": []},
                             geometry=[], crs=crs)
    if not src:
        return empty, gpd.GeoDataFrame({"area_m2": []}, geometry=[], crs=crs)

    stats = {"in_lines": len(src), "in_km": round(sum(g.length for g in src) / 1000, 2)}

    geoms, ws = node_t(src, ws)
    if clean:
        geoms, ws, cs = clean_network(geoms, ws, window_m=window_m,
                                      long_gap=long_gap)
        stats.update(cs)
    if not geoms:
        return empty, gpd.GeoDataFrame({"area_m2": []}, geometry=[], crs=crs)

    roads = [g for g in build_roads(geoms, junction=junction) if g.length > 1]
    if not roads:
        return empty, gpd.GeoDataFrame({"area_m2": []}, geometry=[], crs=crs)
    stats["roads"] = len(roads)

    wp = road_widths(roads, geoms, ws)
    wp, changed = stroke_widths(roads, wp)
    stats["stroke_set"] = changed

    w = wp * (width_scale or 1.0)

    # Short dead-end stubs draw as fat blobs at full road width. Twice:
    # removing one can expose another behind it.
    for _ in range(2):
        if stub <= 0:
            break
        cnt = _end_count(roads)

        def is_stub(g, wi):
            a, b = cnt[_k2(g.coords[0])], cnt[_k2(g.coords[-1])]
            return (min(a, b) == 1 and max(a, b) >= 3
                    and g.length < max(6.0, stub * wi))

        drop = np.array([is_stub(g, wi) for g, wi in zip(roads, w)])
        if not drop.any():
            break
        stats["stubs_dropped"] = stats.get("stubs_dropped", 0) + int(drop.sum())
        roads = [g for g, d in zip(roads, drop) if not d]
        wp = wp[~drop]
        w = w[~drop]

    if not roads:
        return empty, gpd.GeoDataFrame({"area_m2": []}, geometry=[], crs=crs)

    width_m = [float(CLASSES[np.argmin(np.abs(CLASSES - x))]) if snap
               else round(max(float(x), min_width), 1) for x in w]

    # Simplify by half the road's own width: a 4 m lane keeps its bends, a
    # 20 m highway stops wobbling. Chaikin only when asked - it rounds every
    # bend, which looks smoother and is less faithful.
    def chaikin(g, it=2):
        c = np.array(g.coords)
        for _ in range(it):
            if len(c) < 3:
                break
            q = [c[0]]
            for a, b in zip(c[:-1], c[1:]):
                q += [0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b]
            q.append(c[-1])
            c = np.array(q)
        return LineString(c)

    roads = [chaikin(g.simplify(0.75)) if smooth
             else g.simplify(float(np.clip(0.5 * x, 1.5, 5.0)))
             for g, x in zip(roads, w)]

    surf = build_surface(roads, width_m, caps=caps)

    R = gpd.GeoDataFrame(
        {"width_m": width_m,
         "w_pred": [round(float(x), 2) for x in wp],
         "length_m": [round(g.length, 1) for g in roads]},
        geometry=roads, crs=crs)
    P = gpd.GeoDataFrame(geometry=[surf], crs=crs)
    P = P.explode(index_parts=False).reset_index(drop=True)
    P = P[~P.geometry.is_empty & P.geometry.notna()].reset_index(drop=True)
    P["area_m2"] = P.area.round(1)

    stats["out_roads"] = len(R)
    stats["out_km"] = round(float(R["length_m"].sum()) / 1000, 2)
    stats["surface_km2"] = round(float(P.area.sum()) / 1e6, 4)
    if verbose:
        print("[roadneat] %s" % stats, flush=True)
    return R, P
