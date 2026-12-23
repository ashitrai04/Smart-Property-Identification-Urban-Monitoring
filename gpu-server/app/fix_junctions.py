#!/usr/bin/env python3
"""Clean junctions of a predicted road network.  Runs AFTER render_roads.py, on its output.  CPU only, 1-2 minutes per city.

  python3 fix_junctions.py --lines roads_neat.gpkg --out roads_neat_v9.gpkg [--prob road_prob.tif]

or from Python:   from fix_junctions import fix_junctions;  lines, polygons = fix_junctions(gdf_centerlines, prob_path=None)
(gdf_centerlines: LineStrings with a width_m column, metric CRS)

Why junctions looked bad: a wide road gives several centerlines at a junction (triangles, zig-zags, double lines), and each
short piece was drawn as its own strip.  Now:
 1. a loop of centerlines counts only if it goes round something that is not road; false loops (and the two halves of one
    road split by a median narrower than --median) become ONE line along the middle of the road surface.
 2. pieces that continue each other form one road. A main road is drawn as ONE strip straight through all its junctions.
 3. a side road goes straight on in its own direction until it meets the main road's line.
 4. widths are taken away from junctions, where the surface is not swollen; a real width change is a smooth taper.
"""
import argparse, math, os, shutil, tempfile, warnings
import numpy as np, geopandas as gpd, cv2
from shapely import STRtree, make_valid
from shapely.geometry import LineString, Point, Polygon, MultiPolygon, box
from shapely.ops import unary_union, polygonize, substring, linemerge
warnings.filterwarnings("ignore")
D = dict(median=6.0, wide=8.0, turn=35.0, tol=0.1, res=0.5, min_hole=60.0, fillet=1.0, prob_thr=0.55, snap_out=1.6, rounds=2, max_width=45.0)
def key(c): return (round(c[0], 2), round(c[1], 2))
def polys(g): return [p for p in getattr(g, "geoms", [g]) if p.geom_type == "Polygon" and p.area > 0]
def lines_of(g): return [l for l in getattr(g, "geoms", [g]) if l.geom_type == "LineString" and l.length > 0]
def strip(g, w): return g.buffer(w / 2, cap_style="flat", join_style="mitre", mitre_limit=2.0)

# ------------------------------------------------------------------ 1. false loops -> one line
def skeleton_graph(mask, dt, keep_px):
    """thin the mask to a graph; prune side twigs shorter than the local half width unless they end at keep_px"""
    from skimage.morphology import skeletonize
    import sknw
    G = sknw.build_sknw(skeletonize(mask).astype(np.uint16), multi=False)
    changed = True
    def is_kept(n): 
        o = G.nodes[n]["o"]; return len(keep_px) and np.min(np.hypot(keep_px[:, 0] - o[0], keep_px[:, 1] - o[1])) < 8
    while changed:
        changed = False
        for n in [n for n in G.nodes if G.degree(n) == 1]:
            if n not in G or G.degree(n) != 1: continue
            m = next(iter(G[n]))
            if G.degree(m) < 3: continue
            o = G.nodes[m]["o"].astype(int)
            if G[n][m]["weight"] < 1.6 * dt[o[0], o[1]] + 4 and not is_kept(n): G.remove_node(n); changed = True
    out = []
    for a, b, d in G.edges(data=True):
        pts = d["pts"].astype(float); pa, pb = G.nodes[a]["o"].astype(float), G.nodes[b]["o"].astype(float)
        if len(pts) and np.hypot(*(pts[0] - pa)) > np.hypot(*(pts[-1] - pa)): pts = pts[::-1]
        out.append((np.vstack([pa[None], pts, pb[None]])))
    return out

def node_lines(L, W, tol=1.0):
    """split lines wherever they cross, touch or nearly touch (an end within tol of another line), sharing the exact point"""
    tr = STRtree(L); cut = [dict() for _ in L]; endmove = {}
    for i, g in enumerate(L):
        for j in tr.query(g.buffer(tol)):
            if j <= i: continue
            h = L[j]; x = g.intersection(h)
            for q in getattr(x, "geoms", [x]):
                for c in ([] if q.is_empty else [q.coords[0], q.coords[-1]] if q.geom_type != "Point" else [q.coords[0]]):
                    k = key(c); cut[i][round(g.project(Point(k)), 2)] = k; cut[j][round(h.project(Point(k)), 2)] = k
        for st in (True, False):
            e = key(g.coords[0 if st else -1]); P = Point(e)
            for j in tr.query(P.buffer(tol)):
                if j != i and L[j].distance(P) < tol:
                    t = L[j].project(P)
                    if t > tol and L[j].length - t > tol: cut[j][round(t, 2)] = e
                    else: 
                        f = key(L[j].coords[0 if t <= tol else -1])
                        if f != e: endmove[max(e, f)] = min(e, f)
    def mv(k):
        n = 0
        while k in endmove and n < 5: k = endmove[k]; n += 1
        return k
    oL, oW = [], []
    for g, w, c in zip(L, W, cut):
        ts = {0.0: key(g.coords[0]), round(g.length, 2): key(g.coords[-1])}
        for t, k in c.items():
            if 0.3 < t < g.length - 0.3: ts[t] = k
        ks = sorted(ts)
        for a, b in zip(ks, ks[1:]):
            if b - a < 0.05: continue
            q = substring(g, a, min(b, g.length)); m = [key(x) for x in q.coords][1:-1]; co = [mv(ts[a])] + m + [mv(ts[b])]
            if len(set(co)) > 1 and LineString(co).length > 0.05: oL.append(LineString(co)); oW.append(w)
    return oL, oW

def collapse_loops(L, W, o, prob=None, log=print):
    L, W = node_lines(L, W)
    tree = STRtree(L); surf_i = [strip(g, w) for g, w in zip(L, W)]; st = STRtree(surf_i)
    faces = list(polygonize(unary_union(L))); bad = []
    for f in faces:
        if f.area > 60000: continue
        idx = [i for i in tree.query(f) if L[i].intersection(f.buffer(0.05)).length > 0.5]
        if not idx: continue
        hole = f.difference(unary_union([surf_i[i] for i in st.query(f)]))
        hw = 2 * hole.area / max(hole.length, 1e-6)                    # mean width of what is really not road
        wm = max(W[i] for i in idx)
        if hole.area < o["min_hole"] or (hw < o["median"] and (wm >= o["wide"] or (wm >= 5 and hole.length / 2 > 8 * hw))): bad.append(f)    # (2nd: two halves of a divided road)
    if not bad: return L, W, 0
    L = list(L)
    U = polys(unary_union([f.buffer(5.0) for f in bad]).buffer(-4.7))        # loops that touch or nearly touch are one place
    drop, newL, newW, nclu = set(), [], [], 0
    ends = {}
    for i, g in enumerate(L):
        for c in (g.coords[0], g.coords[-1]): ends.setdefault(key(c), []).append(i)
    groups, taken = [], set()
    for C in U:
        ins = [i for i in tree.query(C) if i not in taken and L[i].difference(C).length < 0.5]
        if ins: groups.append((C, ins)); taken |= set(ins)
    for C, inside in groups:
        region = unary_union([C] + [surf_i[i] for i in inside]); wreg = max(W[i] for i in inside)
        nodes = {key(c) for i in inside for c in (L[i].coords[0], L[i].coords[-1])}
        arms = {i for n in nodes for i in ends[n] if i not in inside}
        main, cuts = [], []
        for i in arms:                                                # wide roads leaving the region belong to its middle line
            if i in taken or W[i] < max(0.45 * wreg, 6.0): continue
            g = L[i]
            for s in (0, 1):
                if key(g.coords[0 if s == 0 else -1]) not in nodes: continue
                d = min(g.length * 0.45, max(12.0, 1.5 * W[i])); a = substring(g, 0, d) if s == 0 else substring(g, g.length - d, g.length)
                main.append(strip(a, W[i])); q = g.interpolate(d if s == 0 else g.length - d); cuts.append((i, s, d, (q.x, q.y)))
        A = unary_union([region] + main)
        if prob is not None:
            m_ = prob(A.bounds, o["res"])
        x0, y0, x1, y1 = A.bounds; x0 -= 4; y0 -= 4; r = o["res"]; w_, h_ = int((x1 - x0 + 4) / r) + 1, int((y1 - y0 + 4) / r) + 1
        if w_ * h_ > 6e7: continue
        M = np.zeros((h_, w_), np.uint8); f_ = lambda co: np.round((np.asarray(co)[:, :2] - (x0, y0)) / r).astype(np.int32)
        for p in polys(A): cv2.fillPoly(M, [f_(p.exterior.coords)], 1)      # holes inside are filled on purpose
        k = max(3, int(0.35 * wreg / r) | 1); K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        O = cv2.morphologyEx(M, cv2.MORPH_OPEN, K); M = O if O.sum() > 0.6 * M.sum() else M          # cut bumps
        dt = cv2.distanceTransform(M, cv2.DIST_L2, 5)
        kp = np.array([((c[3][1] - y0) / r, (c[3][0] - x0) / r) for c in cuts]).reshape(-1, 2)
        if 2 * r * dt.max() > max(o["max_width"], 1.3 * wreg): continue    # wider than any road (yard, construction site): leave it as it was
        sk = skeleton_graph(M > 0, dt, kp)
        if not sk: continue
        got = []
        for pts in sk:
            xy = np.c_[pts[:, 1] * r + x0, pts[:, 0] * r + y0]; pi = pts.astype(int)
            wl = 2 * r * dt[np.clip(pi[:, 0], 0, h_ - 1), np.clip(pi[:, 1], 0, w_ - 1)]
            g = LineString(xy)
            if g.length > 0.5: got.append([g, float(np.median(wl[len(wl) // 5: max(len(wl) // 5 + 1, len(wl) - len(wl) // 5)]))])
        if not got: continue
        # every road that touches the place must be close to the new line, otherwise leave the place as it was
        far = 1.0 * max(wreg, 2 * r * dt.max()) + 8; ug = unary_union([g for g, _ in got])
        if any(ug.distance(Point(n)) > far for n in nodes if any(i not in inside for i in ends[n])): continue
        if region.difference(unary_union([strip(g, w + 3) if g.length > 1 else Point(g.coords[0]).buffer(w / 2) for g, w in got])).area > 0.3 * region.area: continue   # would lose road
        # tie every road that touched the region to the new middle line: wide ones to its loose end, side roads to the nearest point
        cnt = {}
        for g, _ in got:
            for c in (g.coords[0], g.coords[-1]): cnt[key(c)] = cnt.get(key(c), 0) + 1
        loose = [c for c, n in cnt.items() if n == 1]; repl = {}; extra = []
        def onto(q):
            best = min((g for g, _ in got), key=lambda g: g.distance(Point(q))); p = best.interpolate(best.project(Point(q))); extra.append((p.x, p.y)); return key((p.x, p.y))
        done_ = {(i, s_) for i, s_, _, _ in cuts}
        for i, s, d, q in cuts:
            j = min(loose, key=lambda c: math.hypot(c[0] - q[0], c[1] - q[1])) if loose else None
            if j is None or math.hypot(j[0] - q[0], j[1] - q[1]) > max(12.0, 0.9 * wreg): j = onto(q)
            repl[(i, s)] = (d, j)
        at, extra_l = {}, []
        def onto_end(e):                                              # e lies beyond a loose end of the middle line: lengthen it to e
            t = min(range(len(got)), key=lambda t: got[t][0].distance(Point(e))); g = got[t][0]; d0 = g.distance(Point(e))
            for st in (True, False):
                c = g.coords[0 if st else -1]
                if key(c) in loose and d0 > 0.5 and math.hypot(c[0] - e[0], c[1] - e[1]) < d0 + 0.5 and d0 < 1.5 * wreg:
                    co = [p[:2] for p in g.coords]; got[t][0] = LineString([e] + co if st else co + [e]); loose.remove(key(c)); return e
            return onto(e)
        for i in arms:
            for s in (0, 1):
                e = key(L[i].coords[0 if s == 0 else -1])
                if e in nodes and (i, s) not in done_:
                    if e not in at: at[e] = onto_end(e)
                    if i not in taken: repl[(i, s)] = (0.0, at[e])
                    elif at[e] != e: extra_l.append((LineString([e, at[e]]), min(wreg, W[i])))    # shared with another redrawn place: keep the link
        for i in inside: drop.add(i)
        for g, w in got:                                              # cut the middle line where side roads arrive, so they share a point
            ts = sorted({0.0, g.length} | {g.project(Point(q)) for q in extra if g.distance(Point(q)) < 0.05})
            for a, b in zip(ts, ts[1:]):
                q = substring(g, a, b); cc = [key(c) for c in q.coords]
                if len(set(cc)) > 1: newL.append(LineString(cc)); newW.append(w)
        for g, w in extra_l: newL.append(g); newW.append(w)
        for (i, s), (d, j) in repl.items():
            g = L[i]; b = substring(g, d, g.length) if s == 0 else substring(g, 0, g.length - d); co = [c[:2] for c in b.coords]
            # the other end of the same road may be cut by another region: keep lengths small enough (0.45) so both fit
            co = [j] + co if s == 0 else co + [j]
            if len({key(c) for c in co}) > 1: L[i] = LineString([key(c) for c in co])
        nclu += 1
    out = [(g, w) for i, (g, w) in enumerate(zip(L, W)) if i not in drop] + list(zip(newL, newW))
    log(f"false loops: {len(bad)} -> {nclu} places redrawn with one middle line")
    return [g for g, _ in out], [w for _, w in out], nclu

# ------------------------------------------------------------------ 2. continuous roads
def build_roads(L, W, o):
    node = {}
    def direc(g, st, w):
        d = min(max(12.0, 1.2 * w), g.length); p = np.array(g.coords[0 if st else -1][:2]); q = g.interpolate(d if st else g.length - d)
        v = np.array([q.x, q.y]) - p; n = np.linalg.norm(v); return v / n if n > 1e-6 else np.zeros(2)
    for i, g in enumerate(L):
        for st in (True, False): node.setdefault(key(g.coords[0 if st else -1]), []).append((i, st, direc(g, st, W[i])))
    mate = {}
    for inc in node.values():
        c = []
        for a in range(len(inc)):
            for b in range(a + 1, len(inc)):
                (i, s, u), (j, t, v) = inc[a], inc[b]
                if i == j: continue
                dev = 180 - math.degrees(math.acos(np.clip(u @ v, -1, 1)))
                short = min(L[i].length, L[j].length) < 1.5 * max(W[i], W[j], 6)
                lim = 180 if len(inc) == 2 else 55 if short else o["turn"]
                if dev < lim: c.append((dev + 40 * abs(math.log2(max(W[i], .5) / max(W[j], .5))), (i, s), (j, t)))
        used = set()
        for _, a, b in sorted(c):
            if a in used or b in used: continue
            used |= {a, b}; mate[a] = b; mate[b] = a
    seen, roads = set(), []
    for i in range(len(L)):
        if i in seen: continue
        cur, st, hop = i, True, 0                                     # walk back to one end
        while (cur, st) in mate and hop < 5000:
            j, t = mate[(cur, st)]
            if j == i and hop: break
            cur, st = j, not t; hop += 1
            if cur == i: break
        ch, x, s = [], cur, st
        while x not in seen:
            seen.add(x); ch.append((x, s))
            m = mate.get((x, not s))
            if m is None: break
            x, s = m
        co, ws = [], []
        for x, s in ch:
            c = [p[:2] for p in L[x].coords]; c = c if s else c[::-1]
            co += c if not co else c[1:]; ws.append((L[x].length, W[x]))
        g = LineString(co)
        if g.length > 0.5: roads.append((g, ws))
    return roads

def width_profile(ws):
    """(position, width) along a road: short pieces (they sit in junctions) are ignored; real changes stay"""
    tot = sum(l for l, _ in ws); pos, segs = 0.0, []
    for l, w in ws: segs.append((pos, pos + l, w)); pos += l
    good = [s for s in segs if s[1] - s[0] >= max(20.0, 1.2 * s[2])] or segs
    def med(ss):
        ss = sorted(ss, key=lambda s: s[2]); c = np.cumsum([s[1] - s[0] for s in ss]); return ss[int(np.searchsorted(c, c[-1] / 2))][2]
    base = med(good)
    # split where the width really changes: >35 % for at least max(80 m, 4 widths)
    grp = [[good[0]]]
    for s in good[1:]:
        m = med(grp[-1]); (grp[-1].append(s) if 0.74 < s[2] / m < 1.35 else grp.append([s]))
    big = [g for g in grp if sum(s[1] - s[0] for s in g) >= max(80.0, 4 * med(g))]
    # a wider stretch at the very end of a road, shorter than 120 m, is the swollen mouth of a junction, not a wider road
    while len(big) > 1 and sum(s[1] - s[0] for s in big[0]) < 120 and med(big[0]) > med(big[1]): big.pop(0)
    while len(big) > 1 and sum(s[1] - s[0] for s in big[-1]) < 120 and med(big[-1]) > med(big[-2]): big.pop()
    if len(big) < 2: w = med(big[0]) if big else base; return [(0.0, w), (tot, w)]
    pts = []
    for k, g in enumerate(big):
        w = med(g); a = 0.0 if k == 0 else g[0][0]; b = tot if k == len(big) - 1 else g[-1][1]
        if pts and abs(pts[-1][1] - w) > 0.01:                        # taper: 1 m narrower every 3 m
            t = 1.5 * abs(pts[-1][1] - w); mid = (pts[-1][0] + a) / 2; lo = pts[-2][0]
            pts[-1] = (max(lo, mid - t), pts[-1][1]); a = min(b, mid + t)
        pts += [(a, w), (b, w)]
    return pts

def ribbon(g, prof):
    ws = {round(w, 2) for _, w in prof}
    if len(ws) == 1: return strip(g, prof[0][1])
    out = []
    for (a, wa), (b, wb) in zip(prof, prof[1:]):
        if b - a < 0.05: continue
        s = substring(g, max(0, a), min(g.length, b))
        if s.geom_type != "LineString" or s.length < 0.05: continue
        if abs(wa - wb) < 0.02: out.append(strip(s, wa)); continue
        n = max(2, int(s.length / 4)); q = [s.interpolate(t, normalized=True) for t in np.linspace(0, 1, n + 1)]; cs = []
        for k, p in enumerate(q):
            u = q[min(k + 1, n)]; v = q[max(k - 1, 0)]; d = np.array([u.x - v.x, u.y - v.y]); d /= max(np.linalg.norm(d), 1e-9)
            h = (wa + (wb - wa) * k / n) / 2; nn = np.array([-d[1], d[0]]) * h; cs.append(((p.x + nn[0], p.y + nn[1]), (p.x - nn[0], p.y - nn[1])))
        from shapely.geometry import MultiPoint
        out += [MultiPoint(list(x) + list(y)).convex_hull for x, y in zip(cs, cs[1:])]
    return unary_union(out)

# ------------------------------------------------------------------ 3. draw: main roads first, side roads run into them
def meet(g, at_start, R, o):
    """replace the part of side road g inside main road R by a straight run in g's own direction up to R's line"""
    line, surf, w = R["g"], R["s"], R["w"]; co = g if at_start else LineString(list(g.coords)[::-1]); p0 = Point(co.coords[0])
    out = co.difference(surf.buffer(0.2)); parts = lines_of(out)
    if not parts: return g
    parts = [p for p in parts if p.length > 1.0] or parts
    rest = min(parts, key=lambda p: co.project(Point(p.coords[0])))
    d0 = co.project(Point(rest.coords[0]))
    if d0 > 3 * w + 15: return g
    rest = substring(co, d0, co.length)
    if rest.length < 1.0: return g
    a = min(2.0, rest.length * 0.2); b = min(a + max(15.0, 0.8 * w), rest.length); A, B = rest.interpolate(a), rest.interpolate(b)
    u = np.array([A.x - B.x, A.y - B.y]); n = np.linalg.norm(u)
    if n < 0.5: return g
    u /= n; ray = LineString([(A.x, A.y), tuple(np.array([A.x, A.y]) + u * (o["snap_out"] * w + 8))]); hit = ray.intersection(line)
    keep = [c[:2] for c in substring(rest, a, rest.length).coords]
    if not hit.is_empty:
        h = min((Point(c) for q in getattr(hit, "geoms", [hit]) for c in q.coords), key=lambda q: q.distance(A))
    else: h = line.interpolate(line.project(A))
    new = LineString([(h.x, h.y)] + keep)
    return new if at_start else LineString(list(new.coords)[::-1])

def smooth(g, w):
    """wide roads: take out sideways jogs (they come from measuring, a real road does not have them); never move more than w/4"""
    if w < 7 or g.length < 3 * w: return g
    n = max(8, int(g.length / 3)); t = np.linspace(0, g.length, n + 1); st = t[1]; X = np.array([g.interpolate(x).coords[0][:2] for x in t])
    sg = 1.6 * w / st; r = int(3 * sg) + 1; k = np.exp(-0.5 * (np.arange(-r, r + 1) / sg) ** 2); k /= k.sum()
    pad = lambda c: np.r_[2 * c[0] - c[1:r + 1][::-1], c, 2 * c[-1] - c[-r - 1:-1][::-1]] if n > r else np.pad(c, r, mode="reflect", reflect_type="odd")
    S = lambda Z: np.c_[np.convolve(pad(Z[:, 0]), k, "valid"), np.convolve(pad(Z[:, 1]), k, "valid")]
    Y = S(X); Y = Y + S(X - Y); Y = Y + S(X - Y)                      # repeated on the remainder: jogs go, real curves stay where they are
    d = Y - X; m = np.linalg.norm(d, axis=1, keepdims=True); d *= np.minimum(1, (w / 4) / np.maximum(m, 1e-9)); Y = X + d; Y[0], Y[-1] = X[0], X[-1]
    return LineString(Y)

def close_gaps(L, W, log=print):
    L, W = node_lines(L, W); deg = {}
    for g in L:
        for c in (g.coords[0], g.coords[-1]): deg[key(c)] = deg.get(key(c), 0) + 1
    tr = STRtree(L); add = []; used = set()
    for i, g in enumerate(L):
        if W[i] < 8 or g.length < 5: continue
        for st in (True, False):
            e = key(g.coords[0 if st else -1])
            if deg[e] != 1 or e in used: continue
            q = g.interpolate(min(20, g.length) if st else max(0, g.length - 20)); u = np.array(e) - (q.x, q.y); u /= max(np.linalg.norm(u), 1e-9)
            best = None
            for j in tr.query(Point(e).buffer(1.5 * W[i])):
                if j == i: continue
                p = L[j].interpolate(L[j].project(Point(e))); 
                for c in (key((p.x, p.y)), key(L[j].coords[0]), key(L[j].coords[-1])):
                    v = np.array(c) - e; d = np.linalg.norm(v)
                    if 0 < d <= 1.5 * W[i] and (d < 0.25 * W[i] or v @ u / d > 0.7):
                        sc = d * (1.6 - v @ u / d) * (0.5 if deg.get(c, 0) == 1 and W[j] > 0.6 * W[i] else 1)
                        if best is None or sc < best[0]: best = (sc, c)
            if best: add.append((LineString([e, best[1]]), W[i])); used |= {e, best[1]}
    if add: log(f"closed {len(add)} small gaps in wide roads"); L += [a for a, _ in add]; W += [w for _, w in add]
    return node_lines(L, W) if add else (L, W)

def draw(roads, o, log=print):
    items = []
    for g, ws in roads:
        prof = width_profile(ws); w = float(np.average([p[1] for p in prof])) ; items.append((g, prof, w))
    items.sort(key=lambda t: -(t[2] * min(t[0].length, 400.0) ** 0.5))
    done, cell, dropped = [], {}, 0; S = 60.0
    def cells(b): return [(i, j) for i in range(int(b[0] // S), int(b[2] // S) + 1) for j in range(int(b[1] // S), int(b[3] // S) + 1)]
    def near(geom, d=1.0):
        b = geom.bounds; ids = {k for c in cells((b[0] - d, b[1] - d, b[2] + d, b[3] + d)) for k in cell.get(c, ())}
        return [done[k] for k in sorted(ids) if done[k]["s"].distance(geom) < d]
    for g, prof, w in items:
        L0 = g.length; g = smooth(g, w); sim = g.simplify(float(np.clip(o["tol"] * w, 0.5, 2.0)))
        g = sim if sim.length > 0.5 else g
        nb = near(g)
        if nb:
            cov = g.intersection(unary_union([r["s"].buffer(0.5) for r in nb if r["w"] >= 0.8 * w] or [Polygon()])).length / g.length
            if cov > 0.75: dropped += 1; continue                      # lies inside a wider road: same road twice
        for st in (True, False):
            p = Point(g.coords[0 if st else -1]); c = [r for r in near(p, 1.5)]
            if not c: continue
            R = min(c, key=lambda r: r["g"].distance(p)); g = meet(g, st, R, o)
        if g.length < 1.0: continue
        f = g.length / L0; prof = [(a * f, x) for a, x in prof]
        s = ribbon(g, prof); s = s if s.is_valid else make_valid(s)
        done.append(dict(g=g, s=s, w=w, prof=prof)); k = len(done) - 1
        for c in cells(s.bounds): cell.setdefault(c, []).append(k)
    log(f"{len(done)} continuous roads drawn ({dropped} doubles removed)")
    return done

def cut_lines(done, crs):
    # centerlines cut at every crossing, so the network stays connected; width at the middle of each piece
    tr = STRtree([d["g"] for d in done]); rows = []
    for k, d in enumerate(done):
        g = d["g"]; cut = {0.0, g.length}
        for j in tr.query(g.buffer(0.3)):
            if j == k: continue
            h = done[j]["g"]
            for q in getattr(g.intersection(h), "geoms", [g.intersection(h)]):
                if q.geom_type == "Point": cut.add(g.project(q))
            for c in (h.coords[0], h.coords[-1]):
                if g.distance(Point(c)) < 0.3: cut.add(g.project(Point(c)))
        cs = sorted(cut); cs = [cs[0]] + [b for a, b in zip(cs, cs[1:]) if b - a > 0.3]
        for a, b in zip(cs, cs[1:]):
            s = substring(g, a, b)
            if s.geom_type == "LineString" and s.length > 0.3:
                rows.append(dict(width_m=round(float(np.interp((a + b) / 2, [p[0] for p in d["prof"]], [p[1] for p in d["prof"]])), 2), road_id=k, length_m=round(s.length, 1), geometry=s))
    return gpd.GeoDataFrame(rows, crs=crs)

def fix_junctions(gdf, prob_path=None, log=print, **kw):
    o = dict(D, **kw); crs = gdf.crs
    L, W = [], []
    for g, w in zip(gdf.geometry, gdf["width_m"]):
        for l in lines_of(g): L.append(LineString([key(c) for c in l.coords])) if len({key(c) for c in l.coords}) > 1 else None
        W += [float(w)] * (len(L) - len(W))
    log(f"input {len(L)} lines, {sum(g.length for g in L) / 1000:.1f} km")
    for rnd in range(int(o["rounds"])):                               # the 2nd round tidies what the 1st one brought together
        for _ in range(2):
            L, W, n = collapse_loops(L, W, o, None, log)
            if not n: break
        L, W = close_gaps(L, W, log)
        done = draw(build_roads(L, W, o), o, log); C = cut_lines(done, crs)
        L, W = list(C.geometry), list(C["width_m"])
        L = [LineString([key(c) for c in g.coords]) for g in L]
    surf = unary_union([d["s"] for d in done]).buffer(0.05)
    f = o["fillet"]; surf = surf.buffer(f, quad_segs=6).buffer(-f - 0.05, quad_segs=6, join_style="mitre")
    P = [Polygon(p.exterior, [r for r in p.interiors if Polygon(r).area >= o["min_hole"]]).simplify(0.03) for p in polys(surf) if p.area > 1]
    P = gpd.GeoDataFrame(dict(area_m2=[round(p.area, 1) for p in P]), geometry=P, crs=crs)
    log(f"output {len(C)} lines, {C.length.sum() / 1000:.1f} km; {len(P)} polygons, {P.area.sum() / 1e6:.3f} km2")
    return C, P

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--lines", required=True); p.add_argument("--out", required=True)
    p.add_argument("--layer", default="road_centerlines"); p.add_argument("--bounds", type=float, nargs=4)
    for k, v in D.items(): p.add_argument(f"--{k}", type=float, default=v)
    a = p.parse_args(); import pyogrio
    ly = [x[0] for x in pyogrio.list_layers(a.lines)]; g = gpd.read_file(a.lines, layer=a.layer if a.layer in ly else ly[0])
    if g.crs is None or not g.crs.is_projected: g = g.to_crs(g.estimate_utm_crs())
    if a.bounds: g = g[g.intersects(box(*a.bounds))]
    C, P = fix_junctions(g, **{k: getattr(a, k) for k in D})
    t = tempfile.mkdtemp() + "/o.gpkg"; C.to_file(t, layer="road_centerlines", driver="GPKG"); P.to_file(t, layer="road_polygons", driver="GPKG"); shutil.copyfile(t, a.out); print("wrote", a.out)
