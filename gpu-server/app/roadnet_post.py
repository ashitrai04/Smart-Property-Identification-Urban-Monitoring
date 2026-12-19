"""Road post-processing: probability raster -> clean centreline network.

Copied verbatim from the project's own `ortho_roads.py`. The geometry here is
intricate - seeded point merging that thins a dense line without collapsing
it, near-duplicate link removal that kills fans and double lines, cycle
pruning, spur pruning, width from edge-to-edge cross sections of the
predicted surface, and re-centring each point on the middle of its road - and
transcribing it by hand would have been a slow way to introduce a subtle bug.
The function bodies below are the script's bytes.

The one change is how settings arrive. The script reads them from argparse as
`A.min_area` and `A.spur_m`; here they are module-level constants with the
same defaults, so a caller can override them without a command line.

`o` is the dict the script passes around: {"road": HxW float32 probability,
"n": side length}. The road functions expect a SQUARE array, so a caller pads
with zeros - "no road" - exactly as the script does.
"""
import threading
from contextlib import contextmanager

import numpy as np
import networkx as nx
import sknw
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

import fastmorph as fm

from roadnet_arch import RES

# The script's argparse defaults, as constants.
MIN_AREA = 15.0      # m2: a road blob smaller than this is noise
SPUR_M = 4.0         # m: dead-end spurs shorter than this are pruned

_RES_LOCK = threading.RLock()


class _Args:
    """Stands in for the script's argparse namespace, same defaults."""
    min_area = MIN_AREA
    spur_m = SPUR_M


A = _Args()


def mask_graph(o, min_area_m2=None, step_px=None):
    # Both of these are the script's expressions, restored. They had been
    # frozen at the values they take at 15 cm (20 and 2), which is correct for
    # the drone ortho and wrong for a 30 cm raster: the sampling step would be
    # 6 m instead of 3 m along every link, and the closing twice as wide as it
    # should be.
    min_area_m2 = A.min_area if min_area_m2 is None else min_area_m2
    step_px = step_px or max(4, int(round(3.0 / RES)))
    """Road mask -> centerline graph (skeleton), points every ~1.5 m."""
    m = o["road"] > 0.5
    m = fm.binary_closing_iter(m, max(1, int(round(0.3 / RES)))) | m
    lab, k = ndi.label(m); sz = np.bincount(lab.ravel()); keep = sz >= min_area_m2 / RES**2; keep[0] = False; m = keep[lab]
    G = sknw.build_sknw(skeletonize(m), multi=False)
    P, E, nid = [], [], {}
    def add(xy): P.append(np.array([xy[1], xy[0]], np.float32)); return len(P) - 1     # (row, col) -> (x, y)
    for n_ in G.nodes: nid[n_] = add(G.nodes[n_]["o"])
    for u, v in G.edges():
        pts = G.edges[u, v]["pts"]; ids = [nid[u]] + [add(q) for q in pts[step_px:-step_px:step_px]] + [nid[v]]
        E += [(a, b) for a, b in zip(ids, ids[1:]) if a != b]
    return np.array(P, np.float32).reshape(-1, 2), E

def on_road(o, a, b, need=0.8, thr=0.5):
    n = max(2, int(np.hypot(*(b - a)) / 3)); t = np.linspace(0, 1, n)[:, None]; q = np.round(a + (b - a) * t).astype(int)
    q = q.clip(0, o["n"] - 1); return (o["road"][q[:, 1], q[:, 0]] > thr).mean() >= need

def bridge(o, P, E, max_m=30.0, cone_deg=50, short_m=8.0, need=0.6, thr=0.3):
    """Join each dead end to the network ahead of it (a point, or the middle of a line = T-junction)
    when the gap lies on predicted road."""
    G = nx.Graph(); G.add_nodes_from(range(len(P))); G.add_edges_from(E); P = [np.asarray(q, np.float32) for q in P]
    maxp = max_m / RES; cosc = np.cos(np.radians(cone_deg)); shortp = short_m / RES; cos_short = np.cos(np.radians(100))
    for u in [n for n in list(G.nodes) if G.degree(n) == 1]:
        if G.degree(u) != 1: continue
        w = next(iter(G.neighbors(u))); dirv = P[u] - P[w]; nd = np.linalg.norm(dirv)
        if nd < 1: continue
        dirv = dirv / nd; best = None
        near = set(nx.single_source_shortest_path_length(G, u, cutoff=3))
        for a, b in list(G.edges()):
            if a in near and b in near: continue
            ab = P[b] - P[a]; L2 = float(ab @ ab)
            t = 0.0 if L2 < 1e-6 else float(np.clip((P[u] - P[a]) @ ab / L2, 0, 1))
            c = P[a] + ab * t; dv = c - P[u]; dist = float(np.linalg.norm(dv))
            if dist < 1 or dist > maxp: continue
            if (dv @ dirv) / dist < (cos_short if dist <= shortp else cosc): continue   # short gaps: almost any direction (corners)
            if not on_road(o, P[u], c, need, thr): continue
            if best is None or dist < best[0]: best = (dist, a, b, t, c)
        if best is None: continue
        dist, a, b, t, c = best
        if t * np.linalg.norm(P[b] - P[a]) < 2 / RES: G.add_edge(u, a)                  # close to an end point -> use it
        elif (1 - t) * np.linalg.norm(P[b] - P[a]) < 2 / RES: G.add_edge(u, b)
        else:                                                                           # split the line: T-junction
            k = len(P); P.append(c.astype(np.float32)); G.remove_edge(a, b); G.add_edges_from([(a, k), (k, b), (u, k)])
    G.remove_nodes_from([n for n in list(G.nodes) if G.degree(n) == 0])
    return np.array(P, np.float32).reshape(-1, 2), list(G.edges())

def clean(o, P, E, merge_m=3.0, loop_m=40.0, spur_m=None):
    spur_m = A.spur_m if spur_m is None else spur_m
    """Merge near points, drop small loops (triangles / fans), prune short spurs, straighten runs between junctions."""
    if len(E) == 0: return P, E
    from scipy.spatial import cKDTree
    # 1 merge points closer than merge_m
    # seed clustering (NOT chained): a seed takes the unassigned points within merge_m of itself only,
    # so a road drawn with dense points is thinned, never collapsed into one point
    deg = np.bincount(np.array(E, int).ravel(), minlength=len(P)); tree = cKDTree(P)
    inv = -np.ones(len(P), int); seeds = []
    for i in np.argsort(-deg, kind="stable"):                 # junctions first, so they stay where they are
        if inv[i] >= 0: continue
        grp = [j for j in tree.query_ball_point(P[i], merge_m / RES) if inv[j] < 0]
        inv[grp] = len(seeds); seeds.append(grp)
    P2 = np.array([P[g].mean(0) for g in seeds], np.float32)
    G = nx.Graph()
    for i, j in E:
        a, b = int(inv[i]), int(inv[j])
        if a != b: G.add_edge(a, b)
    L = lambda u, v: float(np.hypot(*(P2[u] - P2[v])))
    # 1b drop links that do not lie on predicted road (shortcuts across buildings)
    G.remove_edges_from([(u, v) for u, v in list(G.edges()) if L(u, v) * RES > 6 and not on_road(o, P2[u], P2[v], need=0.6)])
    # 1c drop near-duplicate links: >=80% of the link lies within 2.5 m of other (non-touching) links -> fans, double lines
    from shapely.geometry import LineString as _LS, Point as _Pt
    from shapely import STRtree as _Tree
    for _ in range(2):
        ed = list(G.edges()); 
        if len(ed) < 2: break
        geoms = [_LS([P2[u], P2[v]]) for u, v in ed]; tree = _Tree(geoms); rm = set(); tol = 2.5 / RES
        for k in sorted(range(len(ed)), key=lambda k: geoms[k].length):          # shortest first
            if k in rm or geoms[k].length * RES < 6: continue
            u, v = ed[k]; n_s = max(3, int(geoms[k].length / 3)); hits = 0
            near = [m for m in tree.query(geoms[k].buffer(tol)) if m != k and m not in rm and not ({u, v} & set(ed[m]))]
            if not near: continue
            for t in np.linspace(0.15, 0.85, n_s):
                q = _Pt(*(P2[u] + (P2[v] - P2[u]) * t))
                if min(geoms[m].distance(q) for m in near) < tol: hits += 1
            if hits / n_s >= 0.8: rm.add(k)
        if not rm: break
        G.remove_edges_from([ed[k] for k in rm])
    # 2 remove small loops: drop the longest edge of every cycle shorter than loop_m
    for _ in range(50):
        changed = False
        for cyc in nx.cycle_basis(G):
            ed = list(zip(cyc, cyc[1:] + cyc[:1])); per = sum(L(u, v) for u, v in ed)
            if per * RES < loop_m:
                u, v = max(ed, key=lambda e: L(*e))
                if G.has_edge(u, v): G.remove_edge(u, v); changed = True
        if not changed: break
    # 3 prune short dead-end spurs hanging off a junction
    for _ in range(3):
        rm = []
        for u in [n for n in G.nodes if G.degree(n) == 1]:
            chain, prev, cur, length = [u], None, u, 0.0
            while True:
                nb = [w for w in G.neighbors(cur) if w != prev]
                if len(nb) != 1: break
                length += L(cur, nb[0]); prev, cur = cur, nb[0]; chain.append(cur)
                if G.degree(cur) != 2: break
            if G.degree(cur) >= 3 and length * RES < spur_m: rm += chain[:-1]
        if not rm: break
        G.remove_nodes_from(rm)
    G.remove_nodes_from([n for n in list(G.nodes) if G.degree(n) == 0])
    # 4 straighten every run between junctions / ends (tolerance grows with road width)
    dist = ndi.distance_transform_edt(o["road"] > 0.5)
    key = {n for n in G.nodes if G.degree(n) != 2}; seen = set(); newP = [p for p in P2]; newE = []
    def runs():
        for u in key:
            for w in G.neighbors(u):
                if (u, w) in seen: continue
                ch, prev, cur = [u, w], u, w
                while cur not in key:
                    nx_ = [z for z in G.neighbors(cur) if z != prev]
                    if not nx_: break
                    prev, cur = cur, nx_[0]; ch.append(cur)
                    if cur == u: break
                for a, b in zip(ch, ch[1:]): seen.add((a, b)); seen.add((b, a))
                yield ch
        for comp in nx.connected_components(G):          # pure loops with no junction
            if not (comp & key):
                ch = list(comp)
                if all((a, b) not in seen for a, b in zip(ch, ch[1:])):
                    cyc = nx.cycle_basis(G.subgraph(comp)); 
                    if cyc: yield cyc[0] + [cyc[0][0]]
    from shapely.geometry import LineString as _LS
    for ch in runs():
        q = np.array([P2[n] for n in ch]); qi = np.round(q).astype(int).clip(0, o["n"] - 1)
        w_m = float(np.median(2 * dist[qi[:, 1], qi[:, 0]])) * RES
        tol = float(np.clip(0.5 * w_m, 1.5, 5.0)) / RES
        c = np.array(_LS(q).simplify(tol).coords) if len(q) > 2 else q
        ids = [ch[0]] + [len(newP) + k for k in range(len(c) - 2)] + [ch[-1]]
        newP += [np.float32(x) for x in c[1:-1]]
        newE += [(a, b) for a, b in zip(ids, ids[1:]) if a != b]
    return np.array(newP, np.float32).reshape(-1, 2), newE

def cross_sections(o, P, E, max_m=25.0, thr=0.4):
    """Per link: road width from edge-to-edge cross-sections of the predicted road surface, and how far the link
    sits off the road's middle. Points are then moved to the middle (junctions: average of their roads)."""
    road = o["road"]; n = o["n"]; R_ = int(max_m / RES); offs = np.arange(-R_, R_ + 1)
    shift = np.zeros_like(P); cnt = np.zeros(len(P)); widths = []
    for i, j in E:
        a, b = P[i], P[j]; d = b - a; L_ = np.linalg.norm(d)
        if L_ < 1: widths.append(np.nan); continue
        t_ = d / L_; nrm = np.array([-t_[1], t_[0]])
        ws, cs = [], []
        for t in np.linspace(0.15, 0.85, max(3, int(L_ * RES / 2))):
            c = a + d * t; q = c[None] + offs[:, None] * nrm[None]
            qi = np.round(q).astype(int); ok = (qi[:, 0] >= 0) & (qi[:, 0] < n) & (qi[:, 1] >= 0) & (qi[:, 1] < n)
            v = np.zeros(len(offs), bool); v[ok] = road[qi[ok, 1], qi[ok, 0]] > thr
            if not v.any(): continue
            k0 = R_ if v[R_] else int(np.argmin(np.where(v, np.abs(offs), 10**9)))      # nearest road pixel to the line
            if abs(offs[k0]) > 3 / RES: continue
            gap = int(3 / RES)                                                              # jump medians up to 3 m
            lo = k0
            while lo > 0 and (v[lo - 1] or (lo - gap > 0 and v[max(0, lo - gap):lo].any() and v[max(0, lo - gap - 1)])): lo -= 1
            hi = k0
            while hi < len(offs) - 1 and (v[hi + 1] or (hi + gap < len(offs) - 1 and v[hi + 1:hi + 1 + gap].any() and v[min(len(offs) - 1, hi + gap + 1)])): hi += 1
            while lo < k0 and not v[lo]: lo += 1
            while hi > k0 and not v[hi]: hi -= 1
            if lo == 0 or hi == len(offs) - 1: continue                                    # runs off the chip / too wide
            ws.append((hi - lo + 1) * RES); cs.append((offs[lo] + offs[hi]) / 2)
        if len(ws) >= 2:
            widths.append(float(np.median(ws))); s = float(np.median(cs)) * nrm
            shift[i] += s; shift[j] += s; cnt[i] += 1; cnt[j] += 1
        else: widths.append(np.nan)
    P2 = P + shift / np.maximum(cnt, 1)[:, None]
    return P2, np.array(widths)


# -- render_roads.py's network cleanup (its steps 0a-0c) -------------------
# The road package is a chain: ortho_roads.py decodes the network and
# render_roads.py cleans and draws it. Its drawing settings (flat caps,
# mitred joins, one width per stroke) were already ported; these three
# cleaning rules were not, so a satellite or drone run kept false-positive
# specks the script would have removed and left real roads broken where a
# tree or a shadow hid a stretch of them.
#
# The script's own argparse defaults, as constants.
# The script's figure for step 0a, kept as the documented value for a
# caller that deliberately asks for the repair. It is NOT the default
# here any more - see tidy_network.
LONG_GAP = 150.0     # m: join two dead ends that point straight at each other
LONG_CONE = 12.0     # deg: how straight "straight at each other" has to be
SPUR_DROP = 20.0     # m: drop a piece loose at one end and shorter than this
MIN_ISLAND = 100.0   # m: drop a component connected to nothing, shorter
LONE_LEN = 300.0     # m: ... and one shorter than this with no road near it
LONE_GAP = 50.0      # m: what "near it" means, for that rule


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
    d = min(back, g.length)
    e = np.asarray(g.coords[0] if at_start else g.coords[-1], float)[:2]
    q = g.interpolate(d if at_start else g.length - d)
    v = e - np.array([q.x, q.y])
    nn = float(np.linalg.norm(v))
    return v / nn if nn > 1e-6 else None


def tidy_network(geoms, ws, window_m=None, long_gap=0.0):
    """render_roads.py's steps 0a-0c, on merged centrelines, in metres.

    Returns (geoms, widths, stats). The script runs on a whole ortho, where
    a 300 m component with no neighbour really is a false positive. An AOI
    is often smaller than that, and a road crossing a 200 m AOI is clipped
    to at most its diagonal, so the script's flat thresholds would delete
    the one real road in a small window. `window_m` is the raster's
    diagonal: the two drop lengths are capped at a fraction of it, so they
    reach the script's values on an ortho and shrink to removing specks on
    a small AOI. The joining and spur rules are the script's unchanged.
    """
    from scipy.spatial import cKDTree
    from shapely import STRtree
    from shapely.geometry import LineString
    from shapely.ops import unary_union

    geoms = list(geoms)
    ws = [float(x) for x in ws]
    stats = {}

    # 0a. long straight gaps: a main road broken where trees or shadow hid
    #     it. Two dead ends pointing at each other, similar width -> joined.
    #
    # OFF unless a caller asks for it, where the script defaults it to 150 m.
    # The step invents a straight line between two dead ends and then draws
    # it, at road width, as carriageway: the output asserts a road across
    # ground the model never saw one on, and up to 150 m of it. On a drone
    # AOI with open fields between streets that is two unrelated road ends
    # bridged across a field, which is what it was reported as - a long
    # tapering wedge of "road" over bare ground, between two real roads.
    #
    # neaten() already defaults it off for this reason and says so. This
    # module did not, and it runs FIRST, so turning it off downstream could
    # not help: the invented line was already in the network by then.
    if long_gap > 0 and len(geoms) > 1:
        cnt = _end_count(geoms)
        D = []
        for i, g in enumerate(geoms):
            if g.length < 20:
                continue
            for st in (True, False):
                if cnt[_k2(g.coords[0 if st else -1])] == 1:
                    hv = _head(g, st)
                    if hv is not None:
                        D.append((i, np.asarray(
                            g.coords[0 if st else -1], float)[:2], hv))
        cand = []
        if len(D) > 1:
            kd = cKDTree(np.array([d[1] for d in D]))
            for a_, b_ in kd.query_pairs(long_gap):
                (ia, pa, ha), (ib, pb, hb) = D[a_], D[b_]
                if ia == ib:
                    continue
                v = pb - pa
                d = float(np.linalg.norm(v))
                if d < 5:
                    continue
                aa = np.degrees(np.arccos(np.clip(ha @ v / d, -1, 1)))
                ab = np.degrees(np.arccos(np.clip(hb @ -v / d, -1, 1)))
                r_ = ws[ia] / max(ws[ib], 0.1)
                if aa < LONG_CONE and ab < LONG_CONE and 0.5 <= r_ <= 2.0:
                    cand.append((d * (1 + (aa + ab) / 30), a_, b_))
        used, nj = set(), 0
        for _sc, a_, b_ in sorted(cand):
            if a_ in used or b_ in used:
                continue
            used |= {a_, b_}
            geoms.append(LineString([tuple(D[a_][1]), tuple(D[b_][1])]))
            ws.append(min(ws[D[a_][0]], ws[D[b_][0]]))
            nj += 1
        stats["joined_gaps"] = nj

    # 0b. short hanging pieces: connected at one end, loose at the other.
    if SPUR_DROP > 0 and geoms:
        cnt = _end_count(geoms)
        keep = []
        for g in geoms:
            a_, b_ = cnt[_k2(g.coords[0])], cnt[_k2(g.coords[-1])]
            keep.append(not ((a_ == 1) != (b_ == 1) and g.length < SPUR_DROP))
        stats["dropped_spurs"] = len(keep) - sum(keep)
        geoms = [g for g, k_ in zip(geoms, keep) if k_]
        ws = [w for w, k_ in zip(ws, keep) if k_]

    # 0c. lonely pieces: a component joined to nothing else.
    min_island, lone_len = MIN_ISLAND, LONE_LEN
    if window_m:
        min_island = min(min_island, 0.15 * float(window_m))
        lone_len = min(lone_len, 0.25 * float(window_m))
    if geoms and (min_island > 0 or lone_len > 0):
        par_ = list(range(len(geoms)))

        def fu(x):
            while par_[x] != x:
                par_[x] = par_[par_[x]]
                x = par_[x]
            return x

        first = {}
        for i, g in enumerate(geoms):
            for c in (g.coords[0], g.coords[-1]):
                k_ = _k2(c)
                if k_ in first:
                    par_[fu(i)] = fu(first[k_])
                else:
                    first[k_] = i
        comp = {}
        for i in range(len(geoms)):
            comp.setdefault(fu(i), []).append(i)
        tr = STRtree(geoms)
        drop = set()
        for mem in comp.values():
            tot = sum(geoms[i].length for i in mem)
            if tot < min_island:
                drop |= set(mem)
                continue
            if tot < lone_len:
                ms = set(mem)
                u = unary_union([geoms[i] for i in ms])
                near = any(j not in ms and geoms[j].distance(u) < LONE_GAP
                           for j in tr.query(u.buffer(LONE_GAP)))
                if not near:
                    drop |= ms
        if len(drop) == len(geoms) and comp:
            # Never return an empty network because every piece of a small
            # window looked lonely: keep the longest component.
            best = max(comp.values(),
                       key=lambda m: sum(geoms[i].length for i in m))
            drop -= set(best)
            stats["kept_longest"] = True
        stats["dropped_lonely"] = len(drop)
        stats["dropped_lonely_m"] = round(
            sum(geoms[i].length for i in drop), 1)
        geoms = [g for i, g in enumerate(geoms) if i not in drop]
        ws = [w for i, w in enumerate(ws) if i not in drop]

    return geoms, ws, stats


# ── one entry point for the server ────────────────────────────────────────
def centrelines(prob, transform, crs, thresh=0.5, min_area=None, spur_m=None,
                gsd=None, tidy=True):
    """Road probability raster -> (GeoDataFrame of centrelines, road polygons).

    The script's chain, in the script's order: skeleton graph, clean, bridge
    the gaps that lie on predicted road, measure width from cross-sections of
    the predicted surface, then merge the links into long lines and buffer
    them to a surface.

    `gsd` is the pixel size of `prob` in metres; it defaults to RES. Every
    distance in this module is in pixels, so the raster's own resolution has
    to come in with it - ortho_roads.py reads it off the file and derives all
    of these from it. The road functions want a SQUARE array, so it is padded
    with zeros - "no road" - exactly as the script does, and the padding is
    never read back because every point comes from the skeleton of the
    unpadded part.

    `tidy=False` leaves out the three cleaning rules below, for a caller that
    is about to run `roadneat`, which applies them itself in the script's own
    order - after noding the network, which is where the script puts them.
    Running them here as well would apply the same rules twice, once to a
    network whose T-junctions are not yet shared vertices.
    """
    import geopandas as gpd
    from shapely.geometry import LineString
    from shapely.ops import linemerge, unary_union

    if min_area is not None: A.min_area = float(min_area)
    if spur_m is not None: A.spur_m = float(spur_m)

    h, w = prob.shape[:2]
    n = max(h, w)
    sq = np.zeros((n, n), np.float32)
    sq[:h, :w] = np.asarray(prob, np.float32)
    o = dict(road=sq, n=n)

    with _at_res(gsd):
        return _chain(o, n, h, w, sq, transform, crs, thresh,
                      gpd, LineString, linemerge, unary_union, tidy=tidy)


@contextmanager
def _at_res(gsd):
    """Run the chain with the module's RES set to this raster's pixel size.

    The functions below are the script's bytes and read RES as a global, as
    the script does. The script sets it once from the file it was given; here
    one process serves rasters at several resolutions, so it is set per call
    and put back afterwards. The job queue runs one job at a time, and this is
    CPU work inside that job, so there is no second caller to race with - the
    lock is belt and braces, and cheap.
    """
    global RES
    with _RES_LOCK:
        prev = RES
        if gsd:
            RES = float(gsd)
        try:
            yield
        finally:
            RES = prev


def _chain(o, n, h, w, sq, transform, crs, thresh,
           gpd, LineString, linemerge, unary_union, tidy=True):
    P, E = mask_graph(o)
    if not len(E):
        empty = gpd.GeoDataFrame({"width_m": [], "length_m": []}, geometry=[], crs=crs)
        return empty, empty
    P, E = clean(o, P, E)
    P, E = bridge(o, P, E)
    if not len(E):
        empty = gpd.GeoDataFrame({"width_m": [], "length_m": []}, geometry=[], crs=crs)
        return empty, empty
    P, XW = cross_sections(o, P, E)

    # Fallback width where no cross-section could be measured: the distance
    # transform of the mask, which is what the script falls back to too.
    dist = ndi.distance_transform_edt(sq > thresh) * RES

    # pixel -> world. `transform` is the rasterio affine of the probability
    # raster, so the half-pixel offset puts a point at the centre of its cell.
    segs, widths = [], []
    for k, (i, j) in enumerate(E):
        pa, pb = P[i], P[j]
        wa = transform * (float(pa[0]) + 0.5, float(pa[1]) + 0.5)
        wb = transform * (float(pb[0]) + 0.5, float(pb[1]) + 0.5)
        if wa == wb:
            continue
        q = np.round(pa + (pb - pa) * np.linspace(0, 1, 9)[:, None]).astype(int).clip(0, n - 1)
        wid = float(XW[k]) if k < len(XW) and np.isfinite(XW[k]) \
            else float(np.median(2 * dist[q[:, 1], q[:, 0]]))
        segs.append((wa, wb))
        widths.append(wid)

    if not segs:
        empty = gpd.GeoDataFrame({"width_m": [], "length_m": []}, geometry=[], crs=crs)
        return empty, empty

    # Merge the links into long lines, one width per line, and simplify each
    # run between bends by half its own width.
    G = nx.Graph()
    for (a, b), wd in zip(segs, widths):
        ka, kb = (round(a[0], 2), round(a[1], 2)), (round(b[0], 2), round(b[1], 2))
        if ka != kb:
            G.add_edge(ka, kb, w=wd)

    lines = []
    for comp in nx.connected_components(G):
        sub = G.subgraph(comp)
        merged = linemerge([LineString([a, b]) for a, b in sub.edges()])
        comp_w = float(np.median([d["w"] for _, _, d in sub.edges(data=True)]))
        for ln in getattr(merged, "geoms", [merged]):
            # The width of *this* line, taken from the links it is actually
            # made of. This used to be the component's median given to every
            # line in it, which meant a connected network reported one width
            # throughout: measured on an Ongole AOI, 131 of 140 centrelines
            # came back at exactly 5.10 m, so a recorded 8 m carriageway read
            # as a 2.9 m narrowing on every segment of that road. A width is
            # a property of a road, not of a network.
            cs = list(ln.coords)
            ws = []
            for u, v in zip(cs, cs[1:]):
                d = sub.get_edge_data((round(u[0], 2), round(u[1], 2)),
                                      (round(v[0], 2), round(v[1], 2)))
                if d is not None:
                    ws.append(d["w"])
            wm = float(np.median(ws)) if ws else comp_w
            lines.append((ln.simplify(float(np.clip(0.5 * wm, 1.5, 5.0))), wm))

    # render_roads.py's cleaning rules, the last stage of the chain - unless
    # the caller is about to run the whole of render_roads.py, which does
    # them itself and in the right place.
    if tidy:
        lg, lw, tstats = tidy_network([ln for ln, _ in lines],
                                      [wd for _, wd in lines],
                                      window_m=float(np.hypot(h, w) * RES))
        if tstats:
            print("[roadnet_post] tidy %s" % tstats, flush=True)
    else:
        lg = [ln for ln, _ in lines]
        lw = [wd for _, wd in lines]

    L = gpd.GeoDataFrame(
        {"width_m": [round(wd, 2) for wd in lw],
         "length_m": [round(g.length, 1) for g in lg]},
        geometry=lg, crs=crs)
    L = L[L["length_m"] > 2].reset_index(drop=True)
    if L.empty:
        return L, L

    polys = unary_union([ln.buffer(max(wd, 2.0) / 2, cap_style="flat",
                                   join_style="mitre", mitre_limit=2)
                         for ln, wd in zip(L.geometry, L["width_m"])])
    S = gpd.GeoDataFrame(geometry=[polys], crs=crs).explode(index_parts=False).reset_index(drop=True)
    return L, S
