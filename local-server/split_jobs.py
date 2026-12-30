"""Large areas: split into pieces, run them on every model server, rejoin them.

One model job covers one drawn area on one GPU server, and some models refuse
large areas outright - road extraction stops at 80 megapixels, about 1.8 km2,
because it traces the whole network in memory at 15 cm. An area larger than
SPLIT_KM2 is therefore run as pieces of about PIECE_KM on a side, each asked
for with a BUFFER_M margin, all queued at once on the shared queue so every
model server takes some. When they have all finished the pieces are rejoined
so that no piece edge shows:

  * separate objects (buildings, plots, change findings) are kept whole and
    by exactly one piece - the one whose inner square holds the object's
    centre. The margin is what lets an object on an edge come back whole;
  * surfaces (land use, water, road surface, water and vegetation change) are
    cut to each piece's inner square and then merged class by class across
    the edges, so a field or a lake that crosses an edge is one polygon again;
  * lines (road centrelines) keep their own attributes and have their ends
    snapped together where they meet an edge, so the network is continuous;
  * the land-use colour overlay is composed tile by tile from the pieces, each
    shown only inside its own square, and the GeoTIFF export is mosaicked the
    same way.

To the webapp a split run is one job: it answers the same /area/<id> routes
with the same fields, so nothing in the panel has to know it was split. No
model, inference or post-processing code runs here - this only partitions the
area and reassembles finished output.
"""
import io
import json
import math
import os
import re
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
import warnings
from pathlib import Path

SPLIT_KM2 = float(os.environ.get("SPLIT_KM2", "1.5"))
PIECE_KM = float(os.environ.get("SPLIT_PIECE_KM", "1.0"))
BUFFER_M = float(os.environ.get("SPLIT_BUFFER_M", "40"))
MAX_PIECES = int(os.environ.get("SPLIT_MAX_PIECES", "900"))
SNAP_M = 2.5

# Tasks whose polygons are continuous cover, merged across piece edges.
SURFACE_TASKS = {"landcover", "water", "waterquality", "waterchange", "vegchange"}
# Road extraction: its polygons are the carriageway surface (merged), its
# lines the centrelines (snapped).
MIXED_TASKS = {"roadnet", "roadnet_v2", "roadnet_param"}


def _http(url, data=None, method=None, timeout=120, raw=False):
    req = urllib.request.Request(
        url, method=method,
        data=None if data is None else json.dumps(data).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read()
        return body if raw else json.loads(body or b"{}")


def _utm_epsg(lon, lat):
    return (32600 if lat >= 0 else 32700) + int((lon + 180) // 6) + 1


def area_km2(geom_json):
    from shapely.geometry import shape
    from shapely.ops import transform
    import pyproj
    g = shape(geom_json.get("geometry", geom_json))
    c = g.centroid
    to = pyproj.Transformer.from_crs(4326, _utm_epsg(c.x, c.y), always_xy=True).transform
    return transform(to, g).area / 1e6, g


def pieces_for(aoi_geom):
    """Inner squares that tile the area's box, and their buffered request areas."""
    from shapely.geometry import box, mapping
    w, s, e, n = aoi_geom.bounds
    mid = (s + n) / 2.0
    kx = 111.320 * math.cos(math.radians(mid))
    ky = 110.574
    nx = max(1, math.ceil((e - w) * kx / PIECE_KM))
    ny = max(1, math.ceil((n - s) * ky / PIECE_KM))
    dx, dy = (e - w) / nx, (n - s) / ny          # even split: no sliver at the end
    bx, by = BUFFER_M / 1000.0 / kx, BUFFER_M / 1000.0 / ky
    grown = aoi_geom.buffer(max(bx, by))
    out = []
    for iy in range(ny):
        for ix in range(nx):
            inner = box(w + ix * dx, s + iy * dy, w + (ix + 1) * dx, s + (iy + 1) * dy)
            if not inner.intersects(aoi_geom):
                continue
            outer = box(*inner.buffer(1).bounds).intersection(
                box(inner.bounds[0] - bx, inner.bounds[1] - by,
                    inner.bounds[2] + bx, inner.bounds[3] + by))
            ask = outer.intersection(grown)
            if ask.is_empty:
                continue
            out.append({"inner": list(inner.bounds), "ask": mapping(ask)})
    return out


class SplitRuns:
    def __init__(self, data_dir, gpu_server):
        self.root = Path(data_dir) / "_runs" / "split"
        self.root.mkdir(parents=True, exist_ok=True)
        self.gpu = gpu_server.rstrip("/")
        self.lock = threading.RLock()
        self.runs = {}
        self.tile_cache = {}
        for meta in self.root.glob("split_*/meta.json"):
            try:
                m = json.loads(meta.read_text(encoding="utf-8"))
                self.runs[m["id"]] = m
            except Exception:                                 # noqa: BLE001
                pass
        threading.Thread(target=self._loop, daemon=True, name="split-runs").start()

    # ── bookkeeping ───────────────────────────────────────────────
    @staticmethod
    def is_split(jid):
        return bool(jid) and jid.startswith("split_")

    def _dir(self, pid):
        return self.root / pid

    def _save(self, m):
        d = self._dir(m["id"])
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / "meta.json.tmp"
        tmp.write_text(json.dumps(m), encoding="utf-8")
        os.replace(tmp, d / "meta.json")

    def get(self, pid):
        with self.lock:
            return self.runs.get(pid)

    # ── starting one ──────────────────────────────────────────────
    def maybe_split(self, payload):
        """Start a split run for a large area, or None to run it as one job."""
        aoi = (payload or {}).get("aoi")
        if not aoi or (payload.get("task") or "hisup") in ("floorchange",):
            # Floor change reads the survey records in the area, not pixels.
            return None
        try:
            km2, geom = area_km2(aoi)
        except Exception:                                     # noqa: BLE001
            return None
        if km2 <= SPLIT_KM2:
            return None
        parts = pieces_for(geom)
        if len(parts) < 2:
            return None
        if len(parts) > MAX_PIECES:
            raise ValueError("that area would be %d pieces, over the %d allowed - "
                             "draw a smaller area" % (len(parts), MAX_PIECES))
        pid = "split_" + uuid.uuid4().hex[:10]
        base = {k: v for k, v in payload.items() if k != "aoi"}
        # The image is chosen once, by the first piece, and pinned for the
        # rest: left to choose for themselves, pieces at the edge of the drone
        # flight would fall back to satellite and one result would mix both.
        first = _http(self.gpu + "/area", dict(base, aoi=self._feature(parts[0]["ask"])))
        img = first.get("imagery") or {}
        if img.get("id") and not base.get("imagery_id"):
            base["imagery_id"] = img["id"]
        parts[0]["job"] = first["id"]
        for p in parts[1:]:
            p["job"] = _http(self.gpu + "/area", dict(base, aoi=self._feature(p["ask"])))["id"]
        for p in parts:
            p.update(status="queued", progress=0.0, tries=1)
        m = {"id": pid, "task": base.get("task") or "hisup", "payload": base,
             "aoi": aoi, "km2": round(km2, 3), "imagery": img, "parts": parts,
             "status": "running", "created": time.time(), "message": None}
        with self.lock:
            self.runs[pid] = m
            self._save(m)
        return {"id": pid, "task": m["task"], "status": "queued", "imagery": img,
                "pieces": len(parts)}

    @staticmethod
    def _feature(geom):
        return {"type": "Feature", "properties": {}, "geometry": geom}

    # ── following it ──────────────────────────────────────────────
    def _loop(self):
        while True:
            time.sleep(5)
            for pid in list(self.runs):
                m = self.get(pid)
                if not m or m["status"] not in ("running", "merging"):
                    continue
                try:
                    self._tick(m)
                except Exception as e:                        # noqa: BLE001
                    print("[split] %s: %s" % (pid, e), flush=True)

    def _tick(self, m):
        if m["status"] == "merging":
            return
        changed = False
        for p in m["parts"]:
            if p["status"] not in ("queued", "running"):
                continue
            try:
                d = _http("%s/area/%s" % (self.gpu, p["job"]), timeout=30)
            except urllib.error.HTTPError as e:
                if e.code == 404:          # the model server lost it: run it again
                    d = {"status": "failed", "message": "job vanished"}
                else:
                    continue
            except Exception:                                 # noqa: BLE001
                continue
            st = d.get("status")
            p["progress"] = float(d.get("progress") or 0.0)
            if st in ("queued", "running"):
                p["status"] = st
                continue
            msg = str(d.get("message") or "")
            if st == "done":
                p["status"] = "done"
                p["stats"] = d.get("stats") or {}
            elif "does not overlap" in msg.lower() or "no ingested imagery" in msg.lower():
                p["status"] = "empty"
            elif st == "cancelled":
                p["status"] = "cancelled"
            elif p.get("tries", 1) < 2:
                # Once more: a piece can fail for a passing reason (the card was
                # full, the server restarted under it).
                try:
                    p["job"] = _http(self.gpu + "/area", dict(m["payload"], aoi=self._feature(p["ask"])))["id"]
                    p["status"], p["tries"] = "queued", p.get("tries", 1) + 1
                except Exception:                             # noqa: BLE001
                    p["status"], p["why"] = "failed", msg[:200]
            else:
                p["status"], p["why"] = "failed", msg[:200]
            changed = True
        if all(p["status"] not in ("queued", "running") for p in m["parts"]):
            if any(p["status"] == "cancelled" for p in m["parts"]):
                m["status"] = "cancelled"
            elif not any(p["status"] == "done" for p in m["parts"]):
                # Every piece failed (or found no imagery): there is no result
                # to join, and calling it "done" put an empty run in Recent runs
                # looking finished - a water quality run with no map, because
                # every piece had failed for want of Sentinel-2 credentials.
                why = next((p.get("why") for p in m["parts"] if p.get("why")), "")
                m["status"] = "failed"
                m["message"] = ("every piece failed: " + why) if why else \
                    "no piece produced a result (the area has no imagery for this model)"
            else:
                m["status"] = "merging"
                with self.lock:
                    self._save(m)
                self._merge(m)
                return
            changed = True
        if changed:
            with self.lock:
                self._save(m)

    def resume(self, pid):
        """Run the pieces of a cancelled or failed split run that did not finish.

        Finished pieces are kept; only the rest are queued again, as new jobs.
        """
        m = self.get(pid)
        if not m:
            return None
        if m["status"] in ("running", "merging"):
            return {"id": pid, "status": "running"}
        again = 0
        for p in m["parts"]:
            if p["status"] in ("cancelled", "failed", "queued", "running"):
                p["job"] = _http(self.gpu + "/area", dict(m["payload"], aoi=self._feature(p["ask"])))["id"]
                p.update(status="queued", progress=0.0, tries=1)
                p.pop("why", None)
                again += 1
        if not again and m["status"] == "done":
            return {"id": pid, "status": "done"}
        m["status"], m["message"] = "running", None
        m.pop("stats", None)
        out = self._dir(pid) / "results.gpkg"
        if out.exists():
            out.unlink()
        for f in ("classes.tif",):
            q = self._dir(pid) / f
            if q.exists():
                q.unlink()
        self.tile_cache.clear()
        with self.lock:
            self._save(m)
        return {"id": pid, "status": "queued", "pieces_resumed": again}

    def cancel(self, pid):
        m = self.get(pid)
        if not m:
            return None
        for p in m["parts"]:
            if p["status"] in ("queued", "running"):
                try:
                    _http("%s/area/%s/cancel" % (self.gpu, p["job"]), {}, method="POST", timeout=30)
                except Exception:                             # noqa: BLE001
                    pass
                p["status"] = "cancelled"
        m["status"] = "cancelled"
        m["message"] = "cancelled"
        with self.lock:
            self._save(m)
        return {"id": pid, "status": "cancelled"}

    def remove(self, pid):
        """Delete a split run: every piece on the model server, then us.

        A piece is deleted by the same route the webapp uses for a plain run,
        so there is one definition of what deleting means. A run still going
        is cancelled and refused, as the model server does - the pieces have
        to stop before their directories can go.
        """
        import shutil
        m = self.get(pid)
        if not m:
            return None
        if m.get("status") in ("queued", "running"):
            self.cancel(pid)
            return {"id": pid, "status": "cancelled", "deleted": False,
                    "detail": "that run is still going - it has been "
                              "cancelled, delete it once it has stopped"}
        gone, failed = [], []
        for part in m.get("parts") or []:
            jid = part.get("job")
            if not jid:
                continue
            try:
                _http("%s/area/%s" % (self.gpu, jid), None, method="DELETE", timeout=120)
                gone.append(jid)
            except Exception as e:                            # noqa: BLE001
                failed.append("%s: %s" % (jid, e))
        shutil.rmtree(self._dir(pid), ignore_errors=True)
        with self.lock:
            self.runs.pop(pid, None)
            self.tile_cache = {k: v for k, v in self.tile_cache.items()
                               if not str(k).startswith(pid)}
        return {"id": pid, "deleted": True, "parts_deleted": gone,
                "parts_failed": failed}

    # ── what the panel polls ──────────────────────────────────────
    def status(self, pid):
        m = self.get(pid)
        if not m:
            return None
        n = len(m["parts"])
        fin = sum(1 for p in m["parts"] if p["status"] not in ("queued", "running"))
        prog = sum(1.0 if p["status"] not in ("queued", "running") else p.get("progress", 0.0)
                   for p in m["parts"]) / max(1, n)
        st = m["status"]
        if st == "merging":
            st, prog = "running", min(prog, 0.99)
        elapsed = time.time() - m["created"]
        eta = round(elapsed / prog - elapsed) if st == "running" and 0.06 <= prog < 1 else None
        failed = [p for p in m["parts"] if p["status"] == "failed"]
        msg = m.get("message")
        if m["status"] == "running":
            msg = "%d of %d pieces done" % (fin, n)
        elif m["status"] == "merging":
            msg = "joining %d pieces" % n
        elif m["status"] == "done" and failed:
            msg = "%d of %d pieces failed and are missing: %s" % (len(failed), n, failed[0].get("why", ""))
        stats = dict(m.get("stats") or {})
        if not stats:
            for p in m["parts"]:
                if p.get("stats"):
                    stats = {k: v for k, v in p["stats"].items() if k not in ("features",)}
                    break
        return {"id": pid, "status": "done" if st == "done" else st,
                "progress": round(prog if st != "done" else 1.0, 4),
                "percent": round(100 * (prog if st != "done" else 1.0), 1),
                "elapsed_s": round(elapsed), "eta_s": eta, "message": msg,
                "buildings": (stats.get("features") or {}).get("buildings"),
                "windows": None, "stats": stats or None,
                "imagery_kind": (m.get("imagery") or {}).get("kind"),
                "pieces": n, "heights": {"apply": False, "why": "measured per piece"}}

    def live(self, pid):
        s = self.status(pid) or {}
        return {"id": pid, "status": s.get("status"), "percent": s.get("percent", 0),
                "next": 0, "count": 0, "items": []}

    # ── rejoining ─────────────────────────────────────────────────
    def _merge(self, m):
        import geopandas as gpd
        import pandas as pd
        import pyproj
        import shapely
        from shapely.geometry import box, shape
        from shapely.ops import transform, unary_union
        task = m["task"]
        layers = {}                       # layer -> list of (feature, inner box)
        for p in m["parts"]:
            if p["status"] != "done":
                continue
            try:
                fc = _http("%s/area/%s/result.geojson" % (self.gpu, p["job"]), timeout=600)
            except Exception as e:                            # noqa: BLE001
                p["status"], p["why"] = "failed", "result: %s" % e
                continue
            inner = box(*p["inner"])
            for f in fc.get("features") or []:
                if f.get("geometry"):
                    layers.setdefault((f.get("properties") or {}).get("layer") or "result", []).append((f, inner))
        c = shape(m["aoi"].get("geometry", m["aoi"])).centroid
        to_m = pyproj.Transformer.from_crs(4326, _utm_epsg(c.x, c.y), always_xy=True).transform
        frames = {}
        for layer, rows in layers.items():
            geoms = [shape(f["geometry"]) for f, _ in rows]
            dims = {shapely.get_dimensions(g) for g in geoms}
            surface = (2 in dims) and (task in SURFACE_TASKS or task in MIXED_TASKS)
            lines = dims == {1} and task in MIXED_TASKS
            if surface:
                merged = self._merge_surfaces(rows, geoms, to_m)
                recs = []
                cls = (rows[0][0].get("properties") or {}).get("class")
                for g in merged:
                    a = transform(to_m, g).area
                    recs.append({"layer": layer, "class": cls, "area_m2": round(a, 2),
                                 "area_ha": round(a / 1e4, 4), "geometry": g})
                frames[layer] = gpd.GeoDataFrame(recs, crs=4326)
            elif lines:
                frames[layer] = self._snap_lines(rows, geoms, layer, to_m)
            else:
                keep = []
                for (f, inner), g in zip(rows, geoms):
                    pt = g.representative_point()
                    x0, y0, x1, y1 = inner.bounds
                    if x0 <= pt.x < x1 and y0 <= pt.y < y1:
                        keep.append((g, inner, dict(f.get("properties") or {}, layer=layer, geometry=g)))
                keep = self._dedupe_across_edges(keep)
                if keep:
                    frames[layer] = gpd.GeoDataFrame(keep, crs=4326)
        self._dir(m["id"]).mkdir(parents=True, exist_ok=True)
        out = self._dir(m["id"]) / "results.gpkg"
        tmp = Path(str(out) + ".writing")
        tmp.unlink(missing_ok=True)
        counts = {}
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            for layer, gdf in sorted(frames.items()):
                if not len(gdf):
                    continue
                gdf = gdf[[c for c in gdf.columns if not isinstance(gdf[c].iloc[0], (dict, list))]
                          if len(gdf) else gdf.columns]
                gdf.to_file(tmp, layer=layer, driver="GPKG", mode="a" if tmp.exists() else "w")
                counts[layer] = int(len(gdf))
        if tmp.exists():
            os.replace(tmp, out)
        stats = {}
        for p in m["parts"]:
            if p.get("stats"):
                stats = {k: v for k, v in p["stats"].items() if k != "features"}
                break
        stats.update(features=counts, pieces=len(m["parts"]),
                     pieces_failed=sum(1 for p in m["parts"] if p["status"] == "failed"))
        m["stats"] = stats
        m["status"] = "done"
        m["finished"] = time.time()
        with self.lock:
            self._save(m)
        print("[split] %s joined %d pieces: %s" % (m["id"], len(m["parts"]), counts), flush=True)

    @staticmethod
    def _merge_surfaces(rows, geoms, to_m):
        """Cut each piece's polygons to its square, then dissolve across edges.

        Then a half-metre closing, in metres: where two pieces drew the same
        edge a pixel apart, the join would otherwise keep a hairline notch or
        sliver that a single run over the same ground does not have.
        """
        import pyproj
        import shapely
        from shapely.ops import transform, unary_union
        parts = []
        for (f, inner), g in zip(rows, geoms):
            if shapely.get_dimensions(g) != 2:
                continue
            g = g if g.is_valid else shapely.make_valid(g)
            cut = g.intersection(inner)
            if not cut.is_empty:
                parts.append(cut)
        if not parts:
            return []
        u = unary_union(parts)
        um = transform(to_m, u).buffer(0.5, join_style=2).buffer(-0.5, join_style=2)
        back = pyproj.Transformer.from_crs(
            to_m.__self__.target_crs, 4326, always_xy=True).transform
        u = transform(back, um)
        polys = [q for q in getattr(u, "geoms", [u]) if q.geom_type == "Polygon" and not q.is_empty]
        return polys

    @staticmethod
    def _dedupe_across_edges(items):
        """One object per thing on the ground, across piece edges.

        Kept by centre, an object can still be returned twice when two pieces
        drew slightly different outlines of it whose centres fall on either
        side of an edge. Where two objects from DIFFERENT pieces overlap by
        more than half of the smaller, the larger is kept - the same rule the
        model's own overlap repair uses inside one run.
        """
        import shapely
        from shapely.strtree import STRtree
        if len(items) < 2:
            return [r for _, _, r in items]
        geoms = [g for g, _, _ in items]
        order = sorted(range(len(items)), key=lambda i: -geoms[i].area)
        tree = STRtree(geoms)
        dropped = set()
        for i in order:
            if i in dropped or shapely.get_dimensions(geoms[i]) != 2:
                continue
            for j in tree.query(geoms[i]):
                j = int(j)
                if j == i or j in dropped or items[j][1] is items[i][1]:
                    continue
                gi, gj = geoms[i], geoms[j]
                small = min(gi.area, gj.area)
                if small > 0 and gi.intersection(gj).area > 0.5 * small:
                    dropped.add(j if gj.area <= gi.area else i)
        return [items[k][2] for k in range(len(items)) if k not in dropped]

    @staticmethod
    def _snap_lines(rows, geoms, layer, to_m):
        """Cut lines to their square and snap their ends together across edges."""
        import geopandas as gpd
        import shapely
        from shapely.geometry import MultiPoint
        from shapely.ops import transform
        pieces = []
        for (f, inner), g in zip(rows, geoms):
            cut = g.intersection(inner)
            for q in getattr(cut, "geoms", [cut]):
                if q.geom_type == "LineString" and not q.is_empty and q.length > 0:
                    pieces.append((q, inner, dict(f.get("properties") or {})))
        if not pieces:
            return gpd.GeoDataFrame([], geometry=[], crs=4326)
        tol = SNAP_M / 111320.0
        # Ends that lie on a piece edge, from every piece.
        ends = []
        for q, inner, _ in pieces:
            for pt in (q.coords[0], q.coords[-1]):
                if inner.exterior.distance(shapely.Point(pt)) < tol:
                    ends.append(pt)
        target = MultiPoint(ends) if ends else None
        recs = []
        for q, inner, props in pieces:
            g = shapely.snap(q, target, tol) if target is not None else q
            props = dict(props, layer=layer, geometry=g)
            if props.get("length_m") is not None:
                props["length_m"] = round(transform(to_m, g).length, 2)
            recs.append(props)
        return gpd.GeoDataFrame(recs, crs=4326)

    # ── results ───────────────────────────────────────────────────
    def gpkg(self, pid):
        p = self._dir(pid) / "results.gpkg"
        return p if p.exists() else None

    def geojson(self, pid, layer=None):
        import geopandas as gpd
        import pyogrio
        p = self.gpkg(pid)
        feats = []
        if p is None:
            return {"type": "FeatureCollection", "features": feats}
        for ln in pyogrio.list_layers(p)[:, 0]:
            if layer and ln != layer:
                continue
            g = gpd.read_file(p, layer=ln)
            for f in json.loads(g.to_json())["features"]:
                f["properties"] = dict(f.get("properties") or {}, layer=str(ln))
                feats.append(f)
        return {"type": "FeatureCollection", "features": feats}

    def shapefile_zip(self, pid):
        import zipfile
        import geopandas as gpd
        import pyogrio
        p = self.gpkg(pid)
        if p is None:
            return None
        buf = io.BytesIO()
        with tempfile.TemporaryDirectory() as td, zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for ln in pyogrio.list_layers(p)[:, 0]:
                g = gpd.read_file(p, layer=ln)
                for gt, sub in g.groupby(g.geom_type.str.replace("Multi", "")):
                    stem = "%s_%s" % (re.sub(r"\W+", "_", str(ln)), gt.lower())
                    sub.to_file(os.path.join(td, stem + ".shp"))
            for f in os.listdir(td):
                z.write(os.path.join(td, f), f)
        return buf.getvalue()

    def legend(self, pid):
        """The classes over the whole area: each piece's areas, scaled to its square."""
        m = self.get(pid)
        if not m:
            return None
        from shapely.geometry import box, shape
        sums, meta = {}, {}
        for p in m["parts"]:
            if p["status"] != "done":
                continue
            try:
                d = _http("%s/results/%s/legend" % (self.gpu, p["job"]), timeout=60)
            except Exception:                                 # noqa: BLE001
                continue
            ask = shape(p["ask"])
            share = box(*p["inner"]).intersection(ask).area / max(ask.area, 1e-12)
            for c in d.get("classes") or []:
                name = c.get("name")
                meta.setdefault(name, {k: v for k, v in c.items()
                                       if k not in ("percent", "area_m2", "area_ha", "pixels")})
                s = sums.setdefault(name, {"area_m2": 0.0})
                if c.get("area_m2") is not None:
                    s["area_m2"] += float(c["area_m2"]) * share
            base = {k: v for k, v in d.items() if k != "classes"}
        total = sum(v["area_m2"] for v in sums.values()) or 0.0
        classes = []
        for name, s in sums.items():
            row = dict(meta[name], area_m2=round(s["area_m2"], 1),
                       area_ha=round(s["area_m2"] / 1e4, 3))
            if total:
                row["percent"] = round(100.0 * s["area_m2"] / total, 2)
            classes.append(row)
        out = dict(base) if sums else {}
        out["classes"] = classes
        return out

    def tile(self, pid, z, x, y):
        """One map tile of the class overlay, composed from the pieces."""
        m = self.get(pid)
        if not m:
            return None
        key = (pid, z, x, y)
        if key in self.tile_cache:
            return self.tile_cache[key]
        import numpy as np
        from PIL import Image
        n = 2 ** z

        def lon(px):
            return px / n * 360.0 - 180.0

        def lat(py):
            return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * py / n))))
        tb = (lon(x), lat(y + 1), lon(x + 1), lat(y))
        canvas = None
        for p in m["parts"]:
            if p["status"] != "done":
                continue
            w, s, e, nn = p["inner"]
            if w >= tb[2] or e <= tb[0] or s >= tb[3] or nn <= tb[1]:
                continue
            try:
                raw = _http("%s/results/%s/classes/%d/%d/%d.png" % (self.gpu, p["job"], z, x, y),
                            timeout=60, raw=True)
                if not raw:
                    continue
                im = np.array(Image.open(io.BytesIO(raw)).convert("RGBA"))
            except Exception:                                 # noqa: BLE001
                continue
            size = im.shape[0]
            cols = np.array([lon(x + (i + 0.5) / size) for i in range(size)])
            rows_ = np.array([lat(y + (j + 0.5) / size) for j in range(size)])
            inside = ((cols[None, :] >= w) & (cols[None, :] < e) &
                      (rows_[:, None] >= s) & (rows_[:, None] < nn))
            if canvas is None:
                canvas = np.zeros_like(im)
            sel = inside & (im[..., 3] > 0)
            canvas[sel] = im[sel]
        if canvas is None:
            self.tile_cache[key] = None
            return None
        buf = io.BytesIO()
        Image.fromarray(canvas).save(buf, format="PNG")
        data = buf.getvalue()
        if len(self.tile_cache) > 4000:
            self.tile_cache.clear()
        self.tile_cache[key] = data
        return data

    def classes_tif(self, pid):
        """The class raster for the whole area, each piece cropped to its square."""
        m = self.get(pid)
        if not m:
            return None
        out = self._dir(pid) / "classes.tif"
        if out.exists():
            return out
        import rasterio
        from rasterio.io import MemoryFile
        from rasterio.merge import merge
        from rasterio.warp import transform_bounds
        from rasterio.windows import from_bounds
        mems, srcs = [], []
        try:
            for p in m["parts"]:
                if p["status"] != "done":
                    continue
                try:
                    raw = _http("%s/results/%s/classes.tif" % (self.gpu, p["job"]), timeout=600, raw=True)
                except Exception:                             # noqa: BLE001
                    continue
                mf = MemoryFile(raw)
                mems.append(mf)
                src = mf.open()
                b = transform_bounds(4326, src.crs, *p["inner"])
                win = from_bounds(*b, src.transform).round_offsets().round_lengths()
                arr = src.read(window=win, boundless=True, fill_value=0)
                prof = dict(src.profile, width=arr.shape[2], height=arr.shape[1],
                            transform=src.window_transform(win))
                cm = None
                try:
                    cm = src.colormap(1)
                except Exception:                             # noqa: BLE001
                    pass
                m2 = MemoryFile()
                mems.append(m2)
                with m2.open(**prof) as d:
                    d.write(arr)
                    if cm:
                        d.write_colormap(1, cm)
                srcs.append(m2.open())
            if not srcs:
                return None
            mosaic, tf = merge(srcs, nodata=0)
            prof = dict(srcs[0].profile, width=mosaic.shape[2], height=mosaic.shape[1],
                        transform=tf, compress="deflate", tiled=True)
            tmp = Path(str(out) + ".writing")
            with rasterio.open(tmp, "w", **{k: v for k, v in prof.items() if k != "blockxsize" and k != "blockysize"}) as d:
                d.write(mosaic)
                try:
                    d.write_colormap(1, srcs[0].colormap(1))
                except Exception:                             # noqa: BLE001
                    pass
            os.replace(tmp, out)
            return out
        finally:
            for s in srcs:
                s.close()
            for mf in mems:
                mf.close()

    def job_row(self, pid):
        """What /runs/<id>/publish needs to know about a split run."""
        m = self.get(pid)
        if not m:
            return None
        return {"id": pid, "task": m["task"], "status": "done" if m["status"] == "done" else m["status"],
                "imagery_id": m["payload"].get("imagery_id") or (m.get("imagery") or {}).get("id"),
                "params": m["payload"]}
