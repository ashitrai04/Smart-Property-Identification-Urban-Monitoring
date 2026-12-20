"""Run one model over a whole district, tile by tile, and publish one layer.

The area API takes a drawn polygon, and a district is far too large to be one:
building delineation over Ongole's 235 km2 of drone cover is 64 megapixels per
square kilometre after downsampling, so it has to be cut up. This cuts it up,
queues the tiles one at a time, and merges what comes back into a single
GeoPackage named so the data server files it under the right imagery.

Three things make it safe to leave running for days:

  * It is RESUMABLE. Every tile's outcome is written to a state file as it
    happens, so a crash, a reboot or a cancelled run picks up where it left
    off instead of repeating a day of GPU time.
  * It queues ONE TILE AT A TIME. The GPU is shared with other people; a
    hundred queued jobs would be a denial of service with a friendly name.
  * Tiles are requested with a BUFFER and filtered by centroid, so a building
    on a tile boundary comes back whole and exactly once. Without that, a
    seam every kilometre cuts thousands of footprints in half and reports both
    halves as buildings.

    python run_district.py --imagery img_00a4297fbc --task hisup \
        --server http://127.0.0.1:8800 --out D:/GEO_SERVE/ongole_drone_buildings.gpkg
"""
import argparse
import json
import math
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

# The layer name decides where the data server files the result, so it is not
# a free choice. local-server/server.py matches the name against LAYER_RULES;
# a name it cannot place is reported as "cannot tell which layer this is" and
# the result never appears on the map.
# Land use writes ONE LAYER PER CLASS, not one layer, so it has no single
# entry here - the runner keeps whatever the server named each feature and
# the data server files each by its own rule. Listing it would merge eight
# classes under one name and lose the distinction the product exists for.
LANDCOVER_CLASSES = ("building", "road", "water", "tree",
                     "agriculture", "bareland", "rangeland", "developed")

LAYER_FOR = {
    "hisup": "buildings",
    "roadnet": "roads",
    "openplot": "openareas",
    "water": "waterbodies",
    "landcover": "landcover",
    "buildingchange": "new_buildings",
    "roadchange": "new_roads",
}

# Continuous cover - land use, roads, water - is cut to each tile when the
# output is assembled. These tasks return the whole 40 m border around a tile
# as well as the tile, so keeping a feature whole because its centre is inside
# counted every border strip twice: up to 16 % of the area on a 1 km tile.
# Separate objects (buildings, plots, change findings) are still kept whole by
# their centre, so a building on a seam is not cut in two.
CLIP_TASKS = {"landcover", "roadnet", "water", "waterchange", "vegchange"}

# How far outside its tile a job is asked to look, in metres. A tile boundary
# that cuts a building must not produce two half-buildings, so each tile is
# run slightly large and the overlap is discarded by centroid afterwards.
# 40 m is comfortably more than the longest building in the survey.
BUFFER_M = 40.0


def _get(url, timeout=30):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.load(r)


def _post(url, payload, timeout=60):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def tiles_for(bounds, tile_km, buffer_m=BUFFER_M):
    """Cut a lon/lat box into tiles of about tile_km on a side.

    Returns (inner, outer) pairs: `inner` decides which features to keep,
    `outer` is what the job is asked to read.
    """
    w, s, e, n = bounds
    mid = (s + n) / 2.0
    km_per_deg_lat = 110.574
    km_per_deg_lon = 111.320 * math.cos(math.radians(mid))
    dlat = tile_km / km_per_deg_lat
    dlon = tile_km / km_per_deg_lon
    blat = (buffer_m / 1000.0) / km_per_deg_lat
    blon = (buffer_m / 1000.0) / km_per_deg_lon

    out = []
    ny = max(1, int(math.ceil((n - s) / dlat)))
    nx = max(1, int(math.ceil((e - w) / dlon)))
    for iy in range(ny):
        for ix in range(nx):
            y0 = s + iy * dlat
            y1 = min(n, y0 + dlat)
            x0 = w + ix * dlon
            x1 = min(e, x0 + dlon)
            if x1 <= x0 or y1 <= y0:
                continue
            out.append({
                "id": "r%02dc%02d" % (iy, ix),
                "inner": [x0, y0, x1, y1],
                "outer": [x0 - blon, y0 - blat, x1 + blon, y1 + blat],
            })
    return out


def _poly(b):
    w, s, e, n = b
    return {"type": "Feature", "properties": {},
            "geometry": {"type": "Polygon",
                         "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]}}


def _inside(geom, box):
    """Is this feature's representative point inside the unbuffered tile?

    Centroid, not intersection: a building that straddles the seam belongs to
    exactly one tile, so it is written once and whole.
    """
    w, s, e, n = box
    try:
        from shapely.geometry import shape
        p = shape(geom).representative_point()
        return w <= p.x < e and s <= p.y < n
    except Exception:                                         # noqa: BLE001
        return True


def _one_tile(base, t, args, img, log):
    """Queue one tile on one server, wait for it, and return its features.

    Returns (status, features). status is "done", "empty" or "error".
    """
    payload = {"aoi": _poly(t["outer"]), "task": args.task,
               "imagery_id": args.imagery}
    if args.imagery_b:
        payload["imagery_id_b"] = args.imagery_b
    for kv in args.param or []:
        key, _, val = kv.partition("=")
        try:
            payload[key] = json.loads(val)
        except ValueError:
            payload[key] = val

    try:
        job = _post(base + "/area", payload)
    except urllib.error.HTTPError as e:
        body = ""
        try:
            body = e.read().decode()[:200]
        except Exception:                                     # noqa: BLE001
            pass
        if "does not overlap" in body or "no imagery" in body:
            return "empty", [], None, body
        return "error", [], None, body
    except Exception as e:                                    # noqa: BLE001
        return "error", [], None, str(e)[:200]

    jid = job["id"]
    t0 = time.time()
    status, msg = "queued", ""
    misses = 0
    while status in ("queued", "running"):
        # The deadline is checked FIRST, before anything that can fail.
        #
        # This loop used to `continue` on a network error, which skipped the
        # deadline check sitting after it - so when the server restarted
        # mid-job and the job id stopped existing, the poll span forever with
        # nothing written and nothing printed. A run left overnight would
        # have been sitting on tile one in the morning.
        if time.time() - t0 > args.timeout:
            return "error", [], jid, "gave up after %.0f min" % ((time.time() - t0) / 60)
        time.sleep(args.poll)
        try:
            # /area/{id}, not /jobs/{id}. Both exist on the model server, but
            # the data server proxies only the /area ones - so polling /jobs
            # works on localhost and 404s through the tunnel, which this read
            # as "the job vanished" on the very first tile.
            d = _get(base + "/area/" + jid, timeout=30)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                # The job is gone: the server was restarted under us. Say so
                # and let the tile be retried, rather than waiting out the
                # whole timeout for an answer that will never come.
                return "error", [], jid, "job vanished (server restarted?)"
            misses += 1
            if misses > 20:
                return "error", [], jid, "server unreachable: HTTP %s" % e.code
            continue
        except Exception as e:                                # noqa: BLE001
            misses += 1
            if misses > 20:
                return "error", [], jid, "server unreachable: %s" % str(e)[:80]
            continue
        misses = 0
        status, msg = d["status"], str(d.get("message") or "")

    if status != "done":
        low = msg.lower()
        if "does not overlap" in low or "empty" in low:
            return "empty", [], jid, msg[:200]
        return "error", [], jid, msg[:200]

    try:
        gj = _get("%s/area/%s/result.geojson" % (base, jid), timeout=180)
    except Exception as e:                                    # noqa: BLE001
        return "error", [], jid, "result: %s" % str(e)[:160]

    kept = []
    for f in gj.get("features") or []:
        if not _inside(f.get("geometry"), t["inner"]):
            continue
        # Where this feature came from, so the attribute table can answer it.
        # A district layer merged from hundreds of jobs is unauditable
        # without this, and "which tile drew this" is the first question
        # asked of anything that looks wrong. src_server is here because with
        # two cards running at once, "which card" is the second.
        p = dict(f.get("properties") or {})
        p.update({"src_tile": t["id"], "src_job": jid,
                  "src_imagery": img["name"], "src_task": args.task,
                  "src_server": base, "src_run": time.strftime("%Y-%m-%d")})
        kept.append({"type": "Feature", "geometry": f["geometry"],
                     "properties": p})
    return "done", kept, jid, "%d of %d" % (len(kept), len(gj.get("features") or []))


def run(args):
    servers = [u.rstrip("/") for u in args.server]
    imgs = {i["id"]: i for i in _get(servers[0] + "/area/imagery")["imagery"]}
    if args.imagery not in imgs:
        sys.exit("no imagery %s on %s (have: %s)"
                 % (args.imagery, servers[0], ", ".join(imgs)))
    img = imgs[args.imagery]
    bounds = args.bbox or img.get("bounds")
    if not bounds:
        sys.exit("that imagery reports no bounds; pass --bbox w,s,e,n")

    layer = args.layer or LAYER_FOR.get(args.task)
    if not layer:
        sys.exit("no layer name known for task %s; pass --layer" % args.task)

    todo = tiles_for(bounds, args.tile_km)
    clip = (args.task in CLIP_TASKS) if args.clip == "auto" else args.clip == "yes"
    cells = {t["id"]: t["inner"] for t in todo} if clip else None
    # --within keeps the image's own grid and only narrows which tiles are
    # run. Same tile ids, same state file, same output: tiles already done
    # inside the area count, and the full district can be resumed later from
    # exactly where this left it. A tile belongs to the area when its centre
    # is inside, so a 5 km square is 25 tiles, not the 36 it touches.
    if args.within:
        w0, s0, e0, n0 = args.within
        todo = [t for t in todo
                if w0 <= (t["inner"][0] + t["inner"][2]) / 2 < e0
                and s0 <= (t["inner"][1] + t["inner"][3]) / 2 < n0]
        if not todo:
            sys.exit("--within does not cover any tile of this image")
    state_path = Path(args.state or (str(args.out) + ".state.json"))
    state = {}
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
    done = state.setdefault("tiles", {})
    gj_dir = Path(str(args.out) + ".tiles")
    gj_dir.mkdir(parents=True, exist_ok=True)

    # Which cards those servers are on, so the log says something useful
    # rather than just a port number.
    where = []
    for u in servers:
        dev = "?"
        try:
            g = _get(u + "/api/health", timeout=15).get("gpu") or {}
            # The PHYSICAL card. Under CUDA_VISIBLE_DEVICES every server sees
            # its own card renumbered to 0, so printing torch's index makes
            # two servers on two different cards both read "cuda:0" - which
            # is exactly the thing this line exists to let you check.
            dev = g.get("physical") or g.get("device") or "?"
        except Exception:                                     # noqa: BLE001
            pass
        where.append("%s on %s" % (u, dev))

    # Never overwrite a file this runner did not write.
    #
    # The output name is chosen from the task and the image, and nothing
    # stops it landing on something already in the data folder. It did:
    # ongole_2017_buildings.gpkg held 4,772 footprints in UTM with no
    # provenance columns - somebody's earlier work - and it survived only
    # because this run had not yet produced a feature, since _write skips
    # when there is nothing. The first populated tile would have replaced
    # it with no warning and no copy.
    out_path = Path(args.out)
    if out_path.exists() and not state.get("owns_output"):
        stamp = time.strftime("%Y%m%d-%H%M%S")
        keep = out_path.with_suffix(out_path.suffix + ".before-district-" + stamp)
        out_path.rename(keep)
        print("[district] %s already existed and was not written by this "
              "runner; moved to %s" % (out_path.name, keep.name))
    state["owns_output"] = True
    _save_state(state_path, state)

    pending = [t for t in todo
               if done.get(t["id"], {}).get("status") not in ("done", "empty")]
    print("%s  %s  %s" % (img["name"], args.task, img.get("kind")))
    print("  bounds %s" % (bounds,))
    print("  %d tiles of %.2f km; %d to do, %d already finished"
          % (len(todo), args.tile_km, len(pending), len(todo) - len(pending)))
    print("  layer %r -> %s" % (layer, args.out))
    for w in where:
        print("  server %s" % w)
    if args.dry_run:
        return 0

    lock = threading.Lock()
    counter = {"n": 0, "feats": 0}

    def _save():
        _save_state(state_path, state)

    def worker(base):
        while True:
            with lock:
                if not pending:
                    return
                t = pending.pop(0)
            status, kept, jid, note = _one_tile(base, t, args, img, None)
            cache = gj_dir / ("%s.geojson" % t["id"])
            if status == "done":
                cache.write_text(json.dumps(kept), encoding="utf-8")
            with lock:
                counter["n"] += 1
                if status == "done":
                    counter["feats"] += len(kept)
                    done[t["id"]] = {"status": "done", "job": jid,
                                     "kept": len(kept), "server": base}
                elif status == "empty":
                    done[t["id"]] = {"status": "empty"}
                else:
                    done[t["id"]] = {"status": "error", "why": note, "job": jid}
                _save()
                print("[%d/%d] %-8s %-7s %-24s %s"
                      % (counter["n"], len(todo), t["id"], status,
                         (note or "")[:24], base.rsplit(":", 1)[-1]),
                      flush=True)
                if args.write_every and counter["n"] % args.write_every == 0:
                    _assemble(gj_dir, args.out, layer, cells)

    # One thread per server, one tile in flight each. The model server runs
    # its jobs one at a time, so a second tile sent to the same server only
    # queues behind the first - the parallelism has to come from more
    # servers, which is why this takes a list of them.
    threads = [threading.Thread(target=worker, args=(b,), daemon=True)
               for b in servers]
    t0 = time.time()
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    n = _assemble(gj_dir, args.out, layer, cells)
    ok = sum(1 for v in done.values() if v["status"] == "done")
    err = [k for k, v in done.items() if v["status"] == "error"]
    print("\n%d features from %d tiles in %.1f h -> %s (layer %s)"
          % (n, ok, (time.time() - t0) / 3600, args.out, layer))
    if err:
        print("%d tiles failed: %s" % (len(err), ", ".join(err[:12])))
        print("re-run the same command to retry only those")
    return 1 if err else 0


def _clip(feats, inner):
    """Cut features to one tile, re-measuring what the cut changed."""
    import pyproj
    import shapely
    from shapely.geometry import box, mapping, shape
    from shapely.ops import transform
    cell = box(*inner)
    lon = (inner[0] + inner[2]) / 2.0
    utm = 32600 + int((lon + 180) // 6) + 1 + (0 if inner[1] >= 0 else 100)
    metre = pyproj.Transformer.from_crs(4326, utm, always_xy=True).transform
    out = []
    for f in feats:
        if not f.get("geometry"):
            continue
        g = shape(f["geometry"])
        if cell.contains(g):
            out.append(f)
            continue
        dim = shapely.get_dimensions(g)
        g = cell.intersection(g if g.is_valid else shapely.make_valid(g))
        parts = [q for p in getattr(g, "geoms", [g])
                 for q in getattr(p, "geoms", [p])
                 if not q.is_empty and shapely.get_dimensions(q) == dim]
        if not parts or dim == 0:
            continue
        g = parts[0] if len(parts) == 1 else (
            shapely.MultiPolygon(parts) if dim == 2 else shapely.MultiLineString(parts))
        p = dict(f.get("properties") or {})
        m = transform(metre, g)
        for k in ("area_m2", "area_ha", "length_m"):
            if p.get(k) is not None:
                p[k] = round({"area_m2": m.area, "area_ha": m.area / 1e4,
                              "length_m": m.length}[k], 4 if k == "area_ha" else 2)
        out.append({"type": "Feature", "geometry": mapping(g), "properties": p})
    return out


def _assemble(gj_dir, out, layer, cells=None):
    """Build the output from every cached tile on disk.

    Read back rather than accumulated in memory: with several workers writing
    at once, the file on disk is the only version both of them agree on, and
    it is also what makes the run resumable after a crash.
    """
    feats = []
    for p in sorted(Path(gj_dir).glob("*.geojson")):
        try:
            got = json.loads(p.read_text(encoding="utf-8"))
        except Exception:                                     # noqa: BLE001
            continue
        # Done here rather than when the tile is saved, so the cache keeps
        # what the server returned and tiles saved before this existed are
        # cut the same way.
        if cells and p.stem in cells:
            got = _clip(got, cells[p.stem])
        feats.extend(got)
    _write(feats, out, layer)
    return len(feats)


def _save_state(path, state):
    Path(path).write_text(json.dumps(state), encoding="utf-8")


def _write(feats, out, layer):
    """Write the merged features, split by the layer the server gave them.

    A single-layer task (buildings, roads) puts everything under `layer`.
    Land use returns eight classes and each has to keep its own name, or
    the data server files the lot as one thing and a land-use return stops
    being a land-use return.
    """
    if not feats:
        print("  nothing to write yet")
        return
    import geopandas as gpd
    Path(out).parent.mkdir(parents=True, exist_ok=True)

    groups = {}
    for f in feats:
        name = str((f.get("properties") or {}).get("layer") or "").strip()
        groups.setdefault(name or layer, []).append(f)

    # The server's own layer names whenever it gave them. Renaming a lone
    # group to `layer` filed a change run whose first tiles held only "new"
    # findings under the task's default name, which is a different verdict.
    if len(groups) == 1 and "" in groups:
        groups = {layer: groups[""]}

    # Written to a new file and swapped into place. Writing over the old file
    # layer by layer was wrong: mode="w" replaces only the layer it names,
    # so every OTHER layer survived and mode="a" then appended to it. Each
    # rewrite - every --write-every tiles - added one more copy of every
    # class but the alphabetically first. The tile cache was never affected,
    # so rebuilding from it gives the right file.
    # The temporary name does not end in .gpkg, so the data server, which
    # rescans this folder, never picks up a half-written file.
    import warnings
    out = Path(out)
    tmp = Path(str(out) + ".writing")
    if tmp.exists():
        tmp.unlink()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*extension.*")
        for name, rows in sorted(groups.items()):
            gdf = gpd.GeoDataFrame.from_features(rows, crs=4326)
            gdf.to_file(tmp, layer=name, driver="GPKG",
                        mode="a" if tmp.exists() else "w")
            print("  wrote %d features to %s:%s" % (len(gdf), out, name))
    os.replace(tmp, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", action="append", default=None,
                    help="model server URL; repeat it once per GPU. One tile "
                         "is in flight per server, because each server runs "
                         "its jobs one at a time - so two cards means two "
                         "servers, not two tiles sent to one.")
    ap.add_argument("--imagery", required=True)
    ap.add_argument("--imagery-b", default=None,
                    help="second epoch, for a change task")
    ap.add_argument("--task", required=True)
    ap.add_argument("--out", required=True, help="GeoPackage to write")
    ap.add_argument("--layer", default=None,
                    help="layer name; defaults to the one the data server "
                         "files this task under")
    ap.add_argument("--tile-km", type=float, default=1.0)
    ap.add_argument("--bbox", default=None,
                    help="w,s,e,n instead of the imagery's own bounds")
    ap.add_argument("--within", default=None,
                    help="w,s,e,n: run only the tiles of the image's own grid "
                         "whose centre is inside this box")
    ap.add_argument("--param", action="append", metavar="K=V",
                    help="extra job parameter, repeatable")
    ap.add_argument("--poll", type=float, default=20.0)
    ap.add_argument("--timeout", type=float, default=7200.0,
                    help="seconds before giving up on one tile")
    ap.add_argument("--write-every", type=int, default=10,
                    help="write the GeoPackage every N tiles, so a long run "
                         "has something readable before it finishes")
    ap.add_argument("--state", default=None)
    ap.add_argument("--clip", choices=["auto", "yes", "no"], default="auto",
                    help="cut each tile's features to the tile. auto: for "
                         "land use, roads, water and their change products")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if not a.server:
        a.server = ["http://127.0.0.1:8800"]
    if a.bbox:
        a.bbox = [float(x) for x in a.bbox.split(",")]
    if a.within:
        a.within = [float(x) for x in a.within.split(",")]
    sys.exit(run(a))


if __name__ == "__main__":
    main()
