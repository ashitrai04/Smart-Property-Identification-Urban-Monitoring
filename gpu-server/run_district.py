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
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

# The layer name decides where the data server files the result, so it is not
# a free choice. local-server/server.py matches the name against LAYER_RULES;
# a name it cannot place is reported as "cannot tell which layer this is" and
# the result never appears on the map.
LAYER_FOR = {
    "hisup": "buildings",
    "roadnet": "roads",
    "openplot": "openareas",
    "water": "waterbodies",
    "landcover": "landcover",
    "buildingchange": "new_buildings",
    "roadchange": "new_roads",
}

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


def run(args):
    base = args.server.rstrip("/")
    imgs = {i["id"]: i for i in _get(base + "/area/imagery")["imagery"]}
    if args.imagery not in imgs:
        sys.exit("no imagery %s on %s (have: %s)"
                 % (args.imagery, base, ", ".join(imgs)))
    img = imgs[args.imagery]
    bounds = args.bbox or img.get("bounds")
    if not bounds:
        sys.exit("that imagery reports no bounds; pass --bbox w,s,e,n")

    layer = args.layer or LAYER_FOR.get(args.task)
    if not layer:
        sys.exit("no layer name known for task %s; pass --layer" % args.task)

    todo = tiles_for(bounds, args.tile_km)
    state_path = Path(args.state or (str(args.out) + ".state.json"))
    state = {}
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
    done = state.setdefault("tiles", {})

    print("%s  %s  %s" % (img["name"], args.task, img.get("kind")))
    print("  bounds %s" % (bounds,))
    print("  %d tiles of %.2f km, %d already done"
          % (len(todo), args.tile_km,
             sum(1 for t in todo if done.get(t["id"], {}).get("status") == "done")))
    print("  layer %r -> %s" % (layer, args.out))
    if args.dry_run:
        return 0

    feats = []
    gj_dir = Path(str(args.out) + ".tiles")
    gj_dir.mkdir(parents=True, exist_ok=True)

    for k, t in enumerate(todo, 1):
        rec = done.get(t["id"]) or {}
        cache = gj_dir / ("%s.geojson" % t["id"])
        if rec.get("status") == "done" and cache.exists():
            feats.extend(json.loads(cache.read_text(encoding="utf-8")))
            print("[%d/%d] %s cached (%d)" % (k, len(todo), t["id"], rec.get("kept", 0)))
            continue
        if rec.get("status") == "empty":
            print("[%d/%d] %s no imagery" % (k, len(todo), t["id"]))
            continue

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
            except Exception:                                 # noqa: BLE001
                pass
            if "does not overlap" in body or "no imagery" in body:
                done[t["id"]] = {"status": "empty"}
                state_path.write_text(json.dumps(state), encoding="utf-8")
                print("[%d/%d] %s no imagery" % (k, len(todo), t["id"]))
                continue
            print("[%d/%d] %s REFUSED %s %s" % (k, len(todo), t["id"], e.code, body))
            done[t["id"]] = {"status": "error", "why": body}
            state_path.write_text(json.dumps(state), encoding="utf-8")
            continue

        jid = job["id"]
        t0 = time.time()
        status, msg = "queued", ""
        while status in ("queued", "running"):
            time.sleep(args.poll)
            try:
                d = _get(base + "/jobs/" + jid, timeout=30)
            except Exception as e:                            # noqa: BLE001
                print("    (%s)" % e)
                continue
            status, msg = d["status"], str(d.get("message") or "")
            if time.time() - t0 > args.timeout:
                print("    timed out after %.0f min; moving on"
                      % ((time.time() - t0) / 60))
                break

        if status != "done":
            low = msg.lower()
            if "does not overlap" in low or "empty" in low:
                done[t["id"]] = {"status": "empty"}
            else:
                done[t["id"]] = {"status": "error", "why": msg[:200], "job": jid}
            state_path.write_text(json.dumps(state), encoding="utf-8")
            print("[%d/%d] %s %s %s" % (k, len(todo), t["id"], status, msg[:70]))
            continue

        try:
            gj = _get("%s/area/%s/result.geojson" % (base, jid), timeout=180)
        except Exception as e:                                # noqa: BLE001
            done[t["id"]] = {"status": "error", "why": "result: %s" % e, "job": jid}
            state_path.write_text(json.dumps(state), encoding="utf-8")
            print("[%d/%d] %s result unreadable: %s" % (k, len(todo), t["id"], e))
            continue

        got = gj.get("features") or []
        kept = []
        for f in got:
            if not _inside(f.get("geometry"), t["inner"]):
                continue
            # Where this feature came from, so the attribute table can answer
            # it. A district layer merged from 240 jobs is unauditable without
            # this, and "which tile drew this" is the first question asked of
            # anything that looks wrong.
            p = dict(f.get("properties") or {})
            p.update({"src_tile": t["id"], "src_job": jid,
                      "src_imagery": img["name"], "src_task": args.task,
                      "src_run": time.strftime("%Y-%m-%d")})
            kept.append({"type": "Feature", "geometry": f["geometry"],
                         "properties": p})
        cache.write_text(json.dumps(kept), encoding="utf-8")
        feats.extend(kept)
        done[t["id"]] = {"status": "done", "job": jid,
                         "got": len(got), "kept": len(kept),
                         "secs": round(time.time() - t0, 1)}
        state_path.write_text(json.dumps(state), encoding="utf-8")
        print("[%d/%d] %s %d kept of %d  %.0fs  (running total %d)"
              % (k, len(todo), t["id"], len(kept), len(got),
                 time.time() - t0, len(feats)))

        if args.write_every and k % args.write_every == 0:
            _write(feats, args.out, layer)

    _write(feats, args.out, layer)
    ok = sum(1 for v in done.values() if v["status"] == "done")
    err = [k for k, v in done.items() if v["status"] == "error"]
    print("\n%d features from %d tiles -> %s (layer %s)"
          % (len(feats), ok, args.out, layer))
    if err:
        print("%d tiles failed: %s" % (len(err), ", ".join(err[:12])))
        print("re-run the same command to retry only those")
    return 1 if err else 0


def _write(feats, out, layer):
    if not feats:
        print("  nothing to write yet")
        return
    import geopandas as gpd
    gdf = gpd.GeoDataFrame.from_features(feats, crs=4326)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(out, layer=layer, driver="GPKG")
    print("  wrote %d features to %s:%s" % (len(gdf), out, layer))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", default="http://127.0.0.1:8800")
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
    ap.add_argument("--param", action="append", metavar="K=V",
                    help="extra job parameter, repeatable")
    ap.add_argument("--poll", type=float, default=20.0)
    ap.add_argument("--timeout", type=float, default=7200.0,
                    help="seconds before giving up on one tile")
    ap.add_argument("--write-every", type=int, default=10,
                    help="write the GeoPackage every N tiles, so a long run "
                         "has something readable before it finishes")
    ap.add_argument("--state", default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.bbox:
        a.bbox = [float(x) for x in a.bbox.split(",")]
    sys.exit(run(a))


if __name__ == "__main__":
    main()
