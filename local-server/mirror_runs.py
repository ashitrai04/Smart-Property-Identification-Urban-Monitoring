"""Keep a copy of every finished model run on this machine.

Reads the shared Recent runs list from the serving host and downloads each
finished run's results - the GeoPackage, the shapefile data model where the
model has one, the class GeoTIFF and its key for raster models - into one
folder per run, with a run.json describing it and an index of all runs.

Safe to run again and again: what is already here is skipped, so it only
fetches new runs. The default folder starts with "_" so the local data
server's scanner ignores it and nothing is listed twice.

    python mirror_runs.py                       # into D:\\GEO_SERVE\\_runs_a100
    python mirror_runs.py --dest E:\\backup      # elsewhere
    python mirror_runs.py --every 30            # keep going, every 30 minutes
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REGISTRY = "https://asashit-smart-property-backend.hf.space/api/gpu-server"
UA = {"User-Agent": "urbanly-mirror/1"}
RASTER = {"landcover", "water", "waterquality", "waterchange", "vegchange", "segment", "fusion", "classchange"}
DATAMODEL = {"hisup", "roadnet", "buildingchange", "floorchange", "parking", "openplot", "roadchange"}


def get(url, timeout=120):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
        return r.read()


def download(url, path, timeout=1800):
    """Stream to a temporary name, then rename - a broken download never looks finished."""
    tmp = path.with_suffix(path.suffix + ".part")
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r, open(tmp, "wb") as f:
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                f.write(b)
    except urllib.error.HTTPError as e:
        tmp.unlink(missing_ok=True)
        return "HTTP %d" % e.code
    except Exception as e:                                       # noqa: BLE001
        tmp.unlink(missing_ok=True)
        return str(e)[:120]
    if tmp.stat().st_size == 0:
        tmp.unlink()
        return "empty"
    os.replace(tmp, path)
    return None


def slug(s):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(s or "")).strip("_")[:60]


def server(host):
    d = json.loads(get(REGISTRY))
    s = (d.get("servers") or {}).get(host) if host else None
    url = (s or {}).get("url") or d.get("url")
    if not url:
        sys.exit("no serving host found in the registry")
    return url.rstrip("/")


def settle(base, r, status):
    """A run's real state, from the run; written back to the shared list when it changed."""
    try:
        d = json.loads(get("%s/area/%s" % (base, r["jobId"]), timeout=60))
    except Exception:                                            # noqa: BLE001
        return r, status
    st = d.get("status")
    if st not in ("done", "failed", "cancelled"):
        return r, status
    feats = (d.get("stats") or {}).get("features")
    n = d.get("buildings")
    if n is None and isinstance(feats, dict):
        n = sum(int(v or 0) for v in feats.values())
    r = dict(r, status=st, **({"count": n} if n is not None else {}))
    if st != "done" and d.get("message"):
        r["why"] = str(d["message"])[:200]
    try:
        req = urllib.request.Request(base + "/runs", data=json.dumps(r).encode(), method="POST",
                                     headers=dict(UA, **{"Content-Type": "application/json"}))
        urllib.request.urlopen(req, timeout=60).read()
    except Exception:                                            # noqa: BLE001
        pass
    return r, st


def mirror(base, dest):
    dest.mkdir(parents=True, exist_ok=True)
    runs = json.loads(get(base + "/runs")).get("runs") or []
    index, got, skipped, failed = [], 0, 0, 0
    for r in runs:
        jid = r.get("jobId")
        if not jid:
            continue
        status = r.get("status") or ("done" if r.get("count") is not None else "running")
        if status in ("queued", "running"):
            # The list is only updated by the browser tab that started a run.
            # A run started anywhere else (a script, another tab since closed)
            # stays "running" there for ever, so ask the run itself - and put
            # the answer back in the shared list for everyone else.
            r, status = settle(base, r, status)
        index.append({**r, "status": status})
        if status != "done":
            continue
        when = time.strftime("%Y%m%d-%H%M", time.localtime((r.get("when") or 0) / 1000))
        folder = dest / ("%s_%s_%s_%s" % (when, slug(r.get("task")), slug(r.get("imageryName")), jid))
        # One folder per run: a run whose image was named after it was first
        # copied keeps its first folder (renamed to carry the image when that
        # is free), rather than being downloaded a second time.
        have = sorted(p for p in dest.glob("*_" + jid) if p.is_dir())
        if have and have[0] != folder and not folder.exists():
            try:
                have[0].rename(folder)
            except OSError:
                folder = have[0]
        folder.mkdir(exist_ok=True)
        (folder / "run.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
        task = r.get("task") or ""
        want = [("results.gpkg", "/results/%s/download" % jid)]
        if task in DATAMODEL:
            want.append(("datamodel_shapefile.zip", "/results/%s/datamodel.zip" % jid))
        if task in RASTER or r.get("kind") == "raster":
            want += [("classes.tif", "/results/%s/classes.tif" % jid), ("legend.json", "/results/%s/legend" % jid)]
        for name, path in want:
            out = folder / name
            if out.exists() and out.stat().st_size > 0:
                skipped += 1
                continue
            why = download(base + path, out)
            if why is None:
                got += 1
                print("  saved %-26s %s" % (name, folder.name), flush=True)
            elif why == "HTTP 404" and (name != "results.gpkg" or task in RASTER):
                pass               # that model has no such export (a raster run has no GeoPackage)
            else:
                failed += 1
                print("  ! %s for %s: %s" % (name, jid, why), flush=True)
    (dest / "runs_index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
    print("%s  %d runs listed, %d files saved, %d already here, %d failed  -> %s"
          % (time.strftime("%H:%M"), len(index), got, skipped, failed, dest), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", default=os.path.join(os.environ.get("GEO_DATA_DIR", r"D:\GEO_SERVE"), "_runs_a100"))
    ap.add_argument("--host", default="tbiaiserver", help="which serving host to copy from")
    ap.add_argument("--url", help="the host's address, instead of looking it up")
    ap.add_argument("--every", type=float, default=0, help="repeat every N minutes")
    a = ap.parse_args()
    while True:
        try:
            mirror(a.url.rstrip("/") if a.url else server(a.host), Path(a.dest))
        except Exception as e:                                   # noqa: BLE001
            print("mirror failed: %s" % e, flush=True)
        if not a.every:
            break
        time.sleep(a.every * 60)


if __name__ == "__main__":
    main()
