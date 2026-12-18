"""Configure a freshly-seeded Linux node, then start its servers.

    python3 seed_node.py --base /workspace/.../urbanly            configure
    python3 seed_node.py --base ... --start                       and start

Run after pull_node.py has brought the weights, elevation rasters and COGs
across. It writes the three machine-specific things a node needs and that no
transfer carries, because each of them names paths:

  * gpu-server/data/catalog.sqlite - the imagery catalogue. Its rows hold
    absolute paths to the COGs, so the laptop's copy is useless here; the
    rows are rebuilt from node_imagery.json against this machine's layout.
  * height-server/epochs.json      - the elevation surveys, same reason.
  * gpu-server/config.env          - created from the example if absent.

Starting is deliberately WITHOUT publishing to the shared registry. The
moment a node publishes, the deployed webapp routes every job to whichever
host has the lowest priority number, and this one is 60 against the laptops'
94 and 96 - so it would take over the instant it came up, before anyone had
checked that it returns the same answers. Publishing is a separate, later
decision: run local-server/run.py by hand when that check has passed.
"""
import argparse
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

IMAGERY_COLS = ("id", "name", "kind", "district", "captured", "source_path",
                "cog_path", "status", "error", "bounds", "crs", "gsd_m",
                "width", "height", "bands", "source_bytes", "cog_bytes",
                "created")

EPOCHS = [
    {"key": "sat17", "year": 2017, "platform": "satellite", "kind": "ndsm",
     "ndsm": "ongole_2017_ndsm_03m.tif", "quantised_step_m": 3.4,
     "report_as": "floors", "default": False,
     "label": "2017 satellite nDSM",
     "note": "NOT a measured surface: the raster holds only twelve distinct "
             "values, all multiples of 3.4 m, so it was synthesised from a "
             "storey count rather than derived from stereo. Good to one "
             "storey, meaningless below that."},
    {"key": "drone22", "year": 2022, "platform": "drone", "kind": "dsm_dtm",
     "dsm": "ongole_dsm_3m.tif", "dtm": "ongole_dtm_3m.tif",
     "report_as": "metres", "default": True,
     "label": "2022 drone survey",
     "note": "The surveyed pair. The reference epoch."},
    {"key": "sat26", "year": 2026, "platform": "satellite", "kind": "ndsm",
     "ndsm": "ongole_2026_ndsm_03m.tif", "report_as": "floors",
     "default": False, "label": "2026 satellite nDSM",
     "note": "A continuous stereo-satellite surface normalised to height "
             "above ground. Reported as floors because it has no separate "
             "ground model to check its metres against, and part of it "
             "carries the 2017 layer's synthesised values."},
]


def canonical_schema(proj):
    """The model server's own CREATE TABLE text, read from db.py.

    Not a second copy kept here: a catalogue built to a schema of this
    file's own invention is a catalogue the server cannot use.
    """
    try:
        src = open(os.path.join(proj, "gpu-server", "app", "db.py"),
                   encoding="utf-8").read()
    except OSError:
        return None
    m = re.search(r'SCHEMA = """(.*?)"""', src, re.S)
    return m.group(1) if m else None


def seed_catalog(proj, cogs_dir):
    db = os.path.join(proj, "gpu-server", "data", "catalog.sqlite")
    os.makedirs(os.path.dirname(db), exist_ok=True)
    spec = json.load(open(os.path.join(HERE, "node_imagery.json"), encoding="utf-8"))
    con = sqlite3.connect(db)
    schema = canonical_schema(proj)
    if schema:
        con.executescript(schema)
    else:
        print("   ! could not read db.py's schema - falling back to TEXT columns")
        con.execute("CREATE TABLE IF NOT EXISTS imagery (%s)"
                    % ", ".join("%s TEXT" % c for c in IMAGERY_COLS))

    # Repair a catalogue made by the old version of this function, which
    # declared every column TEXT and gave `imagery` no primary key. SQLite
    # rejects a foreign key whose parent column is not uniquely indexed, so
    # `jobs.imagery_id REFERENCES imagery(id)` raised "foreign key mismatch"
    # on EVERY job insert - the server answered 500 to every run while
    # serving its imagery list quite happily. Without the key, INSERT OR
    # REPLACE also had nothing to replace, so each run of this script added
    # another copy of every raster.
    info = list(con.execute("PRAGMA table_info(imagery)"))
    if schema and info and not any(r[1] == "id" and r[5] for r in info):
        n = con.execute("SELECT COUNT(*) FROM imagery").fetchone()[0]
        print("   rebuilding the imagery table (id was not a primary key, "
              "%d row(s) discarded and re-registered below)" % n)
        con.execute("DROP TABLE imagery")
        con.executescript(schema)

    cols = {r[1] for r in con.execute("PRAGMA table_info(imagery)")}
    placed, missing = 0, []
    for row in spec:
        cog = os.path.join(cogs_dir, row["cog_file"])
        if not os.path.isfile(cog):
            missing.append(row["cog_file"])
            continue
        rec = {k: v for k, v in row.items() if k in cols and k != "cog_file"}
        rec["cog_path"] = cog
        rec["source_path"] = cog
        rec["status"] = "ready"
        rec["cog_bytes"] = os.path.getsize(cog)
        # The real schema declares `created` NOT NULL. The old all-TEXT
        # table declared nothing, so this was never needed and never set.
        rec.setdefault("created", time.time())
        keys = [k for k in rec if k in cols]
        con.execute("INSERT OR REPLACE INTO imagery (%s) VALUES (%s)"
                    % (", ".join(keys), ", ".join("?" * len(keys))),
                    [rec[k] for k in keys])
        placed += 1
    con.commit()
    con.close()
    return placed, missing


def link_for_serving(cogs_dir, geo_dir, spec):
    """Give the data server the same filenames the laptop serves.

    One raster, two catalogues. Detection opens
    gpu-server/data/cogs/img_<id>.tif; the map's layer list is built from the
    names under GEO_SERVE. On the laptop those are two hardlinks to one set of
    bytes - `Ongole_ORI_V3_jpeg92.tif` and `img_00a4297fbc.tif` are the same
    45 GB file.

    The transfer carries the COG only, because sending the mosaic twice would
    be 45 GB of identical bytes, so a node that copied nothing else ends up
    able to RUN on the drone survey while the drone layer is missing from the
    map - which is exactly how it looked: four layers where the laptop has
    five. Linked, not copied: a copy would cost the 45 GB this avoided.
    """
    made = []
    if not os.path.isdir(geo_dir):
        os.makedirs(geo_dir, exist_ok=True)
    for row in spec:
        name = row.get("serve_as")
        if not name:
            continue
        dest = os.path.join(geo_dir, name)
        src = os.path.join(cogs_dir, row["cog_file"])
        if os.path.exists(dest) or not os.path.isfile(src):
            continue
        try:
            os.link(src, dest)                       # same bytes, no copy
            made.append(name)
        except OSError:
            try:
                os.symlink(src, dest)                # different filesystem
                made.append(name + " (symlink)")
            except OSError as e:
                print("   ! could not link %s: %s" % (name, e))
    return made


def seed_epochs(proj, dsm_dir):
    out, ready = [], 0
    for e in EPOCHS:
        e = dict(e)
        ok = True
        for key in ("ndsm", "dsm", "dtm"):
            if key in e:
                p = os.path.join(dsm_dir, e[key])
                e[key] = p
                ok = ok and os.path.isfile(p)
        if ok:
            ready += 1
        out.append(e)
    path = os.path.join(proj, "height-server", "epochs.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump({"epochs": out}, open(path, "w", encoding="utf-8"), indent=1)
    return ready, path


def pick_gpu():
    """The emptiest card, as an index. Other people's jobs share this box.

    Never 'whichever CUDA picks': cuda:0 here was carrying 30 GB of somebody
    else's work while cuda:1 sat nearly empty.
    """
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout
        best = max((int(l.split(",")[1]), int(l.split(",")[0]))
                   for l in out.strip().splitlines() if "," in l)
        return str(best[1]), best[0]
    except Exception:
        return "0", 0


def start(proj, base, gpu):
    py = os.path.join(proj, "gpu-server", ".venv", "bin", "python")
    if not os.path.isfile(py):
        print("  ! no venv at %s - run the environment cell first" % py)
        return False
    logs = os.path.join(base, "logs")
    os.makedirs(logs, exist_ok=True)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = gpu
    env["GEO_DATA_DIR"] = os.path.join(base, "GEO_SERVE")
    env["HEIGHT_SERVER"] = "http://127.0.0.1:8900"
    # These servers are started from a notebook cell, so without this they
    # inherit the kernel's MPLBACKEND=module://matplotlib_inline.backend_inline.
    # That backend resolves only inside IPython, and the building-change task
    # imports matplotlib - so every change run on this node failed instantly,
    # with a message about valid backend values that says nothing about why a
    # job would not start. Nothing here draws to a screen.
    env["MPLBACKEND"] = "Agg"

    started = []
    for name, cwd, args, port in (
            ("height", os.path.join(proj, "height-server"),
             [py, "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0",
              "--port", "8900"], 8900),
            # NOT `app.main:app`. That puts gpu-server/ on sys.path and
            # makes `app` a package, so main.py's `import config` - a sibling
            # module inside app/ - raises ModuleNotFoundError and the server
            # never binds. `--app-dir app` puts app/ itself on the path, which
            # is how the laptop has always started it; the two now match
            # character for character, which is the point of this node.
            ("model", os.path.join(proj, "gpu-server"),
             [py, "-m", "uvicorn", "main:app", "--app-dir", "app",
              "--host", "0.0.0.0", "--port", "8800"], 8800)):
        if not os.path.isdir(cwd):
            print("  ! %s: no %s" % (name, cwd))
            continue
        log = open(os.path.join(logs, name + ".log"), "ab", buffering=0)
        subprocess.Popen(args, cwd=cwd, env=env, stdout=log, stderr=log,
                         start_new_session=True)
        started.append((name, port))
    time.sleep(25)
    import urllib.request
    for name, port in started:
        try:
            urllib.request.urlopen("http://127.0.0.1:%d/api/health" % port, timeout=20)
            print("  %-7s up on :%d" % (name, port))
        except Exception:
            try:
                urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=20)
                print("  %-7s up on :%d" % (name, port))
            except Exception as e:
                print("  %-7s NOT answering on :%d (%s) - see %s/%s.log"
                      % (name, port, str(e)[:40], logs, name))
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="/workspace/proj/users/mokshda_tbi/urbanly")
    ap.add_argument("--start", action="store_true")
    a = ap.parse_args()
    proj = os.path.join(a.base, "Smart-Property-Identification-Urban-Monitoring")
    cogs = os.path.join(proj, "gpu-server", "data", "cogs")
    dsm = os.path.join(a.base, "DSM", "elevation")

    print("== imagery catalogue")
    placed, missing = seed_catalog(proj, cogs)
    print("   registered %d COG(s) from %s" % (placed, cogs))
    for m in missing:
        print("   ! not here yet: %s" % m)

    links = link_for_serving(cogs, os.path.join(a.base, "GEO_SERVE"),
                             json.load(open(os.path.join(HERE, "node_imagery.json"),
                                            encoding="utf-8")))
    if links:
        print("   linked into GEO_SERVE so the map lists them: %s"
              % ", ".join(links))

    print("== elevation")
    ready, path = seed_epochs(proj, dsm)
    print("   %d of %d surveys complete -> %s" % (ready, len(EPOCHS), path))

    print("== config.env")
    cfg = os.path.join(proj, "gpu-server", "config.env")
    ex = cfg + ".example"
    if not os.path.isfile(cfg) and os.path.isfile(ex):
        shutil.copy(ex, cfg)
        print("   created from the example")
    else:
        print("   %s" % ("already there" if os.path.isfile(cfg) else "no example to copy"))

    gpu, free = pick_gpu()
    print("== GPU: using cuda:%s (%d MiB free - the emptiest card)" % (gpu, free))

    if a.start:
        print("== starting servers (NOT publishing to the registry)")
        start(proj, a.base, gpu)
        print("\nThe node is up locally but is not advertising itself. It will\n"
              "not take work from the laptops until someone runs\n"
              "  local-server/run.py\nwhich is the step that publishes it.")
    else:
        print("\nConfigured. Add --start to launch the servers.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
