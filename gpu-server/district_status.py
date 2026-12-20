"""How far the district runs have got, read from their own state files.

Each image's run keeps <out>.state.json, written as every tile finishes, so
this is the same record the runner resumes from - not an estimate.

    python gpu-server/district_status.py
"""
import json
import os
import sys
import time
from pathlib import Path

GEO = Path(os.environ.get("GEO_DATA_DIR")
           or "/workspace/proj/users/mokshda_tbi/urbanly/GEO_SERVE")
IMAGES = [("ongole_drone_buildings.gpkg", "Ongole drone 3 cm", 256),
          ("ongole_2017_buildings.gpkg", "Ongole 2017 satellite", 441),
          ("ongole_2026_buildings.gpkg", "Ongole 2026 satellite", 256)]

print("district status  %s" % time.strftime("%Y-%m-%d %H:%M:%S"))
print("data folder: %s\n" % GEO)
for fname, label, planned in IMAGES:
    out = GEO / fname
    state = Path(str(out) + ".state.json")
    tiles = Path(str(out) + ".tiles")
    if not state.exists():
        print("%-26s not started" % label)
        continue
    try:
        rows = (json.loads(state.read_text(encoding="utf-8")).get("tiles") or {})
    except Exception as e:                                    # noqa: BLE001
        print("%-26s state unreadable: %s" % (label, e))
        continue
    done = sum(1 for v in rows.values() if v.get("status") == "done")
    empty = sum(1 for v in rows.values() if v.get("status") == "empty")
    err = sum(1 for v in rows.values() if v.get("status") == "error")
    seen = done + empty + err
    kept = sum(int(v.get("kept") or 0) for v in rows.values())
    secs = [float(v["secs"]) for v in rows.values() if v.get("secs")]
    med = sorted(secs)[len(secs) // 2] if secs else None
    left = max(0, planned - seen)
    # Two tiles run at once when both cards are serving, so the wall-clock
    # remaining is the per-tile time over however many are actually in flight.
    eta = (left * med / 2 / 3600) if med else None
    print("%-26s %4d/%-4d tiles   done %-4d empty %-4d error %-4d"
          % (label, seen, planned, done, empty, err))
    print("%-26s %d features so far%s%s"
          % (" ", kept,
             ("   median %.0f s/tile" % med) if med else "",
             ("   ~%.1f h left" % eta) if eta else ""))
    if out.exists():
        print("%-26s %s  (%.1f MB)" % (" ", out.name, out.stat().st_size / 1e6))
    if err:
        bad = [k for k, v in rows.items() if v.get("status") == "error"][:6]
        why = next((v.get("why") for v in rows.values()
                    if v.get("status") == "error" and v.get("why")), "")
        print("%-26s failed tiles: %s%s" % (" ", ", ".join(bad),
                                            "  e.g. " + str(why)[:60] if why else ""))
    print()
