#!/usr/bin/env bash
# Land-use classification over the whole of Ongole, every epoch.
#
# Runs on ONE server so the building district run keeps the other card.
# Both products then advance at once instead of queueing behind each other.
#
#     nohup bash gpu-server/run_ongole_landuse.sh > landuse.log 2>&1 &
#
# Land cover is a raster product and writes NO vectors unless asked: the
# default is LANDCOVER_VECTOR = (), which is why a district run of it would
# otherwise collect nothing across 953 tiles and write an empty file. The
# eight classes are requested explicitly, and each keeps its own layer so a
# land-use return stays a land-use return rather than one merged blob.
set -u

LOCK="${TMPDIR:-/tmp}/urbanly-landuse.lock"
if command -v flock > /dev/null 2>&1; then
    exec 9>"$LOCK"
    if ! flock -n 9; then
        echo "[landuse] another run is already going (lock: $LOCK)."
        exit 1
    fi
else
    others=$(ps -eo pid,cmd 2>/dev/null | grep -c "run_ongole_[l]anduse" || true)
    if [ "${others:-0}" -gt 1 ]; then
        echo "[landuse] another run appears to be going already."
        exit 1
    fi
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GS="$ROOT/gpu-server"
PY="$GS/.venv/bin/python"
OUT="${GEO_DATA_DIR:-$ROOT/../GEO_SERVE}"

# 8801 by default, leaving 8800 to the buildings run. Falls back to 8800
# when the second server is not up, rather than refusing to run at all.
SERVER="${LANDUSE_SERVER:-http://127.0.0.1:8801}"
if ! curl -sf -m 5 "$SERVER/api/health" > /dev/null 2>&1; then
    echo "[landuse] $SERVER is not answering; using 8800 instead"
    SERVER="http://127.0.0.1:8800"
fi

CLASSES='["building","road","water","tree","agriculture","bareland","rangeland","developed"]'

echo "[landuse] started $(date)"
echo "[landuse] server $SERVER   -> $OUT"

run_one () {
    echo
    echo "=============================================================="
    echo "[landuse] $2  ($1)   $(date)"
    echo "=============================================================="
    "$PY" "$GS/run_district.py" \
        --server "$SERVER" \
        --imagery "$1" \
        --task landcover \
        --layer landuse \
        --out "$3" \
        --tile-km 1.0 \
        --poll 30 \
        --timeout 10800 \
        --write-every 10 \
        --param "vectorize=$CLASSES" \
        --param "min_area_m2=50"
    echo "[landuse] $2 finished with status $? at $(date)"
}

run_one img_499cb7ed73 "Ongole 2017 satellite" "$OUT/ongole_2017_landuse.gpkg"
run_one img_c37ce2892f "Ongole 2026 satellite" "$OUT/ongole_2026_landuse.gpkg"
run_one img_00a4297fbc "Ongole drone 3 cm"     "$OUT/ongole_drone_landuse.gpkg"

echo
echo "[landuse] ALL DONE $(date)"
