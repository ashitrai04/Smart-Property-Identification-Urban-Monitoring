#!/usr/bin/env bash
# Land use, then roads, then open plots, over all three Ongole images, on ONE
# model server - so the building district run keeps the other card.
#
#     SURFACE_SERVER=http://127.0.0.1:8801 nohup bash gpu-server/run_ongole_surface.sh > surface.log 2>&1 &
#
# Resumable like the building run: stop it at any point and start it again.
# Each image is run twice; the second pass only retries tiles that failed,
# which is what a server restart in the middle of a tile leaves behind.
set -u
LOCK="${TMPDIR:-/tmp}/urbanly-surface.lock"
if command -v flock > /dev/null 2>&1; then
    exec 9>"$LOCK"
    flock -n 9 || { echo "[surface] already running (lock: $LOCK)"; exit 1; }
fi
# The previous land-use launcher writes the same files. Two runners on one
# state file duplicate tiles, so refuse while it is alive.
if ps -eo cmd | grep -q "run_ongole_[l]anduse"; then
    echo "[surface] run_ongole_landuse.sh is still running; stop it first:"
    echo "  pkill -f 'run_ongole_[l]anduse' ; pkill -f 'task landcove[r]'"
    exit 1
fi
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GS="$ROOT/gpu-server"; PY="$GS/.venv/bin/python"
OUT="${GEO_DATA_DIR:-$ROOT/../GEO_SERVE}"
SERVER="${SURFACE_SERVER:-http://127.0.0.1:8801}"
ORDER="${SURFACE_TASKS:-landuse roads openplots}"
curl -sf -m 5 "$SERVER/api/health" > /dev/null || { echo "[surface] $SERVER is not answering"; exit 1; }
CLASSES='["building","road","water","tree","agriculture","bareland","rangeland","developed"]'

one () {   # task layer out-suffix image-id label [extra args...]
    local task="$1" layer="$2" suffix="$3" id="$4" label="$5"; shift 5
    for pass in 1 2; do
        echo; echo "=== [surface] $label $task (pass $pass)  $(date)"
        "$PY" "$GS/run_district.py" --server "$SERVER" --imagery "$id" \
            --task "$task" --layer "$layer" --out "$OUT/ongole_${label}_${suffix}.gpkg" \
            --tile-km 1.0 --poll 15 --timeout 10800 --write-every 10 "$@" && break
    done
}
echo "[surface] server $SERVER  order: $ORDER  -> $OUT"
for t in $ORDER; do
  for img in "img_499cb7ed73 2017" "img_c37ce2892f 2026" "img_00a4297fbc drone"; do
    set -- $img
    case "$t" in
      landuse)   one landcover landuse   landuse   "$1" "$2" --param "vectorize=$CLASSES" --param "min_area_m2=50" ;;
      roads)     one roadnet   roads     roads     "$1" "$2" ;;
      openplots) one openplot  openareas openplots "$1" "$2" ;;
    esac
  done
done
echo "[surface] ALL DONE $(date)"
