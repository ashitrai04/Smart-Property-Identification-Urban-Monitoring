#!/usr/bin/env bash
# Every model over the centre 5 km x 5 km of Ongole, on all three images.
#
#     nohup bash gpu-server/run_ongole_centre.sh > centre.log 2>&1 &
#
# The centre square holds 71 % of the surveyed buildings and is the only 5 km
# square with imagery on all three dates. Each run keeps the image's own tile
# grid and output file (--within), so tiles already finished there count and
# the full district can be resumed later from the same files.
#
#   card 8800: buildings 2017 satellite, then 2026 satellite
#   card 8801: land use - 2017, 2026, drone
#              water and water change, in the WATER square (below)
#              roads, open plots - 2017, 2026, drone
#   then both cards together: buildings on the drone image
#
# Water uses its own 5 km square: the centre is city and holds 12 water
# bodies, while the square just south of it holds 25 - 109 ha, 59 % of all the
# near-infrared-confirmed water in Ongole.
#
# Every setting is the production one: same detection, same post-processing.
set -u
LOCK="${TMPDIR:-/tmp}/urbanly-centre.lock"
if command -v flock > /dev/null 2>&1; then
    exec 9>"$LOCK"
    flock -n 9 || { echo "[centre] already running (lock: $LOCK)"; exit 1; }
fi
if ps -eo cmd | grep -qE "run_ongole_[d]istrict|run_ongole_[l]anduse|run_ongole_[s]urface"; then
    echo "[centre] another district launcher is still running; stop it first:"
    echo "  pkill -f 'run_ongole_[dls]' ; sleep 1 ; pkill -f 'run_[d]istrict.py'"
    exit 1
fi
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GS="$ROOT/gpu-server"; PY="$GS/.venv/bin/python"
OUT="${GEO_DATA_DIR:-$ROOT/../GEO_SERVE}"
BOX="${CENTRE_BOX:-80.0126,15.4801,80.0592,15.5253}"
WATER_BOX="${WATER_BOX:-80.0104,15.4527,80.0570,15.4979}"
A="${CARD_A:-http://127.0.0.1:8800}"; B="${CARD_B:-http://127.0.0.1:8801}"
for u in "$A" "$B"; do
    curl -sf -m 10 "$u/api/health" > /dev/null || { echo "[centre] $u is not answering"; exit 1; }
done
CLASSES='["building","road","water","tree","agriculture","bareland","rangeland","developed"]'
S17=img_499cb7ed73; S26=img_c37ce2892f; DRN=img_00a4297fbc

one () {   # servers task layer out image [extra...] - twice; pass 2 retries failures
    local servers="$1" task="$2" layer="$3" out="$4" img="$5"; shift 5
    local box="$BOX"
    if [ "${1:-}" = "--box" ]; then box="$2"; shift 2; fi
    local args=(); for u in $servers; do args+=(--server "$u"); done
    for pass in 1 2; do
        echo; echo "=== [centre] $task $img -> $(basename "$out")  pass $pass  $(date)"
        "$PY" "$GS/run_district.py" "${args[@]}" --imagery "$img" --task "$task" \
            --layer "$layer" --out "$out" --within "$box" --tile-km 1.0 --poll 15 \
            --timeout 10800 --write-every 5 "$@" && break
    done
}

buildings_sat () {
    one "$A" hisup buildings "$OUT/ongole_2017_buildings.gpkg" $S17
    one "$A" hisup buildings "$OUT/ongole_2026_buildings.gpkg" $S26
}
surface () {
    for y in "2017 $S17" "2026 $S26" "drone $DRN"; do set -- $y
        one "$B" landcover landuse "$OUT/ongole_$1_landuse.gpkg" "$2" \
            --param "vectorize=$CLASSES" --param "min_area_m2=50"
    done
    for y in "2017 $S17" "2026 $S26" "drone $DRN"; do set -- $y
        one "$B" water water "$OUT/ongole_$1_water.gpkg" "$2" --box "$WATER_BOX"
    done
    # Earlier date first. 2017 -> 2026 is the main comparison; the drone
    # flight (2022) splits it into two halves.
    for p in "2017 $S17 2026 $S26" "2017 $S17 drone $DRN" "drone $DRN 2026 $S26"; do set -- $p
        one "$B" waterchange waterchange "$OUT/ongole_$1_to_$3_waterchange.gpkg" "$2" \
            --box "$WATER_BOX" --imagery-b "$4"
    done
    for y in "2017 $S17" "2026 $S26" "drone $DRN"; do set -- $y
        one "$B" roadnet roads "$OUT/ongole_$1_roads.gpkg" "$2"
    done
    for y in "2017 $S17" "2026 $S26" "drone $DRN"; do set -- $y
        one "$B" openplot openareas "$OUT/ongole_$1_openplots.gpkg" "$2"
    done
}

echo "[centre] box $BOX   card A $A   card B $B   -> $OUT   $(date)"
buildings_sat > >(sed -u 's/^/[A] /') 2>&1 &
PA=$!
surface > >(sed -u 's/^/[B] /') 2>&1 &
PB=$!
wait $PA $PB
echo; echo "[centre] satellite buildings and all surface layers done $(date); drone buildings on both cards"
one "$A $B" hisup buildings "$OUT/ongole_drone_buildings.gpkg" $DRN
echo "[centre] ALL DONE $(date)"
