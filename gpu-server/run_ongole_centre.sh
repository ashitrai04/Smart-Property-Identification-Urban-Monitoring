#!/usr/bin/env bash
# Every model the webapp offers, over the centre 5 km x 5 km of Ongole.
#
#     nohup bash gpu-server/run_ongole_centre.sh > centre.log 2>&1 &
#
# The centre square holds 71 % of the surveyed buildings and is the only 5 km
# square with imagery on all three dates. Water detection, water change and
# water quality use the square just south of it instead: 25 water bodies,
# 109 ha, 59 % of the near-infrared-confirmed water in Ongole, against 12 in
# the centre.
#
# Each run keeps the image's own tile grid (--within), so tiles already done
# count and any run can later be extended to the whole district from the same
# files. Production settings throughout: same detection, same post-processing.
#
# Order is breadth first, so that every model has a result as early as possible:
#   card A: buildings 2017 -> building change 2017-2026 -> buildings 2026
#   card B: every other model on 2017 / the 2017-2026 pair first, then the
#           remaining images and pairs
#   then both cards: buildings on the drone image (the longest single run)
#
# Results go where the map finds them, under the image they belong to. Change
# products and water quality are made in GEO_SERVE/_district_work (the data
# server skips "_" folders) and published by publish_district_change.py, which
# names each verdict so the map files it correctly - see that file.
set -u
LOCK="${TMPDIR:-/tmp}/urbanly-centre.lock"
if command -v flock > /dev/null 2>&1; then
    exec 9>"$LOCK"
    flock -n 9 || { echo "[centre] already running (lock: $LOCK)"; exit 1; }
fi
if ps -eo cmd 2>/dev/null | grep -qE "run_ongole_[d]istrict|run_ongole_[l]anduse|run_ongole_[s]urface"; then
    echo "[centre] another district launcher is still running; stop it first:"
    echo "  pkill -f 'run_ongole_[dls]' ; sleep 1 ; pkill -f 'run_[d]istrict.py'"
    exit 1
fi
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GS="$ROOT/gpu-server"; PY="$GS/.venv/bin/python"
OUT="${GEO_DATA_DIR:-$ROOT/../GEO_SERVE}"
WORK="$OUT/_district_work"; mkdir -p "$WORK"
FAILED="$WORK/failed_runs.txt"; : > "$FAILED"
BOX="${CENTRE_BOX:-80.0126,15.4801,80.0592,15.5253}"
WATER_BOX="${WATER_BOX:-80.0104,15.4527,80.0570,15.4979}"
WQ_DATE="${WQ_DATE:-2026-11-20}"          # clearest recent Sentinel-2 pass, 2.6 % cloud
A="${CARD_A:-http://127.0.0.1:8800}"; B="${CARD_B:-http://127.0.0.1:8801}"
for u in "$A" "$B"; do
    curl -sf -m 10 "$u/api/health" > /dev/null || { echo "[centre] $u is not answering"; exit 1; }
done
CLASSES='["building","road","water","tree","agriculture","bareland","rangeland","developed"]'
S17=img_499cb7ed73; S26=img_c37ce2892f; DRN=img_00a4297fbc
# File-name prefixes that put a result under the right image on the map: the
# year picks 2017 or 2026, "sat_aligned" picks the satellite 2026 over the
# near-infrared one, and "ori" picks the drone ortho, whose name has no year.
H17=ongole_2017; H26=ongole_2026_sat_aligned; HDR=ongole_ori_drone

one () {   # servers task layer out image [--box B] [extra...]; pass 2 retries failures
    local servers="$1" task="$2" layer="$3" out="$4" img="$5"; shift 5
    local box="$BOX"
    if [ "${1:-}" = "--box" ]; then box="$2"; shift 2; fi
    local args=(); for u in $servers; do args+=(--server "$u"); done
    for pass in 1 2; do
        echo; echo "=== [centre] $task $img -> $(basename "$out")  pass $pass  $(date)"
        "$PY" -u "$GS/run_district.py" "${args[@]}" --imagery "$img" --task "$task" \
            --layer "$layer" --out "$out" --within "$box" --tile-km 1.0 --poll 15 \
            --timeout 10800 --write-every 5 "$@" && return 0
    done
    # Both passes failed: say so where it cannot be missed, and carry on with
    # the next model rather than stopping the night's work.
    echo "$(date '+%d %H:%M')  $task $img -> $(basename "$out")" >> "$FAILED"
    echo "!!! [centre] $task $img FAILED twice - listed in $FAILED"
    return 1
}
publish () {   # kind raw prefix
    "$PY" "$GS/publish_district_change.py" "$1" "$2" "$3" "$OUT" || echo "[centre] publish of $2 failed"
}
change () {   # server task kind img-a img-b host-prefix tag [--box B] [extra...]
    local s="$1" task="$2" kind="$3" a="$4" b="$5" host="$6" tag="$7"; shift 7
    local raw="$WORK/${host}_${tag}_${kind}.gpkg"
    one "$s" "$task" "$kind" "$raw" "$a" "$@" --imagery-b "$b"
    publish "$kind" "$raw" "${host}_${tag}"
}
landuse () { one "$B" landcover landuse "$OUT/$1_landuse.gpkg" "$2" \
                 --param "vectorize=$CLASSES" --param "min_area_m2=50"; }
roads ()   { one "$B" roadnet roads "$OUT/$1_roads.gpkg" "$2"; }
plots ()   { one "$B" openplot openareas "$OUT/$1_openplots.gpkg" "$2"; }
water ()   { one "$B" water water "$OUT/$1_water.gpkg" "$2" --box "$WATER_BOX"; }

card_a () {
    one "$A" hisup buildings "$OUT/ongole_2017_buildings.gpkg" $S17
    change "$A" buildingchange buildingchange $S17 $S26 $H26 from2017
    one "$A" hisup buildings "$OUT/${H26}_buildings.gpkg" $S26
}
card_b () {
    # Round 1: every model once - 2017, and the 2017 -> 2026 pair.
    landuse ongole_2017 $S17
    roads ongole_2017 $S17
    plots ongole_2017 $S17
    water ongole_2017 $S17
    change "$B" waterchange waterchange $S17 $S26 $H26 from2017 --box "$WATER_BOX"
    change "$B" roadchange roadchange $S17 $S26 $H26 from2017
    change "$B" vegchange vegchange $S17 $S26 $H26 from2017
    # Floor change reads no imagery: the survey's floors against an elevation
    # survey. The image only gives the tile grid.
    local raw="$WORK/${H26}_survey17_floorchange.gpkg"
    one "$B" floorchange floorchange "$raw" $S26 \
        --param "epoch_a=survey_2017" --param "epoch_b=sat26"
    publish floorchange "$raw" "${H26}_survey17"
    raw="$WORK/${H26}_wq_${WQ_DATE//-/}_waterquality.gpkg"
    one "$B" waterquality waterquality "$raw" $S26 --box "$WATER_BOX" \
        --param "date=$WQ_DATE" --param "window_days=3"
    publish waterquality "$raw" "${H26}_wq_${WQ_DATE//-/}"
    # Round 2: the other two images and the pairs through the drone flight (2022).
    landuse $H26 $S26;  landuse $HDR $DRN
    water $H26 $S26;    water $HDR $DRN
    roads $H26 $S26;    roads $HDR $DRN
    plots $H26 $S26;    plots $HDR $DRN
    change "$B" waterchange waterchange $S17 $DRN $HDR fromy17 --box "$WATER_BOX"
    change "$B" waterchange waterchange $DRN $S26 $H26 fromdrone --box "$WATER_BOX"
    raw="$WORK/${HDR}_survey17_floorchange.gpkg"
    one "$B" floorchange floorchange "$raw" $DRN \
        --param "epoch_a=survey_2017" --param "epoch_b=drone22"
    publish floorchange "$raw" "${HDR}_survey17"
}

echo "[centre] centre $BOX  water $WATER_BOX  card A $A  card B $B  -> $OUT  $(date)"
card_a > >(sed -u 's/^/[A] /') 2>&1 &
PA=$!
card_b > >(sed -u 's/^/[B] /') 2>&1 &
PB=$!
wait $PA $PB
echo; echo "[centre] both cards done $(date); drone buildings on both"
one "$A $B" hisup buildings "$OUT/${HDR}_buildings.gpkg" $DRN
echo "[centre] ALL DONE $(date)"
if [ -s "$FAILED" ]; then
    echo "[centre] $(wc -l < "$FAILED") run(s) did not complete - re-run this script to retry only their missing tiles:"
    cat "$FAILED"
else
    echo "[centre] every run completed"
fi
