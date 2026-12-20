#!/usr/bin/env bash
# Building delineation over the whole of Ongole, every epoch, on both A100s.
#
# Run it once and leave it. Each image is a separate resumable run with its
# own GeoPackage and state file, so stopping this script, a reboot, or a
# crashed tile costs only the tile that was in flight - re-running the same
# command picks up exactly where it stopped.
#
#     nohup bash gpu-server/run_ongole_district.sh > district.log 2>&1 &
#
# Progress:  tail -f district.log
# Stop:      pkill -f run_district.py
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GS="$ROOT/gpu-server"
PY="$GS/.venv/bin/python"
OUT="${GEO_DATA_DIR:-$ROOT/../GEO_SERVE}"

# Both cards. gpu_fanout prints the ports it started; 8800 is the first
# server and 8801 the second, one per GPU, each pinned explicitly so they
# cannot drift onto the same card.
SERVERS="--server http://127.0.0.1:8800 --server http://127.0.0.1:8801"
if ! curl -sf -m 5 http://127.0.0.1:8801/api/health > /dev/null 2>&1; then
    echo "[district] only one server answering; running on 8800 alone"
    SERVERS="--server http://127.0.0.1:8800"
fi

echo "[district] started $(date)"
echo "[district] writing layers into $OUT"
echo "[district] $SERVERS"

run_one () {
    local id="$1" label="$2" out="$3"
    echo
    echo "=============================================================="
    echo "[district] $label  ($id)  -> $out"
    echo "[district] $(date)"
    echo "=============================================================="
    "$PY" "$GS/run_district.py" \
        $SERVERS \
        --imagery "$id" \
        --task hisup \
        --out "$out" \
        --tile-km 1.0 \
        --poll 30 \
        --timeout 10800 \
        --write-every 10
    echo "[district] $label finished with status $? at $(date)"
}

# Drone first, as asked. It is far the longest - 256 tiles at roughly 88 min
# each on one card - so the satellite epochs follow it rather than competing
# for the same two GPUs.
run_one img_00a4297fbc "Ongole drone survey (3 cm)"      "$OUT/ongole_drone_buildings.gpkg"
run_one img_499cb7ed73 "Ongole 2017 satellite (28 cm)"   "$OUT/ongole_2017_buildings.gpkg"
run_one img_c37ce2892f "Ongole 2026 satellite (30 cm)"   "$OUT/ongole_2026_buildings.gpkg"

echo
echo "[district] ALL DONE $(date)"
