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
# Stop:      pkill -f 'run_ongole_[d]istrict' ; pkill -f 'run_[d]istrict.py'
#
# Both, and in that order. run_district.py is a CHILD of this script, so
# killing it alone just lets this one move on to the next image - which is
# how a "stop" turned into a second run of a different epoch. The bracket
# keeps the pattern from matching the pkill command line itself, which is
# how a "stop" once killed its own shell before the git pull beside it ran.
set -u

# Refuse to start when another copy is already going.
#
# Two runners share one GeoPackage and one state file: they duplicate every
# tile, overwrite each other's progress, and queue two jobs where one was
# wanted. That happened for real - three runners ended up live at once after
# a restart, filling the queue with work for images nobody was collecting -
# and it is not something a double-click should be able to do.
#
# flock, not a pid file: a pid file left behind by a killed process blocks
# every later run until somebody deletes it, and the lock is released by the
# kernel when this shell dies however it dies.
# flock is standard on Linux and absent from Git Bash on Windows. Checked
# rather than assumed, because `! flock -n 9` is TRUE when the command does
# not exist - so an unguarded version refuses to start on every host that
# lacks it, including the first copy. Tested, and it did exactly that.
LOCK="${TMPDIR:-/tmp}/urbanly-district.lock"
if command -v flock > /dev/null 2>&1; then
    exec 9>"$LOCK"
    if ! flock -n 9; then
        echo "[district] another run is already going (lock: $LOCK)."
        echo "[district] watch it:  tail -f district.log"
        echo "[district] stop it:   pkill -f 'run_ongole_[d]istrict' ; pkill -f 'run_[d]istrict.py'"
        exit 1
    fi
else
    # No lock available. Fall back to asking the process table, which is
    # weaker - two copies started in the same second can both pass - but is
    # far better than nothing and cannot refuse a legitimate first run.
    others=$(ps -eo pid,cmd 2>/dev/null | grep -c "run_ongole_[d]istrict" || true)
    if [ "${others:-0}" -gt 1 ]; then
        echo "[district] another run appears to be going already; stop it first."
        exit 1
    fi
    echo "[district] no flock on this host; single-run protection is weaker."
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GS="$ROOT/gpu-server"
PY="$GS/.venv/bin/python"
OUT="${GEO_DATA_DIR:-$ROOT/../GEO_SERVE}"

# Which servers this run may use.
#
# Defaults to both cards. Set DISTRICT_SERVERS to share the box with
# another run - the land-use launcher takes 8801, and leaving THIS one on
# both meant the two fought over that card with buildings winning, because
# it keeps a worker on each. Land use then sat at "queued 0%" indefinitely
# while the queue showed two hisup running. Giving each run its own card is
# the whole point of starting two servers.
#
#     DISTRICT_SERVERS="http://127.0.0.1:8800" bash run_ongole_district.sh
#
if [ -n "${DISTRICT_SERVERS:-}" ]; then
    SERVERS=""
    for u in $DISTRICT_SERVERS; do SERVERS="$SERVERS --server $u"; done
    echo "[district] restricted to:$SERVERS"
else
    SERVERS="--server http://127.0.0.1:8800 --server http://127.0.0.1:8801"
    if ! curl -sf -m 5 http://127.0.0.1:8801/api/health > /dev/null 2>&1; then
        echo "[district] only one server answering; running on 8800 alone"
        SERVERS="--server http://127.0.0.1:8800"
    fi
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

# Which images, in which order.
#
# Measured on this box: a drone tile is ~88 min and a satellite tile ~8.7.
# Drone is therefore about 85% of the work for 27% of the tiles, and doing
# it first leaves both change-detection epochs untouched for a fortnight.
#
#     DISTRICT_ORDER="sat17 sat26 drone"   both epochs in ~4 days, drone after
#     DISTRICT_ORDER="drone"               drone only
#
ORDER="${DISTRICT_ORDER:-drone sat17 sat26}"
echo "[district] order: $ORDER"
for which in $ORDER; do
    case "$which" in
        drone) run_one img_00a4297fbc "Ongole drone survey (3 cm)"    "$OUT/ongole_drone_buildings.gpkg" ;;
        sat17) run_one img_499cb7ed73 "Ongole 2017 satellite (28 cm)" "$OUT/ongole_2017_buildings.gpkg" ;;
        sat26) run_one img_c37ce2892f "Ongole 2026 satellite (30 cm)" "$OUT/ongole_2026_buildings.gpkg" ;;
        *) echo "[district] unknown image '$which' - expected drone, sat17 or sat26" ;;
    esac
done

echo
echo "[district] ALL DONE $(date)"
