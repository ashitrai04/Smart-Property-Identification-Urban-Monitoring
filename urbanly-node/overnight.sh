#!/usr/bin/env bash
# Pull everything this node needs, then configure it and start its servers.
#
#   bash overnight.sh <base> <laptop-url> <token> [parts]
#
# Three phases, because the payload is not shaped like one job. Most of it is
# many files of a few hundred MB, where the limit is per-connection and two
# streams side by side measured 37% faster than one. The rest is a single
# 45.9 GB COG, where a second stream cannot help at all - so that one is
# fetched as several concurrent byte ranges instead.
#
# Every phase re-runs until the manifest is satisfied. Nothing is lost on a
# dropped link: a part file resumes from its own length, so a retry costs the
# bytes in flight and nothing else.
set -u
BASE="${1:?base dir}"; SRC="${2:?laptop url}"; TOK="${3:?token}"; PARTS="${4:-3}"
PROJ="$BASE/Smart-Property-Identification-Urban-Monitoring"
PULL="$PROJ/local-server/pull_node.py"
BIG="img_00a4297fbc"
exec >> "$BASE/overnight.log" 2>&1

echo; echo "================ started $(date) ================"

run_until_done() {           # run_until_done <label> <args...>
  local label="$1"; shift
  for i in $(seq 1 120); do
    echo "--- $label pass $i  $(date +%H:%M:%S)"
    python3 "$PULL" --from "$SRC" --token "$TOK" --base "$BASE" "$@" && return 0
    echo "    incomplete, retrying in 60s"
    sleep 60
  done
  echo "!!! $label gave up after 120 passes"
  return 1
}

echo "== phase 1: everything except the big COG, two streams"
run_until_done "small-a" --only weights,elevation &
A=$!
run_until_done "small-b" --only cogs,geo --skip "$BIG" &
B=$!
wait $A; wait $B

echo "== phase 2: the 45.9 GB COG as $PARTS concurrent ranges"
run_until_done "big" --only cogs --parts "$PARTS"

echo "== phase 3: final sweep (catches anything missed)"
run_until_done "sweep" --parts "$PARTS"

echo "== transfer complete $(date) - configuring and starting"
python3 "$PROJ/urbanly-node/seed_node.py" --base "$BASE" --start
echo "================ finished $(date) ================"
