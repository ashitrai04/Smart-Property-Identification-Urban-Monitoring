#!/usr/bin/env bash
# Pull everything this node needs, then configure it and start its servers.
#
#   bash overnight.sh <base> <token> [parts]
#
# No laptop URL is passed. Quick tunnels are rate limited and short-lived -
# five were minted here in a few minutes and Cloudflare then handed out a
# hostname that resolved nowhere - so any address baked into an overnight run
# is wrong by morning. pull_node.py asks the registry for the laptop's
# current address on every pass instead, and simply retries while there
# isn't one.
#
# Three phases, because the payload is not one shape. Most of it is files of
# a few hundred MB, where the limit is per-connection: two streams side by
# side measured 5.7 -> 7.8 Mbit/s. The rest is a single 45.9 GB COG, where a
# second stream cannot help and concurrent byte ranges can.
#
# Nothing is lost to a dropped link: every part resumes from its own length,
# so a retry costs the bytes in flight and nothing else.
set -u
BASE="${1:?base dir}"; TOK="${2:?token}"; PARTS="${3:-3}"
PROJ="$BASE/Smart-Property-Identification-Urban-Monitoring"
PULL="$PROJ/local-server/pull_node.py"
BIG="img_00a4297fbc"
exec >> "$BASE/overnight.log" 2>&1

echo; echo "================ started $(date) ================"

run_until_done() {           # run_until_done <label> <args...>
  local label="$1"; shift
  local i
  for i in $(seq 1 240); do
    echo "--- $label pass $i  $(date +%H:%M:%S)"
    python3 "$PULL" --from auto --token "$TOK" --base "$BASE" "$@" && return 0
    echo "    incomplete; retrying in 60s"
    sleep 60
  done
  echo "!!! $label gave up after 240 passes"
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

echo "== phase 3: final sweep"
run_until_done "sweep" --parts "$PARTS"

echo "== transfer complete $(date) - configuring and starting"
python3 "$PROJ/urbanly-node/seed_node.py" --base "$BASE" --start
echo "================ finished $(date) ================"
