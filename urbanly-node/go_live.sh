#!/usr/bin/env bash
# Wait for the overnight transfer, then bring this node up and serve from it.
#
#   bash go_live.sh <base> <raw-token>
#
# Start it any time - it waits. It polls the manifest until nothing is left to
# fetch, waits for the environment build, takes the latest code, and then
# starts the stack. Publishing to the registry is the last step and the only
# one with a condition on it, because publishing is what makes the webapp send
# real work here.
#
# THE CONDITION: the node must be running the same numerical stack as the
# laptop that produced every result so far. scipy's watershed, scikit-image's
# morphology and OpenCV's resize all sit in the detection path, so a different
# build returns a different building count for the same imagery and says
# nothing about it. If the versions differ the servers still start - the node
# is usable and testable - but it does not advertise itself, and the log says
# exactly which package is wrong. That is the "results must not change"
# requirement, enforced rather than remembered.
set -u
BASE="${1:?base dir}"
TOK="${2:?raw token}"
PROJ="$BASE/Smart-Property-Identification-Urban-Monitoring"
LOG="$BASE/golive.log"
exec >>"$LOG" 2>&1
echo
echo "=== go_live started $(date -Is)"

PY="$PROJ/gpu-server/.venv/bin/python"
export PATH="$HOME/.local/bin:$PATH"

say () { echo "[$(date +%H:%M:%S)] $*"; }

# ── 1. wait for the transfer ────────────────────────────────────────────
say "waiting for the transfer to finish"
while :; do
    plan="$("$PY" "$PROJ/local-server/pull_node.py" --base "$BASE" --token "$TOK" \
            --from auto --plan 2>/dev/null \
            || python3 "$PROJ/local-server/pull_node.py" --base "$BASE" --token "$TOK" \
               --from auto --plan 2>/dev/null)"
    if echo "$plan" | grep -q "to fetch: 0 files"; then
        say "transfer complete"
        break
    fi
    left="$(echo "$plan" | grep -o 'to fetch: .*' | head -1)"
    say "${left:-still waiting for a source address}"
    sleep 300
done

# Nothing may still be writing into the tree.
while pgrep -f "pull_node.py" >/dev/null 2>&1 || pgrep -f "overnight.sh" >/dev/null 2>&1; do
    say "a transfer process is still alive; waiting"
    sleep 60
done

# ── 2. wait for the environment ─────────────────────────────────────────
say "waiting for the environment build"
for _ in $(seq 1 240); do
    [ -x "$PY" ] && "$PY" -c "import torch, rasterio, cv2" >/dev/null 2>&1 && break
    sleep 30
done
if ! "$PY" -c "import torch, rasterio, cv2" >/dev/null 2>&1; then
    say "FAILED: the environment is still not importable - see $BASE/env.log"
    exit 1
fi
say "environment is importable"

# ── 3. latest code ──────────────────────────────────────────────────────
# Safe here and not earlier: rewriting a shell script that bash is still
# reading makes it jump to the wrong byte offset mid-run.
say "updating the code"
git -C "$PROJ" pull --ff-only || say "could not pull; carrying on with what is here"

# ── 4. does this stack match the laptop? ────────────────────────────────
say "comparing the stack against the laptop that produced the results"
"$PY" - <<'PYEOF'
import importlib, json, sys
want = {"torch": "2.13.0+cu126", "numpy": "2.3.5", "scipy": "1.18.0",
        "skimage": "0.26.0", "cv2": "4.10.0", "rasterio": "1.5.0",
        "transformers": "5.12.1", "shapely": "2.1.2", "timm": "1.0.27"}
bad = []
for mod, exp in want.items():
    try:
        got = getattr(importlib.import_module(mod), "__version__", "?")
    except Exception as e:
        bad.append("%s MISSING (%s)" % (mod, str(e)[:40])); continue
    print("  %s %-13s %s" % ("OK  " if got == exp else "DIFF", mod, got), flush=True)
    if got != exp:
        bad.append("%s is %s, the laptop has %s" % (mod, got, exp))
import cv2
if not hasattr(cv2, "ximgproc"):
    bad.append("opencv has no ximgproc - headless wheel instead of contrib")
open("/tmp/urbanly_parity.json", "w").write(json.dumps(bad))
sys.exit(0)
PYEOF
PARITY="$(cat /tmp/urbanly_parity.json 2>/dev/null || echo '["could not run the comparison"]')"

# ── 5. start the model and height servers ───────────────────────────────
say "starting the model and height servers"
"$PY" "$PROJ/urbanly-node/seed_node.py" --base "$BASE" --start || {
    say "FAILED: seed_node could not start the servers"; exit 1; }

for _ in $(seq 1 60); do
    curl -fsS --max-time 4 http://127.0.0.1:8800/api/health >/dev/null 2>&1 && break
    sleep 5
done
if ! curl -fsS --max-time 4 http://127.0.0.1:8800/api/health >/dev/null 2>&1; then
    say "FAILED: the model server did not answer on 8800"
    exit 1
fi
say "model server is up on 8800"

# ── 6. publish, but only on a matching stack ────────────────────────────
if [ "$PARITY" != "[]" ]; then
    say "NOT PUBLISHING - this node would return different numbers:"
    echo "$PARITY" | tr ',' '\n' | sed 's/^/      /'
    say "the servers are up and testable on this machine; fix the packages"
    say "and re-run this script to go live"
    exit 0
fi
say "the stack matches - going live"

# cloudflared is a single static binary and needs no root.
if ! command -v cloudflared >/dev/null 2>&1; then
    say "installing cloudflared"
    mkdir -p "$HOME/.local/bin"
    curl -fsSL -o "$HOME/.local/bin/cloudflared" \
      https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 \
      && chmod +x "$HOME/.local/bin/cloudflared" || say "could not install cloudflared"
fi

# Registry credentials, if the operator chose to put them here. Without them
# the node still serves - it simply cannot announce its address, so nothing
# finds it.
if [ -f "$BASE/registry.env" ]; then
    set -a; . "$BASE/registry.env"; set +a
    say "registry credentials loaded"
else
    say "no $BASE/registry.env - this node will serve but cannot announce itself"
fi

export URBANLY_HOST="${URBANLY_HOST:-tbiaiserver}"
export GEO_DATA_DIR="$BASE/GEO_SERVE"
export URBANLY_DSM_DIR="$BASE/DSM/elevation"
say "starting the data server, tunnel and registry heartbeat"
cd "$PROJ/local-server" || exit 1
setsid nohup "$PY" run.py >> "$BASE/dataserver.log" 2>&1 < /dev/null &
say "done - watch $BASE/dataserver.log for the published address"
