"""Run one model server per GPU, so tiles go in parallel instead of in a queue.

The model server runs its jobs ONE AT A TIME. On a box with two A100s that
means half the hardware idles while a district run of several hundred tiles
goes through a single queue. The fix is not a bigger batch or a second tile
sent to the same server - it is a second server, pinned to the other card.

Both servers are pinned EXPLICITLY. gpu.autoselect() picks the card with the
most free memory, which is right for one server and wrong for two: started
within a second of each other they would both measure the same free card and
both choose it, putting two copies of every model on one GPU and leaving the
other empty. An explicit SEG_DEVICE is what keeps them apart.

The extra servers inherit the RUNNING server's environment, read from /proc,
rather than a fresh one. Starting a server from a clean environment is how
SP_DATA and SP_ROOT were lost once already, which moved the job database and
every result somewhere the webapp does not read.

    python urbanly-node/gpu_fanout.py --status
    python urbanly-node/gpu_fanout.py --up
    python urbanly-node/gpu_fanout.py --down

Only ever touches servers started from THIS checkout, on the ports it
allocated. Other people's work on a shared box is not this script's business.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
GPU_DIR = REPO / "gpu-server"
BASE_PORT = int(os.environ.get("UN_GPU_PORT", "8800"))
LOGS = HERE / "logs"

sys.path.insert(0, str(HERE))
try:
    from autoupdate import cmd_of, env_of, procs_in
except Exception as e:                                        # noqa: BLE001
    sys.exit("cannot import the process helpers from autoupdate.py: %s" % e)


def _servers():
    """(pid, argv, port) for every model server from this checkout."""
    out = []
    for pid, args in procs_in(GPU_DIR):
        if "uvicorn" not in args or "main:app" not in args:
            continue
        argv = cmd_of(pid) or []
        port = None
        for i, a in enumerate(argv):
            if a == "--port" and i + 1 < len(argv):
                port = int(argv[i + 1])
        out.append((pid, argv, port))
    return sorted(out, key=lambda r: r[2] or 0)


def _cards():
    try:
        import torch
        if not torch.cuda.is_available():
            return []
        return list(range(torch.cuda.device_count()))
    except Exception as e:                                    # noqa: BLE001
        print("cannot count the GPUs (%s); assuming one" % e)
        return [0]


def _health(port, timeout=8):
    try:
        with urllib.request.urlopen(
                "http://127.0.0.1:%d/api/health" % port, timeout=timeout) as r:
            return json.load(r)
    except Exception:                                         # noqa: BLE001
        return None


def status():
    cards = _cards()
    print("%d CUDA card(s)" % len(cards))
    rows = _servers()
    if not rows:
        print("no model server from this checkout is running")
        return 1
    for pid, argv, port in rows:
        env = env_of(pid) or {}
        h = _health(port) if port else None
        dev = ((h or {}).get("gpu") or {}).get("device")
        print("  pid %-8s port %-6s SEG_DEVICE=%-8s serving on %s"
              % (pid, port, env.get("SEG_DEVICE", "(unset)"), dev or "?"))
    return 0


def _free_gb():
    """{card: free GB} from nvidia-smi, without touching CUDA here."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout
        return {int(a): int(b) / 1024.0 for a, b in
                (l.split(",") for l in out.strip().splitlines() if "," in l)}
    except Exception:                                         # noqa: BLE001
        return {}


# What one more server is assumed to need once it has loaded the models a
# district or webapp job uses. Building delineation with SAM is the largest.
SERVER_GB = float(os.environ.get("UN_SERVER_GB", "8"))


def up(args):
    cards = _cards()
    per_card = max(1, int(args.per_card))
    if len(cards) < 2 and per_card < 2:
        print("only %d card here; nothing to fan out to" % len(cards))
        return 1
    rows = _servers()
    if not rows:
        return _die("no model server is running; start the first one with "
                    "node.py up, then fan out from it")

    first_pid, first_argv, first_port = rows[0]
    base_env = env_of(first_pid)
    if base_env is None:
        return _die("cannot read pid %s's environment from /proc; refusing to "
                    "start a server from a fresh one" % first_pid)
    if not first_argv:
        return _die("cannot read pid %s's command line" % first_pid)

    taken = {p for _pid, _a, p in rows if p}
    LOGS.mkdir(parents=True, exist_ok=True)

    # The card the first server ended up on. The PHYSICAL card: under
    # CUDA_VISIBLE_DEVICES every server sees its own card as cuda:0, so the
    # torch index says nothing about which card that is.
    h = _health(first_port) if first_port else None
    g0 = (h or {}).get("gpu") or {}
    first_dev = g0.get("physical") or g0.get("device") or "cuda:0"
    try:
        first_idx = int(first_dev.split(":", 1)[1])
    except Exception:                                         # noqa: BLE001
        first_idx = 0
    print("server on port %s is using %s" % (first_port, first_dev))

    # How many servers each card already has, from what each server reports
    # as its PHYSICAL card - not from port numbers. The first server picks
    # its card by free memory, so it is not necessarily on card 0, and a
    # port-based guess skipped a card's slot when it was not.
    have = {}
    for _pid, _a, p in rows:
        g = ((_health(p) or {}).get("gpu") or {}) if p else {}
        try:
            c = int(str(g.get("physical") or g.get("device") or "").split(":", 1)[1])
        except Exception:                                     # noqa: BLE001
            continue
        have[c] = have.get(c, 0) + 1
    free = _free_gb()
    plan = [idx for idx in cards for _ in range(max(0, per_card - have.get(idx, 0)))]
    if not plan:
        print("every card already has %d server(s): %s" % (per_card, have))
    started = []
    for idx in plan:
        if free and free.get(idx, 0.0) < args.min_free_gb:
            print("cuda:%d has %.1f GB free, under %.0f GB - not starting another "
                  "server there (other users need the card too)"
                  % (idx, free.get(idx, 0.0), args.min_free_gb))
            continue
        port = BASE_PORT + 1
        while port in taken:
            port += 1
        taken.add(port)
        if free:
            free[idx] = free.get(idx, 0.0) - SERVER_GB
        argv = list(first_argv)
        for i, a in enumerate(argv):
            if a == "--port" and i + 1 < len(argv):
                argv[i + 1] = str(port)
        env = dict(base_env)
        # CUDA_VISIBLE_DEVICES, not SEG_DEVICE. Renaming the device only
        # moves the code that reads SEG_DEVICE; everything that hardcodes
        # "cuda" stays on card 0, and a job then dies with "Expected all
        # tensors to be on the same device". Hiding the other cards makes
        # bare "cuda" mean this card for every call site, including the ones
        # nobody remembered.
        env["CUDA_VISIBLE_DEVICES"] = str(idx)
        env["URBANLY_PHYSICAL_GPU"] = str(idx)
        # One shared queue - every server takes the next job, so webapp jobs
        # run on whichever card is free - and its own owner name, so a
        # restart requeues only the jobs THIS server was running.
        env.pop("SP_QUEUE", None)
        env["SP_OWNER"] = "port%d" % port
        env.pop("SEG_DEVICE", None)
        log = LOGS / ("models_cuda%d_%d.log" % (idx, port))
        fh = open(log, "ab", buffering=0)
        p = subprocess.Popen(argv, cwd=str(GPU_DIR), env=env,
                             stdout=fh, stderr=fh, start_new_session=True)
        started.append((p.pid, port, idx, log))
        print("started pid %d on port %d, pinned to cuda:%d; log %s"
              % (p.pid, port, idx, log))

    if not started:
        print("every card already has a server")
        return 0

    # The first server was allowed to pick its card; pin it now so a later
    # restart cannot land it on top of one of these.
    print("\nNOTE: the server on port %s chose %s by free memory. To keep it "
          "there across restarts, start it with SEG_DEVICE=%s."
          % (first_port, first_dev, first_dev))

    deadline = time.time() + 240
    waiting = list(started)
    while waiting and time.time() < deadline:
        time.sleep(5)
        for row in list(waiting):
            _pid, port, idx, _log = row
            h = _health(port, timeout=5)
            if h:
                g = h.get("gpu") or {}
                # The PHYSICAL card, not torch's index. Under
                # CUDA_VISIBLE_DEVICES the one visible card is always
                # renumbered to 0, so comparing against the index we asked
                # for warned on every correctly pinned server.
                phys = g.get("physical") or g.get("device")
                print("  port %d ready on %s (physical %s)"
                      % (port, g.get("device"), phys))
                if phys and phys != "cuda:%d" % idx:
                    print("  WARNING: asked for cuda:%d, serving on %s"
                          % (idx, phys))
                waiting.remove(row)
    for _pid, port, _idx, log in waiting:
        print("  port %d did not answer in time - check %s" % (port, log))

    ports = [first_port] + [p for _pid, p, _i, _l in started]
    print("\nrun a district over both cards with:")
    print("  " + " ".join("--server http://127.0.0.1:%d" % p for p in ports))
    return 0


def watch(args):
    """Keep adding model servers as GPU memory comes free. Never stops one.

    The cards are shared: what is free changes minute to minute as other
    people's jobs start and end. Every `interval` seconds this starts another
    server on any card with at least --min-free-gb free, up to --per-card
    servers on that card - so whatever capacity exists is used, more of it
    in parallel when the cards empty, and at least one server keeps working
    when they are busy. Servers that crashed are replaced the same way, and
    the jobs they held are requeued by the servers themselves.
    """
    print("[watch] every %ds: up to %d server(s) per card, starting one when a "
          "card has %.0f GB free" % (args.interval, args.per_card, args.min_free_gb), flush=True)
    while True:
        try:
            if _servers():
                up(args)
            else:
                print("[watch] no model server from this checkout is running; "
                      "start the first one, then this adds the rest", flush=True)
        except Exception as e:                                # noqa: BLE001
            print("[watch] tick failed, will try again: %s" % e, flush=True)
        time.sleep(args.interval)


def down():
    """Stop only the EXTRA servers, never the first one."""
    rows = _servers()
    if len(rows) < 2:
        print("no extra servers to stop")
        return 0
    for pid, _argv, port in rows[1:]:
        try:
            os.kill(pid, signal.SIGTERM)
            print("stopped pid %s (port %s)" % (pid, port))
        except Exception as e:                                # noqa: BLE001
            print("could not stop pid %s: %s" % (pid, e))
    return 0


def _die(msg):
    print(msg)
    return 1


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--up", action="store_true")
    ap.add_argument("--down", action="store_true")
    ap.add_argument("--per-card", type=int, default=int(os.environ.get("UN_PER_CARD", "1")),
                    help="model servers per card (default 1)")
    # 4 GB, not 12: the cards are shared and rarely empty. A server started
    # on a busier card waits for memory inside its job rather than failing.
    ap.add_argument("--min-free-gb", type=float, default=float(os.environ.get("UN_MIN_FREE_GB", "4")),
                    help="do not start a server on a card with less free memory than this")
    ap.add_argument("--watch", action="store_true",
                    help="keep running: add servers whenever memory comes free")
    ap.add_argument("--interval", type=int, default=60)
    a = ap.parse_args()
    if a.watch:
        watch(a)
    if a.down:
        sys.exit(down())
    if a.up:
        sys.exit(up(a))
    sys.exit(status())


if __name__ == "__main__":
    main()
