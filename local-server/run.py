"""Turn the local server on: serve the data folder, expose it over HTTPS, publish
the address so the deployed webapp finds it by itself.

  python run.py                 serve + Cloudflare tunnel + publish  (normal use)
  python run.py --no-tunnel     serve on localhost only
  python run.py --port 8777     different port

The webapp asks the backend for /api/gpu-server, which reads runtime/gpu_server.json
from R2 — the same key gpu-server/publish_url.py writes. So publishing the tunnel
address here is all it takes: no Vercel redeploy, no .env change.
Ctrl+C marks the server offline again.
"""
import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import gpu_registry                                             # noqa: E402

R2_KEY = gpu_registry.R2_KEY
HOST = gpu_registry.host_id()
VRAM_GB = gpu_registry.vram_gb()
PRIORITY = gpu_registry.priority(VRAM_GB)
CF_PATHS = [r"C:\Program Files (x86)\cloudflared\cloudflared.exe",
            r"C:\Program Files\cloudflared\cloudflared.exe"]


def env():
    """Environment plus the repo .env (where the R2 credentials already live)."""
    out = dict(os.environ)
    for name in (".env.local", ".env"):
        p = ROOT / name
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                out.setdefault(k.strip(), v.split(" #", 1)[0].strip())
    return out


def publish(url, e, clear=False, quiet=False):
    """Register this machine's address so the webapp can discover it.

    More than one machine can serve. The R2 key holds one entry per machine
    with a priority, and the address the webapp is handed is the best entry
    that is still beating — see gpu_registry. So this no longer overwrites
    whatever the other laptop published: it updates only our own entry.
    """
    try:
        best, is_us = gpu_registry.write(e, url, online=not clear,
                                        host=HOST, prio=PRIORITY, gb=VRAM_GB)
    except Exception as ex:
        print(f"  ! publish failed: {str(ex)[:120]}")
        return False
    if best is None and not clear:
        print("  ! R2 not configured — set VITE_GPU_API in Vercel instead")
        return False
    if quiet:
        return True
    if clear:
        if best:
            print(f"  handed over to {best}")
        else:
            print("  offline — webapp will stop using it")
    elif is_us:
        print(f"  published: {url}   (serving, priority {PRIORITY}, {VRAM_GB} GB)")
    else:
        print(f"  registered: {url}")
        print(f"  ! standing by — a higher-priority machine is serving: {best}")
        print(f"    (this one is priority {PRIORITY}, {VRAM_GB} GB; lower number wins)")
    return True


def start_tunnel(port):
    """Cloudflare quick tunnel -> (process, https url). Free, no account, no open ports."""
    exe = shutil.which("cloudflared") or next((p for p in CF_PATHS if os.path.isfile(p)), None)
    if not exe:
        print("  ! cloudflared not found — install it or use --no-tunnel")
        return None, None
    proc = subprocess.Popen([exe, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace", bufsize=1)
    url, log = None, []
    t0 = time.time()
    while time.time() - t0 < 45:
        line = proc.stdout.readline()
        if not line:
            if proc.poll() is not None:
                break
            continue
        log.append(line)
        # Not a bare [a-z0-9-]+ label: when the quick-tunnel request fails,
        # cloudflared logs its own API endpoint (https://api.trycloudflare.com)
        # and that used to be published as this machine's address, sending the
        # webapp to a Cloudflare API error for as long as the server ran. A real
        # quick-tunnel name is four hyphenated words, so require a hyphen and
        # refuse "api" outright.
        m = re.search(r"https://(?!api\.)[a-z0-9]+(?:-[a-z0-9]+)+\.trycloudflare\.com", line)
        if m:
            url = m.group(0)
            break
    if not url:
        print("  ! tunnel did not report a URL:\n   " + "   ".join(log[-5:]))
        return proc, None
    threading.Thread(target=lambda: [l for l in iter(proc.stdout.readline, "")],
                     daemon=True).start()        # drain, so the pipe never blocks
    return proc, url


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8777)))
    ap.add_argument("--data", default=os.environ.get("GEO_DATA_DIR", r"D:\GEO_SERVE"))
    ap.add_argument("--no-tunnel", action="store_true")
    ap.add_argument("--no-publish", action="store_true")
    # Lower wins. Left alone it is 100 minus the card's size in GB, so the
    # machine with the bigger GPU serves and the other one stands by.
    ap.add_argument("--priority", type=int, default=None,
                    help="serving priority, lower wins (default: by GPU size)")
    a = ap.parse_args()
    if a.priority is not None:
        global PRIORITY
        PRIORITY = a.priority

    # Without this, printing to a redirected log is block-buffered and the
    # address never appears until the process ends.
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    data = Path(a.data)
    data.mkdir(parents=True, exist_ok=True)
    os.environ["GEO_DATA_DIR"] = str(data)
    e = env()

    sys.path.insert(0, str(HERE))
    import uvicorn
    from server import app, refresh

    cat = refresh(force=True)
    print(f"\n  data folder : {data}")
    print(f"  imagery     : {len(cat['imagery'])}")
    print(f"  result layers: {sum(len(j['layers']) for j in cat['jobs'])}")
    for u in cat["unmapped"]:
        print("   ! " + u)
    if not cat["imagery"]:
        print(f"\n  Folder is empty — copy or link your .tif / .gpkg files into {data}")
        print("  (they are picked up automatically, no restart needed)")

    cfg = uvicorn.Config(app, host="0.0.0.0", port=a.port, log_level="warning")
    srv = uvicorn.Server(cfg)
    threading.Thread(target=srv.run, daemon=True).start()
    for _ in range(50):
        if srv.started:
            break
        time.sleep(0.1)
    print(f"\n  local       : http://localhost:{a.port}")
    print(f"  catalog     : http://localhost:{a.port}/catalog")
    print(f"  this machine: {HOST}  ({VRAM_GB} GB GPU, priority {PRIORITY} — lower serves)")

    proc, url = (None, None) if a.no_tunnel else start_tunnel(a.port)
    published = None
    if url:
        print(f"  public      : {url}")
        published = url
        publish(url, e)
        print("\n  The deployed webapp will pick this up within a minute.")
    elif a.no_tunnel and not a.no_publish:
        # Fastest path: publish localhost itself. The browser then talks straight
        # to this machine with no tunnel hop — a tile is milliseconds instead of
        # a round trip through Cloudflare. Works because http://localhost counts
        # as a secure origin, so an https:// page is allowed to call it.
        # Only works while viewing on THIS machine; use the tunnel to share.
        local = f"http://localhost:{a.port}"
        print(f"  publishing  : {local}  (direct, no tunnel — fastest)")
        published = local
        publish(local, e)
        print("\n  The deployed webapp will use it within a minute,")
        print("  as long as you browse from this machine.")

    print("\n  Running. Press Ctrl+C to stop.\n")
    stop = threading.Event()

    # ── keep the published address true ──────────────────────────────
    # The address was published once, above, and nothing ever checked it
    # again. A Cloudflare quick tunnel can lose its DNS record while
    # cloudflared keeps running and still reports the hostname as its own -
    # measured: the process held one edge connection instead of four and
    # claimed smoke-patch-timeline-releases, while Cloudflare's own
    # authoritative DNS answered NXDOMAIN for that name. The webapp was sent
    # there for 99 minutes and simply showed no server data, because nothing
    # here could tell "cloudflared is alive" from "the URL works".
    #
    # So the check is made from OUTSIDE, over the public address. That is the
    # only test that matches what a browser does.
    state = {"url": published, "proc": proc}

    def watch_tunnel():
        import urllib.request
        fails = 0
        while not stop.is_set():
            stop.wait(60)
            if stop.is_set() or not state["url"]:
                continue
            try:
                req = urllib.request.Request(state["url"].rstrip("/") + "/health")
                req.add_header("Accept-Encoding", "identity")
                with urllib.request.urlopen(req, timeout=20) as r:
                    ok = r.status == 200
            except Exception:
                ok = False
            if ok:
                fails = 0
                continue
            fails += 1
            # Three minutes of failure, not one. A blip on the home
            # connection is not a reason to take a working tunnel down and
            # hand every client a new address.
            print("  ! public address did not answer (%d/3)" % fails)
            if fails < 3:
                continue
            print("  ! replacing the tunnel")
            try:
                if state["proc"]:
                    state["proc"].terminate()
            except Exception:
                pass
            np_, nu = start_tunnel(a.port)
            if nu:
                state["proc"], state["url"] = np_, nu
                publish(nu, e)
                print("  public      : %s   (replaced)" % nu)
                fails = 0
            else:
                print("  ! no replacement tunnel yet; will try again")

    if url and not url.startswith("http://localhost"):
        threading.Thread(target=watch_tunnel, daemon=True).start()

    # ── heartbeat ────────────────────────────────────────────────────
    # The registry works out which machine the webapp is sent to from the
    # heartbeats, and that is what makes priority hold in both directions.
    # Beating keeps this machine's claim alive, so the better card goes on
    # serving however long it runs; stopping beating is how a machine that
    # was switched off, or whose lid was shut, hands over to the other one
    # without ever getting the chance to say so.
    #
    # It also re-asserts priority after a lost race: if the other laptop's
    # read-modify-write happened to drop our entry, the next beat puts it
    # back and takes the slot again.
    def heartbeat():
        while not stop.is_set():
            stop.wait(gpu_registry.HEARTBEAT_S)
            if stop.is_set() or not state["url"]:
                continue
            publish(state["url"], e, quiet=True)

    if state["url"]:
        threading.Thread(target=heartbeat, daemon=True).start()

    def bye(*_):
        stop.set()
    signal.signal(signal.SIGINT, bye)
    signal.signal(signal.SIGTERM, bye)
    try:
        while not stop.is_set():
            stop.wait(1)
    finally:
        print("\n  stopping…")
        if url or (a.no_tunnel and not a.no_publish):
            publish(None, e, clear=True)
        if state.get("proc"):
            state["proc"].terminate()
        elif proc:
            proc.terminate()
        srv.should_exit = True
        time.sleep(0.6)
        print("  stopped.")


if __name__ == "__main__":
    main()
