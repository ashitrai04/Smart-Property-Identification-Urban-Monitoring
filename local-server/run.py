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
    elif not a.no_publish:
        # We asked for a tunnel and did not get one - quick tunnels are rate
        # limited and answer 429 once you have churned a few. Say so at once.
        # Leaving the previous entry to age out over STALE_S means two and a
        # half minutes of the webapp being sent to an address that is gone,
        # and this machine wins the registry's choice on GPU size, so it is
        # sent here in preference to a laptop that is working.
        print("  ! no public address; marking this machine offline so the")
        print("    other one serves until a tunnel is available again")
        publish(None, e, clear=True)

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
    # `ok` is what the heartbeat publishes. It used to publish nothing of the
    # sort: the beat asserted online=True every HEARTBEAT_S whatever the
    # watchdog had found, so a machine whose tunnel was dead went on claiming
    # the registry's top slot - and because the slot is won by GPU size, the
    # machine with the better card kept winning it with an address that
    # answered nothing. The webapp was sent there, failed, fell back to the
    # other laptop, was sent back on the next rediscovery, and so on. That
    # flapping is the symptom; this flag is the fix.
    state = {"url": published, "proc": proc, "ok": bool(published),
             # A brand-new quick tunnel is not reachable the moment
             # cloudflared prints its hostname: DNS for a fresh
             # *.trycloudflare.com name took 3.5 minutes to resolve here,
             # and the watchdog gave up at 3. It then replaced the tunnel,
             # which minted another new name that also needed minutes - so
             # it replaced that one too, and the address changed every few
             # minutes forever while the origin sat there answering fine on
             # localhost. Until an address has answered ONCE, a failure
             # means "not propagated yet", not "broken".
             "ever_ok": False, "born": time.time()}

    def watch_tunnel():
        import urllib.request
        fails = 0
        # How long to wait before ASKING CLOUDFLARE for a replacement, which
        # is a different question from how often to check the address.
        #
        # A quick tunnel is rate limited. Retrying the provisioning call every
        # 60 s does not get one sooner - it is what keeps the limit tripped:
        # measured here, 32 consecutive replacement attempts each came back
        # "quick tunnel provisioning failed with status 429", one a minute,
        # for over half an hour. So back off, and keep backing off, while
        # still checking the existing address every minute.
        retry_s = 60
        RETRY_MAX = 900
        next_try = 0.0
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
                state["ever_ok"] = True
                if not state["ok"]:
                    state["ok"] = True
                    publish(state["url"], e)
                    print("  public address is answering again")
                retry_s, next_try = 60, 0.0
                continue
            # See state["ever_ok"]: a tunnel that has never once answered is
            # waiting for DNS, not failing. Ten minutes is comfortably past
            # the worst propagation seen; after that it really is broken.
            if not state["ever_ok"] and time.time() - state["born"] < 600:
                print("  . waiting for DNS on the new address (%ds)"
                      % int(time.time() - state["born"]))
                continue
            fails += 1
            # Three minutes of failure, not one. A blip on the home
            # connection is not a reason to take a working tunnel down and
            # hand every client a new address.
            print("  ! public address did not answer (%d/3)" % fails)
            if fails < 3:
                continue
            # Past three minutes, stop claiming to be reachable. The entry
            # stays in the registry - this machine is still here, and still
            # has the better card - but marked offline, so the webapp is sent
            # to the other laptop once and stays there instead of being
            # handed back to an address that cannot answer.
            if state["ok"]:
                state["ok"] = False
                publish(state["url"], e, clear=True)
                print("  ! marked offline in the registry; the other machine "
                      "will serve until a tunnel comes back")
            now = time.time()
            if now < next_try:
                continue
            print("  ! replacing the tunnel")
            try:
                if state["proc"]:
                    state["proc"].terminate()
            except Exception:
                pass
            np_, nu = start_tunnel(a.port)
            if nu:
                state["proc"], state["url"], state["ok"] = np_, nu, True
                state["ever_ok"], state["born"] = False, time.time()
                publish(nu, e)
                print("  public      : %s   (replaced)" % nu)
                fails = 0
                retry_s, next_try = 60, 0.0
            else:
                next_try = time.time() + retry_s
                print("  ! no replacement tunnel yet; next attempt in %ds"
                      % retry_s)
                retry_s = min(retry_s * 2, RETRY_MAX)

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
            # online only while the address actually answers from outside;
            # see `state["ok"]` above for what went wrong without this.
            publish(state["url"], e, quiet=True, clear=not state["ok"])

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
