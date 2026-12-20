"""Keep this machine's model server on the latest commit, by itself.

For a serving machine you do not administer. It needs no service, no open
port, no credentials and no root: you start it once from a notebook cell or
a terminal and it watches the repository.

    python urbanly-node/autoupdate.py --once     # pull and restart now, then exit
    python urbanly-node/autoupdate.py            # watch forever

Every interval it asks the remote whether `main` has moved. If it has, it
waits for the GPU to go idle, pulls, restarts the model server, and waits
for it to answer. If `main` has not moved it does nothing at all - no
restart, no interruption, no log noise.

Why this exists
---------------
A pulled checkout whose server was never restarted still serves the old
code, and looks identical from the outside: same health response, same
weights, same everything. Twice in one afternoon that turned a measured
result into a measurement of nothing - once as a 25-minute run of code that
had not been loaded, once as four "different" configurations that were all
the default. This removes the step that was being forgotten.

What it does NOT do
-------------------
It never restarts while a job is running or queued. A delineation run is
tens of minutes of GPU time and killing one halfway is worse than serving
yesterday's code for another ten minutes. It waits, and if the wait runs
out it leaves the update for the next tick rather than forcing it.

The restart inherits the environment of the server it replaces, read from
that process rather than from whoever starts this script. That is the whole
reason it reads /proc: a restart launched from a notebook inherits the
notebook's environment, and any SP_DATA, SP_ROOT or GEO_DATA_DIR the
original server had is silently lost - which moves the job database and
every result to a different directory, where the webapp cannot find them.
The symptom is a finished run with nothing on the map, and nothing in the
log to explain it.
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

REPO = Path(__file__).resolve().parent.parent
GPU_DIR = REPO / "gpu-server"
PORT = int(os.environ.get("UN_MODEL_PORT", "8800"))
BASE = f"http://127.0.0.1:{PORT}"


def say(msg):
    print(f"[autoupdate {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def git(*args, timeout=300):
    r = subprocess.run(["git"] + list(args), cwd=str(REPO),
                       capture_output=True, text=True, timeout=timeout)
    return r.returncode, ((r.stdout or "") + (r.stderr or "")).strip()


def head():
    return git("rev-parse", "HEAD")[1]


def remote_head(branch):
    git("fetch", "--quiet", "origin", branch)
    return git("rev-parse", f"origin/{branch}")[1]


def procs_in(directory):
    """Python processes whose working directory IS this one.

    The directory is the whole safety rule. On a shared GPU box other
    people run their own servers, and matching on a command line alone
    would eventually kill one of theirs; a process rooted in this
    checkout is this checkout's to manage and nothing else is.

    Deliberately not also matched on "uvicorn": the data server is not
    started that way on every machine, and a watcher that only knew the
    one spelling restarted the model server and silently left the other
    half of the stack running superseded code.
    """
    out = []
    try:
        ps = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True,
                            text=True, timeout=20).stdout
    except Exception:
        return out
    want = os.path.realpath(str(directory))
    me = os.getpid()
    for line in ps.splitlines()[1:]:
        pid, _, args = line.strip().partition(" ")
        if "python" not in args:
            continue
        if "autoupdate.py" in args:
            continue                      # never restart the watcher itself
        try:
            pid = int(pid)
            if pid == me:
                continue
            cwd = os.path.realpath(os.readlink(f"/proc/{pid}/cwd"))
        except Exception:
            continue
        if cwd == want:
            out.append((pid, args.strip()))
    return out


def servers():
    """Model server processes started from this checkout."""
    return [(p, a) for p, a in procs_in(GPU_DIR)
            if "uvicorn" in a and "main:app" in a]


def env_of(pid):
    """That process's own environment, so a restart does not lose it."""
    try:
        with open(f"/proc/{pid}/environ", "rb") as fh:
            raw = fh.read()
    except Exception:
        return None
    env = {}
    for chunk in raw.split(b"\0"):
        if not chunk:
            continue
        k, _, v = chunk.partition(b"=")
        try:
            env[k.decode()] = v.decode()
        except Exception:
            pass
    return env or None


def cmd_of(pid):
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as fh:
            parts = [p.decode() for p in fh.read().split(b"\0") if p]
        return parts or None
    except Exception:
        return None


def busy():
    """True while the server has work, so a restart would destroy it."""
    for status in ("running", "queued"):
        try:
            with urllib.request.urlopen(
                    f"{BASE}/jobs?status={status}&limit=5", timeout=10) as r:
                rows = json.load(r)
            rows = rows if isinstance(rows, list) else rows.get("jobs") or []
            if rows:
                return True
        except Exception:
            # Unreachable is not idle. A server mid-restart or behind a
            # stalled tunnel must not be read as "safe to kill".
            return True
    return False


def wait_ready(timeout=240):
    end = time.time() + timeout
    while time.time() < end:
        try:
            with urllib.request.urlopen(f"{BASE}/api/health", timeout=5) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(3)
    return False


# Extra environment to give the model server when it is next started.
# Filled by --set-env. Held in memory only: these are credentials, and this
# watcher must not become a place where one gets written to disk.
EXTRA_ENV = {}


def restart():
    procs = servers()
    if not procs:
        say("no model server from this checkout is running; not starting one")
        return False
    pid, args = procs[0]
    env = env_of(pid) or dict(os.environ)
    if EXTRA_ENV:
        # Added to what the running server already had, never replacing it.
        # Starting a server from a fresh environment is how SP_DATA and
        # SP_ROOT were lost once already, which moved the job database and
        # every result somewhere the webapp does not read.
        env.update(EXTRA_ENV)
        say("adding to the server's environment: "
            + ", ".join(sorted(EXTRA_ENV)))
    argv = cmd_of(pid) or [
        sys.executable, "-u", "-m", "uvicorn", "main:app",
        "--app-dir", "app", "--host", "0.0.0.0", "--port", str(PORT)]
    say(f"stopping pid {pid}")
    for p, _a in procs:
        try:
            os.kill(p, signal.SIGTERM)
        except Exception:
            pass
    for _ in range(40):
        if not servers():
            break
        time.sleep(1)
    for p, _a in servers():
        try:
            os.kill(p, signal.SIGKILL)
        except Exception:
            pass
        time.sleep(2)

    log_path = Path(os.environ.get(
        "UN_MODEL_LOG", str(REPO / "urbanly-node" / "logs" / "models.log")))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(log_path, "ab", buffering=0)
    proc = subprocess.Popen(argv, cwd=str(GPU_DIR), env=env,
                            stdout=fh, stderr=fh, start_new_session=True)
    say(f"started pid {proc.pid}; log {log_path}")
    if wait_ready():
        try:
            with urllib.request.urlopen(f"{BASE}/api/version", timeout=10) as r:
                say(f"serving {json.load(r).get('commit')}")
        except Exception:
            say("up (this build has no /api/version)")
        return True
    say("the server did not answer in time - check the log")
    return False


def server_commit():
    """The commit the RUNNING server loaded, or None if it cannot say.

    None means the server predates /api/version, which is itself the
    answer: it is older than the checkout and wants restarting.
    """
    try:
        with urllib.request.urlopen(f"{BASE}/api/version", timeout=10) as r:
            return (json.load(r).get("commit") or "").split()[0] or None
    except Exception:
        return None


def stale():
    """Is the running server behind the checkout on disk?

    This, and not "has the remote moved", is the question. A checkout
    pulled by hand - which is how this watcher gets installed in the first
    place - leaves a server running code that is already superseded, and a
    watcher that only reacts to new commits would wait for one forever
    while serving the old build. That is the exact fault it exists to
    prevent, reproduced by its own first run.
    """
    running = server_commit()
    if running is None:
        return bool(servers())      # too old to report; restart if it is up
    return not head().startswith(running)


DATA_DIR_SRV = REPO / "local-server"


def restart_data():
    """Restart the data server, the half that owns the tunnel.

    Expect a NEW public URL. run.py starts cloudflared itself and stops it
    on the way out, so a restart mints another quick-tunnel address. It
    publishes that to the registry and the webapp follows it, but for a few
    minutes another node may be the one serving. (With --no-tunnel, where
    cloudflared is run separately, the address survives.)

    Called when a pull changed something under local-server/, or by hand
    with --restart-data. The model servers, and any job on them, are not
    touched.
    """
    procs = procs_in(DATA_DIR_SRV)
    if not procs:
        say("no data server from this checkout is running")
        return False
    pid, _args = procs[0]
    env = env_of(pid) or dict(os.environ)
    argv = cmd_of(pid)
    if not argv:
        say("cannot read the data server's command line; leaving it alone")
        return False
    say(f"restarting the data server, pid {pid}")
    for p, _a in procs:
        try:
            os.kill(p, signal.SIGTERM)
        except Exception:
            pass
    for _ in range(40):
        if not procs_in(DATA_DIR_SRV):
            break
        time.sleep(1)
    log_path = Path(os.environ.get(
        "UN_DATA_LOG", str(REPO / "urbanly-node" / "logs" / "data.log")))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(log_path, "ab", buffering=0)
    proc = subprocess.Popen(argv, cwd=str(DATA_DIR_SRV), env=env,
                            stdout=fh, stderr=fh, start_new_session=True)
    say(f"data server restarted as pid {proc.pid}; log {log_path}")
    return True


def wait_data_ready(timeout=120):
    """True once the data server answers on its own port."""
    port = int(os.environ.get("UN_DATA_PORT", "8777"))
    end = time.time() + timeout
    while time.time() < end:
        try:
            with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/health", timeout=5) as r:
                if r.status == 200:
                    say(f"data server is answering on :{port}")
                    return True
        except Exception:
            pass
        time.sleep(2)
    say(f"the data server did not answer on :{port} - check the log")
    return False


def changed_paths(before, after):
    rc, out = git("diff", "--name-only", before, after)
    return [] if rc != 0 else [ln.strip() for ln in out.splitlines() if ln.strip()]


def tick(branch, idle_wait):
    local, remote = head(), remote_head(branch)
    moved = bool(remote) and local != remote
    if not moved and not stale():
        return False
    if moved:
        say(f"{branch} moved {local[:8]} -> {remote[:8]}")
    else:
        say(f"checkout is {local[:8]} but the server is running something "
            f"older; restarting it")
    end = time.time() + idle_wait
    while busy():
        if time.time() > end:
            say("still busy; leaving the update for the next tick")
            return False
        time.sleep(20)
    touched = []
    if moved:
        was = head()
        rc, out = git("pull", "--ff-only", "origin", branch)
        if rc != 0:
            say(f"pull refused, nothing changed: {out[-300:]}")
            return False
        say(f"pulled {head()[:8]}")
        touched = changed_paths(was, head())
    ok = restart()
    # The data server is a separate process from a separate directory, so
    # a pull that changed it leaves it running the old code however many
    # times the model server is restarted.
    if any(p.startswith("local-server/") for p in touched):
        restart_data()
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--branch", default="main")
    ap.add_argument("--interval", type=int, default=120,
                    help="seconds between checks")
    ap.add_argument("--idle-wait", type=int, default=3600,
                    help="seconds to wait for the GPU to go idle")
    ap.add_argument("--once", action="store_true",
                    help="check once and exit")
    ap.add_argument("--restart-now", action="store_true",
                    help="restart the MODEL server without checking for a "
                         "commit. Does not wait for running jobs: whatever "
                         "is on the GPU is lost. Does not touch the data "
                         "server - see --restart-data")
    ap.add_argument("--restart-data", action="store_true",
                    help="restart only the data server, then exit. Safe "
                         "while jobs are running")
    ap.add_argument("--set-env", action="append", default=[], metavar="K=V",
                    help="give the model server this variable when it is "
                         "restarted, on top of the environment it already "
                         "has. Repeatable. Held in memory, never written "
                         "down - pass a credential this way and it lives as "
                         "long as this watcher and no longer.")
    a = ap.parse_args()
    if a.restart_data and (a.restart_now or a.once):
        ap.error("--restart-data runs on its own; --restart-now is for the "
                 "model server and loses any running job")
    for kv in a.set_env:
        k, _, v = kv.partition("=")
        if not k or not _:
            ap.error(f"--set-env wants KEY=VALUE, got {kv!r}")
        EXTRA_ENV[k.strip()] = v
    if EXTRA_ENV and not (a.restart_now or a.once):
        # Nothing would apply them until the next commit lands, which could
        # be days. Say so rather than appear to have worked.
        say("note: %s will be applied at the next restart. Add --restart-now "
            "to apply them straight away." % ", ".join(sorted(EXTRA_ENV)))

    if a.restart_data:
        sys.exit(0 if restart_data() and wait_data_ready() else 1)
    if a.restart_now:
        sys.exit(0 if restart() else 1)
    if a.once:
        tick(a.branch, a.idle_wait)
        sys.exit(0)
    say(f"watching {a.branch} every {a.interval}s from {REPO}")
    while True:
        try:
            tick(a.branch, a.idle_wait)
        except Exception as e:
            say(f"tick failed, will try again: {e}")
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
