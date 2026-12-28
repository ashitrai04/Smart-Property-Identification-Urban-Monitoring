"""Serve the inland-water module on its own, without the model server.

Why this exists
---------------
The inland-water module needs no GPU, no model weights and no model code. It
is Sentinel-2 retrieval, an OpenStreetMap inventory, a SQLite store and
arithmetic over published formulas. Nothing in it competes for a card.

The model server is the natural home for it and stays so. But the model
server also runs multi-hour jobs, and picking up new code there means
restarting it, which re-queues whatever is mid-run. Twice now that has been
the only thing standing between a finished feature and a working page.

So this launcher serves the same router in its own process, on its own port.
The data server is pointed at it for that one prefix:

    INLAND_WATER_URL=http://127.0.0.1:8805

and every other prefix keeps going to the model server, untouched. When the
long jobs finish and the model server restarts on current code, drop the
variable and the module is served from there again, with no change here.

Usage
-----
    python inland_water_server.py              # port 8805
    python inland_water_server.py --port 8899

Routes are identical to the model server's, because it is the same router:
    /inland-water/health, /districts, /inventory/..., /observe, /suitability/...,
    /field, /calibrate, /floaters, ...
"""
import argparse
import io
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "app"))

# The model server is started by run.sh, whose first act is
#
#     set -a; [ -f config.env ] && . ./config.env; set +a
#
# so every key in config.env - SH_CLIENT_ID and SH_CLIENT_SECRET among them -
# is in its environment. This launcher does not go through run.sh, so without
# the equivalent it starts with a bare environment and Sentinel-2 retrieval
# fails with "Copernicus credentials are not set on this node", while the
# inventory and the stored history answer normally. That is a confusing
# failure to meet in the browser, and it is this file's fault, not the node's.
#
# Read the same files here. A node also keeps shared settings one level above
# the checkout (registry.env, r2.env), which is where a serving node's keys
# live when they are not in config.env, so those are read too.
_ROOT = os.path.dirname(HERE)            # the checkout
_BASE = os.path.dirname(_ROOT)           # the directory holding the checkout


def _parse_env_file(path):
    """The `. file` subset that these files actually use: KEY=value lines,
    optional `export`, # comments, and quotes around the value."""
    out = {}
    try:
        with io.open(path, encoding="utf-8", errors="replace") as fh:
            lines = fh.readlines()
    except OSError:
        return out
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export "):].strip()
        if not key or not key.replace("_", "").isalnum():
            continue
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        out[key] = val
    return out


def load_env():
    """Fill gaps in the environment from the node's env files.

    What is already exported wins: an operator who set a variable on the
    command line means it, and a value sourced from a file should not
    silently override the one they just typed. (run.sh sources, so it is the
    other way round there; the difference matters only when both are set,
    and then the explicit one is the better answer.)

    Returns the names loaded - names only. The values are credentials and
    never belong in a log.
    """
    files = []
    explicit = os.environ.get("IW_ENV_FILE", "").strip()
    if explicit:
        files += [f for f in explicit.split(os.pathsep) if f.strip()]
    files += [
        os.path.join(HERE, "config.env"),
        os.path.join(_BASE, "registry.env"),
        os.path.join(_BASE, "r2.env"),
    ]
    loaded = []
    for path in files:
        if not os.path.isfile(path):
            continue
        for key, val in _parse_env_file(path).items():
            # An empty string counts as unset: sentinel.configured() tests
            # truthiness, so a blank export would mask a real value here.
            if val and not os.environ.get(key):
                os.environ[key] = val
                loaded.append(key)
    return loaded


def build_app():
    from fastapi import FastAPI
    from fastapi.middleware.cors import CORSMiddleware
    import inlandwater

    app = FastAPI(title="Urbanly inland water")
    # Same as the model server: the webapp reaches this through the data
    # server, but a direct call from a browser during debugging should not
    # fail on CORS and look like the server is down.
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
                       allow_headers=["*"])
    app.include_router(inlandwater.router)

    @app.get("/")
    @app.get("/api/health")
    def health():
        import sentinel
        return {
            "status": "ok",
            "server": "inland-water",
            "capabilities": ["inland-water"],
            # False here only means no new retrieval: the inventory, the
            # stored history, suitability and the floaters all still answer.
            "sentinel_configured": sentinel.configured(),
        }

    return app


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=int(os.environ.get("IW_PORT", "8805")))
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()

    loaded = load_env()
    if loaded:
        print("[inland-water] env loaded: %s" % ", ".join(sorted(set(loaded))), flush=True)

    import uvicorn
    import sentinel
    # Say it here rather than leave it to be discovered in the browser as a
    # 503 on the first retrieval. False is legitimate - the inventory, the
    # stored history, suitability and the floaters all work without it - so
    # this is a notice, not a failure to start.
    print("[inland-water] sentinel_configured=%s%s" % (
        sentinel.configured(),
        "" if sentinel.configured() else
        "  (set SH_CLIENT_ID / SH_CLIENT_SECRET, or point IW_ENV_FILE at the "
        "file holding them, for Sentinel-2 retrieval)"), flush=True)
    print(f"[inland-water] serving on http://{args.host}:{args.port}", flush=True)
    uvicorn.run(build_app(), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
