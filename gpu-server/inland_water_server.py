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
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "app"))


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

    import uvicorn
    print(f"[inland-water] serving on http://{args.host}:{args.port}", flush=True)
    uvicorn.run(build_app(), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
