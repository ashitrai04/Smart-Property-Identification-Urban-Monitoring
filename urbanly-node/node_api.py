"""The peer service: what one laptop tells another about itself.

Every machine running Urbanly starts one of these. It answers two questions
and nothing else:

    GET /node/status           what I am, what I have, how fresh it is
    GET /node/file?...         give me that one file

That is deliberately the whole surface. Sync is then a comparison of two
manifests and a series of ordinary downloads, which is something you can
follow in a log and interrupt without leaving anything half-written.

Rasters are listed but never offered for transfer. The Ongole orthomosaic is
42.7 GB; copying it between laptops over a tunnel is slower than re-flying the
survey, and both machines already hold it. What actually changes day to day is
the model checkpoint and the vector layers, and those are small.
"""
import hashlib
import os
import platform
import socket
import sys
import time
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.responses import FileResponse

import config

app = FastAPI(title="Urbanly node", version="1.0")

RASTER = {".tif", ".tiff", ".vrt", ".img", ".jp2"}
VECTOR = {".gpkg", ".geojson", ".json", ".shp", ".csv"}
WEIGHT = {".pth", ".pt", ".onnx", ".safetensors"}
# Folders under the weights root that are caches rather than this
# platform's own checkpoints, and are never offered to a peer.
WEIGHT_SKIP_DIRS = {"hf", "hub", ".cache"}


def require_key(x_api_key: str = Header(default="")):
    if config.API_KEY and x_api_key != config.API_KEY:
        raise HTTPException(401, "bad or missing X-API-Key")
    return True


def quick_hash(p: Path, cap: int = 4 << 20) -> str:
    """Size plus the head and tail of the file.

    A full hash of 1.5 GB of weights costs seconds on every status call, and
    this is for deciding whether two files differ, not for proving one is
    untampered. Size plus both ends catches every realistic case: a re-trained
    checkpoint, a re-exported layer, a truncated copy.
    """
    h = hashlib.sha256()
    size = p.stat().st_size
    h.update(str(size).encode())
    with open(p, "rb") as fh:
        h.update(fh.read(cap))
        if size > 2 * cap:
            fh.seek(-cap, os.SEEK_END)
            h.update(fh.read(cap))
    return h.hexdigest()[:16]


def describe(p: Path, root: Path, kind: str) -> dict:
    st = p.stat()
    return {
        "name": str(p.relative_to(root)).replace(os.sep, "/"),
        "kind": kind,
        "bytes": st.st_size,
        "mtime": int(st.st_mtime),
        "fingerprint": quick_hash(p),
    }


def manifest() -> dict:
    """Everything this node holds that is worth comparing with a peer."""
    out = {"layers": [], "weights": [], "rasters": []}

    data = config.DATA_DIR
    if data.exists():
        for p in sorted(data.rglob("*")):
            if not p.is_file() or any(part.startswith("_") for part in
                                      p.relative_to(data).parts[:-1]):
                continue
            ext = p.suffix.lower()
            if ext in VECTOR and p.stat().st_size <= config.MAX_SYNC_BYTES:
                out["layers"].append(describe(p, data, "layer"))
            elif ext in RASTER:
                # Listed so a peer can see coverage, never offered for transfer.
                st = p.stat()
                out["rasters"].append({"name": p.name, "bytes": st.st_size,
                                       "mtime": int(st.st_mtime)})

    w = config.WEIGHTS_DIR
    if w.exists():
        # rglob, not iterdir: half the weights this platform runs live in
        # subfolders - the satellite checkpoint under bldgchange/, SAM 2.1
        # under sam2/, land cover and the building model under their own -
        # and a listing of the top level alone silently offered none of
        # them. A peer syncing from this node got the drone checkpoints and
        # quietly stayed on an old satellite one, with nothing in the sync
        # report to say a file had been skipped.
        #
        # describe() already names them relative to the weights root, and
        # /node/file resolves that name against the same root after
        # matching it in this manifest, so a nested name cannot walk
        # anywhere a flat one could not.
        for p in sorted(w.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in WEIGHT:
                continue
            # Not the HuggingFace cache. It is 1.6 GB of files any node can
            # fetch from the hub itself, under paths naming a snapshot hash
            # that means nothing on another machine - syncing it would
            # triple the transfer to move something neither node needs
            # moved.
            if WEIGHT_SKIP_DIRS & set(p.relative_to(w).parts[:-1]):
                continue
            out["weights"].append(describe(p, w, "weight"))
    return out


def gpu_info() -> dict:
    try:
        import torch
    except ImportError:
        # Not the same thing as having no graphics card, and saying so saved
        # someone concluding their RTX 3050 had vanished.
        return {"available": False, "device": "no-pytorch",
                "reason": "PyTorch is not installed on this machine yet"}
    try:
        if not torch.cuda.is_available():
            return {"available": False, "device": "cpu",
                    "reason": "PyTorch is installed but cannot see a usable card"}
        i = torch.cuda.current_device()
        free, total = torch.cuda.mem_get_info(i)
        return {"available": True, "device": f"cuda:{i}",
                "name": torch.cuda.get_device_name(i),
                "free_gb": round(free / 1e9, 2), "total_gb": round(total / 1e9, 2)}
    except Exception as e:
        return {"available": False, "device": "unknown", "error": str(e)[:120]}


def lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


@app.get("/node/status")
def status(full: bool = Query(True), x_api_key: str = Header(default="")):
    """What this machine is and what it holds.

    Open without a key, but reduced: a peer deciding whether to sync needs the
    manifest, while anything that merely wants to know the node is alive does
    not need a list of its files.
    """
    trusted = (not config.API_KEY) or x_api_key == config.API_KEY
    g = gpu_info()
    out = {
        "node": config.NODE_NAME,
        "host": platform.node(),
        "lan_url": f"http://{lan_ip()}:{config.NODE_PORT}",
        "gpu": g,
        "time": int(time.time()),
        "authenticated": trusted,
    }
    if not trusted:
        return out
    m = manifest()
    out["data_dir"] = str(config.DATA_DIR)
    out["weights_dir"] = str(config.WEIGHTS_DIR)
    out["counts"] = {k: len(v) for k, v in m.items()}
    out["bytes"] = {k: sum(x["bytes"] for x in v) for k, v in m.items()}
    if full:
        out["manifest"] = m
    return out


@app.get("/node/file")
def get_file(kind: str, name: str, x_api_key: str = Header(default="")):
    """Serve one layer or one weight file.

    `name` is matched against the manifest rather than joined onto a path, so a
    request cannot walk out of the data directory however it is spelled.
    """
    require_key(x_api_key)
    if kind not in ("layer", "weight"):
        raise HTTPException(400, "kind must be 'layer' or 'weight'")
    m = manifest()
    entries = m["layers"] if kind == "layer" else m["weights"]
    hit = next((e for e in entries if e["name"] == name), None)
    if hit is None:
        raise HTTPException(404, f"no {kind} called {name!r} on this node")
    root = config.DATA_DIR if kind == "layer" else config.WEIGHTS_DIR
    path = root / hit["name"]
    if not path.is_file():
        raise HTTPException(404, "file vanished between listing and request")
    return FileResponse(path, filename=path.name,
                        media_type="application/octet-stream")


# --------------------------------------------------------------------------
# Remote maintenance: pull the code and restart the model server.
#
# This executes code on the machine, so it is locked down harder than
# anything above. Three conditions, all required:
#
#   1. UN_ALLOW_REMOTE_ADMIN=1 must be set on that node. Off by default, so
#      no node gains a remote-restart button merely by being updated.
#   2. UN_API_KEY must be set AND match. /node/status degrades politely
#      without a key; these refuse outright - this repository is public and
#      every node is reachable through a public tunnel.
#   3. Nothing from the request reaches a shell. The branch and remote are
#      fixed, git runs as an argument list with shell=False, and there is no
#      parameter a caller can supply at all.
#
# It exists because the alternative - pasting a pull and a restart into a
# notebook on the serving machine for every change - is where today's wasted
# runs came from: twice, measured results turned out to be stale code that
# had never been reloaded.
# --------------------------------------------------------------------------
ALLOW_ADMIN = os.environ.get("UN_ALLOW_REMOTE_ADMIN", "") == "1"
MODEL_PORT = int(os.environ.get("UN_MODEL_PORT", "8800"))


def require_admin(x_api_key: str):
    if not ALLOW_ADMIN:
        raise HTTPException(
            403, "remote admin is off on this node; set UN_ALLOW_REMOTE_ADMIN=1 "
                 "and restart the node service to enable it")
    if not config.API_KEY:
        raise HTTPException(
            403, "remote admin needs UN_API_KEY set on this node")
    if x_api_key != config.API_KEY:
        raise HTTPException(401, "bad or missing X-API-Key")
    return True


def _git(*args, timeout=180):
    import subprocess
    r = subprocess.run(["git"] + list(args), cwd=str(config.REPO),
                       capture_output=True, text=True, timeout=timeout)
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def _model_procs():
    """The model server processes started from THIS checkout.

    Matched on the command line and the working directory together. On a
    shared GPU box another user may well be running their own uvicorn, and
    this must never touch it - the cwd check is what makes that safe.
    """
    import subprocess
    out = []
    want = str(config.GPU_SERVER_DIR.resolve())
    try:
        ps = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True,
                            text=True, timeout=20).stdout
    except Exception:
        return out
    for line in ps.splitlines()[1:]:
        line = line.strip()
        if not line:
            continue
        pid, _, args = line.partition(" ")
        if "uvicorn" not in args or "main:app" not in args:
            continue
        try:
            cwd = os.readlink(f"/proc/{int(pid)}/cwd")
        except Exception:
            continue
        if os.path.realpath(cwd) == os.path.realpath(want):
            out.append((int(pid), args.strip(), cwd))
    return out


@app.get("/node/code")
def code_state(x_api_key: str = Header(default="")):
    """Which commit this checkout is on, and which one the server is running.

    The second is the one that matters and the one nothing else reports: a
    pulled checkout whose server has not been restarted still answers every
    request with the old code, and looks identical from outside.
    """
    require_admin(x_api_key)
    _, head = _git("log", "--oneline", "-1")
    _, branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    procs = _model_procs()
    started = []
    for pid, args, cwd in procs:
        try:
            started.append({"pid": pid, "cwd": cwd,
                            "started": os.path.getmtime(f"/proc/{pid}")})
        except Exception:
            started.append({"pid": pid, "cwd": cwd, "started": None})
    return {"repo": str(config.REPO), "branch": branch.strip(),
            "head": head.strip(), "model_server": started}


@app.post("/node/update")
def update(x_api_key: str = Header(default="")):
    """git pull --ff-only origin main. Nothing else, no arguments."""
    require_admin(x_api_key)
    _, before = _git("rev-parse", "HEAD")
    rc, out = _git("pull", "--ff-only", "origin", "main")
    _, after = _git("rev-parse", "HEAD")
    _, head = _git("log", "--oneline", "-1")
    return {"ok": rc == 0, "before": before.strip(), "after": after.strip(),
            "changed": before.strip() != after.strip(),
            "head": head.strip(), "output": out[-4000:]}


@app.post("/node/restart-models")
def restart_models(x_api_key: str = Header(default="")):
    """Stop this checkout's model server and start it again.

    Started detached, with the same working directory and environment this
    service has, so it survives the request that spawned it and does not die
    with the notebook or terminal anyone happens to be using.
    """
    require_admin(x_api_key)
    import signal
    import subprocess
    killed = []
    for pid, args, _cwd in _model_procs():
        try:
            os.kill(pid, signal.SIGTERM)
            killed.append({"pid": pid, "args": args})
        except Exception as e:
            killed.append({"pid": pid, "error": str(e)})
    for _ in range(30):
        if not _model_procs():
            break
        time.sleep(1)
    still = [p for p, _a, _c in _model_procs()]
    for pid in still:
        try:
            os.kill(pid, signal.SIGKILL)
        except Exception:
            pass
    if still:
        time.sleep(2)

    venv = config.GPU_SERVER_DIR / ".venv" / "bin" / "python"
    python = str(venv) if venv.is_file() else sys.executable
    log = Path(os.environ.get("UN_MODEL_LOG",
                              str(config.REPO / "urbanly-node" / "logs"
                                  / "Urbanly__models.log")))
    log.parent.mkdir(parents=True, exist_ok=True)
    fh = open(log, "ab", buffering=0)
    proc = subprocess.Popen(
        [python, "-u", "-m", "uvicorn", "main:app", "--app-dir", "app",
         "--host", "0.0.0.0", "--port", str(MODEL_PORT)],
        cwd=str(config.GPU_SERVER_DIR), stdout=fh, stderr=fh,
        env=dict(os.environ), start_new_session=True)

    ready, detail = False, ""
    import urllib.error
    import urllib.request
    for _ in range(90):
        time.sleep(2)
        if proc.poll() is not None:
            detail = f"the server exited with code {proc.returncode}"
            break
        try:
            with urllib.request.urlopen(
                    f"http://127.0.0.1:{MODEL_PORT}/api/health", timeout=4) as r:
                if r.status == 200:
                    ready = True
                    break
        except Exception as e:
            detail = str(e)
    _, head = _git("log", "--oneline", "-1")
    return {"stopped": killed, "pid": proc.pid, "ready": ready,
            "head": head.strip(), "log": str(log),
            "detail": "" if ready else detail}
