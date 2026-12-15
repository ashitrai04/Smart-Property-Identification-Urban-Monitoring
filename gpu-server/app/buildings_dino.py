"""The satellite building model, as a resident service.

Same shape as roadnet.py and landcover.py - lazy load, a /health that says
whether the weights are really in memory, a /reload that is a file copy plus
one POST - so anything that knows how to drive those knows how to drive this.

What it is FOR is narrower than those two, and worth stating. This module
does not own a map product of its own. It supplies one channel to the
land-cover model: P(building). Land cover's own building class and this one
were scored against the same held-out labels on the same ground, and this
one wins, so land cover asks this module for that class and keeps its own
answer for the other eight. See landcover._compose.

Held-out 2026 test cells (the training team's own split and labels), 0.68
km2, 1,629 labelled buildings, scored as pixels on the 30 cm grid:

    land-cover's own building class   IoU 0.537   P 0.622  R 0.796  F1 0.699
    this model                        IoU 0.560   P 0.641  R 0.817  F1 0.718
    land cover with this channel      IoU 0.570   P 0.636  R 0.845  F1 0.726

The composition beating the specialist alone is not a rounding artefact and
is the reason this is a channel swap rather than a replacement: where this
model is unsure, land cover's eight-way opinion is still worth having.
"""
import os
import sys
import threading
import time

import cv2
import numpy as np
import torch
from fastapi import APIRouter, HTTPException

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.dirname(os.path.abspath(__file__)) not in sys.path:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import buildings_dino_arch as arch  # noqa: E402

router = APIRouter(prefix="/buildings-dino", tags=["buildings-dino"])

WEIGHT_DIR = os.environ.get("BUILDINGS_DINO_DIR") or os.path.join(
    HERE, "weights", "buildings_dino")
WEIGHTS = os.environ.get("BUILDINGS_DINO_WEIGHTS") or os.path.join(
    WEIGHT_DIR, "sat_v2.pt")
PARAMS_FILE = os.path.join(WEIGHT_DIR, "instance_params.json")
DEVICE = os.environ.get("SEG_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")

# Below this the file is truncated rather than merely a different build:
# a ViT-L + UPerNet at fp32 is ~632 MB.
MIN_BYTES = 500_000_000

# Horizontal-flip test-time augmentation: a second forward pass for a small
# gain. On by default, as the training scripts run it; land cover passes
# tta=False because there this model supplies one channel of nine and the
# second pass is not worth doubling a job for.
TTA = os.environ.get("BUILDINGS_DINO_TTA", "1").strip().lower() not in (
    "0", "false", "no")

# Tiles per forward pass. The default suits a 6 GB card with land cover and
# the road model resident beside this one; a 4 GB host should drop it to 1,
# or turn this channel off entirely with LANDCOVER_SPECIALISTS=road.
BATCH = max(1, int(os.environ.get("BUILDINGS_DINO_BATCH", str(arch.BATCH))))

CLASSES = arch.CLASSES
RES = arch.RES

_model = None
_lock = threading.Lock()          # replaced with the shared GPU lock in main
LOAD_INFO = {"loaded": False, "weights": WEIGHTS, "device": DEVICE}


def _params():
    """Instance thresholds swept against held-out labels, beside the weights."""
    import json
    P = dict(arch.DEFAULTS)
    if os.path.exists(PARAMS_FILE):
        try:
            P.update(json.load(open(PARAMS_FILE)))
        except (OSError, ValueError) as e:
            print(f"[buildings-dino] {PARAMS_FILE} unreadable ({e}); using defaults",
                  flush=True)
    return P


PARAMS = _params()


def available():
    """Is there a usable checkpoint? Asked before load, so land cover can
    fall back to its own building class instead of failing a whole job."""
    try:
        return os.path.exists(WEIGHTS) and os.path.getsize(WEIGHTS) >= MIN_BYTES
    except OSError:
        return False


def _load():
    global _model
    if _model is not None:
        return _model
    with _lock:
        if _model is not None:
            return _model
        if not os.path.exists(WEIGHTS):
            raise HTTPException(503, f"building model weights not found at {WEIGHTS}")
        size = os.path.getsize(WEIGHTS)
        if size < MIN_BYTES:
            raise HTTPException(503,
                f"building model weights at {WEIGHTS} are {size/1e6:.0f} MB, below "
                f"the {MIN_BYTES/1e6:.0f} MB floor for this checkpoint, so this copy "
                f"is incomplete. Delete it and copy it again.")
        print(f"[buildings-dino] loading {WEIGHTS} on {DEVICE}…", flush=True)
        t0 = time.time()
        try:
            m, info = arch.load(WEIGHTS, DEVICE)
        except RuntimeError as e:
            raise HTTPException(503, str(e)) from e
        except ModuleNotFoundError as e:
            raise HTTPException(503,
                f"the building model needs the '{e.name}' package, which is not "
                f"installed in the interpreter this server runs under "
                f"({sys.executable}). Run SETUP SERVER.bat once on this machine, "
                f"or: pip install {e.name}") from e
        _model = m
        LOAD_INFO.update(info, loaded=True, weights=WEIGHTS, device=DEVICE,
                         seconds=round(time.time() - t0, 1),
                         mtime=os.path.getmtime(WEIGHTS), params=PARAMS)
        print(f"[buildings-dino] ready — {info['tensors']} tensors in "
              f"{LOAD_INFO['seconds']}s (epoch {info.get('epoch')}, "
              f"val F1 {info.get('val_f1')})", flush=True)
        return _model


def probabilities(rgb, gsd=None, tta=None):
    """RGB uint8 -> float32 [3, H, W] on the SAME grid it was handed.

    `gsd` is the metres per pixel of `rgb`. The model is trained at 30 cm
    and has no internal rescale, so anything else is resampled to 30 cm on
    the way in and the answer is resampled back on the way out. Getting
    this wrong is silent: the model loads, runs, and finds a fraction of
    the buildings.
    """
    m = _load()
    h, w = rgb.shape[:2]
    g = float(gsd or RES)
    scale = g / RES
    if abs(scale - 1.0) > 0.05:
        th, tw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
        # INTER_AREA downsamples without aliasing; going finer needs INTER_CUBIC.
        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
        small = cv2.resize(rgb, (tw, th), interpolation=interp)
        q = arch.predict(m, np.ascontiguousarray(small), device=DEVICE,
                         batch=BATCH, tta=TTA if tta is None else bool(tta))
        return np.stack([cv2.resize(q[i], (w, h), interpolation=cv2.INTER_LINEAR)
                         for i in range(q.shape[0])])
    return arch.predict(m, np.ascontiguousarray(rgb), device=DEVICE,
                        batch=BATCH, tta=TTA if tta is None else bool(tta))


def building_prob(rgb, gsd=None, tta=None):
    """P(building) on the grid `rgb` was handed, for the land-cover swap."""
    return arch.building_prob(probabilities(rgb, gsd, tta), PARAMS)


@router.get("/health")
def health():
    present = available()
    return {
        "ok": present,
        "weights": os.path.basename(WEIGHTS),
        "weights_present": present,
        "weights_mb": round(os.path.getsize(WEIGHTS) / 1e6, 1) if present else None,
        "device": DEVICE,
        "classes": CLASSES,
        "native_gsd_m": RES,
        "batch": BATCH,
        "tta": TTA,
        "instance_params": PARAMS,
        "load": LOAD_INFO,
        "role": "supplies the building class to the land-cover model",
    }


@router.post("/reload")
def reload_weights():
    """Drop the resident copy so the next call picks up a new file."""
    global _model, PARAMS
    _model = None
    LOAD_INFO.update(loaded=False)
    PARAMS = _params()
    present = available()
    return {"reloaded": True, "weights": WEIGHTS, "present": present,
            "mtime": os.path.getmtime(WEIGHTS) if present else None,
            "params": PARAMS}
