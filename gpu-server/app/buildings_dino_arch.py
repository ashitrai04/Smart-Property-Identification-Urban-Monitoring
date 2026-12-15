"""Satellite building model: the road model's body under a 3-class head.

This is not a new architecture. It is `roadnet_arch.DinoRoad` with the final
1x1 convolution widened from 1 channel to 3, which is exactly how it was
trained - the training script initialises from the road checkpoint and
replaces only the last layer. Subclassing rather than copying is deliberate:
the body is 437 of the 439 tensors, and two copies of a ViT-L + UPerNet
definition that must stay byte-identical is a bug waiting to happen. The
checkpoint loads with nothing missing and nothing unexpected, which is the
only proof that matters that this is the model the weights were trained in.

The three classes are `background`, `building`, `building_edge`, where the
edge is a 1 m band on both sides of every outline. The edge class is what
separates two houses that share a wall: the training target is the gap, not
the roof, so a terrace comes out as separate buildings instead of one blob.

Input contract, from the training script and NOT the same as the road model:
an RGB tile at **30 cm** is scaled to (rgb/255 - 0.5) / 0.25 and handed in
NCHW at 512 px. The road model is fed 15 cm and halves it internally; this
one is fed 30 cm directly. Feed it 15 cm and it loads perfectly and finds
half the buildings, which is the failure this paragraph exists to prevent.

`make_instances` and `to_polygons` are the project's own tuning code
(tune_buildings.py), unchanged in behaviour. The thresholds live beside the
checkpoint in instance_params.json because they were swept against held-out
labels, not chosen.
"""
import numpy as np
import torch
import torch.nn as nn
from scipy import ndimage as ndi

import roadnet_arch as ra

# The ground sample distance this model is fed. Unlike the road model, there
# is no internal rescale: the pixels it sees are the pixels it is given.
RES = 0.30
TIMM_ID = ra.TIMM_ID
CLASSES = ["background", "building", "building_edge"]

# The sweep's starting point. Anything in instance_params.json beside the
# checkpoint overrides these, and for sat_v2 most of them do.
DEFAULTS = dict(t_b=0.5, t_c=0.5, grow=5, min_core=8, orphans=1, shrink=0,
                rect=0.80, simp=0.5, min_area=6.0, use_c=1)


class DinoBuild(ra.DinoRoad):
    """The road body, 3-class head."""

    def __init__(self, enc, ch=256, ncls=3):
        super().__init__(enc, ch)
        self.cls = nn.Conv2d(64, ncls, 1)


def build(timm_id=TIMM_ID):
    import timm
    enc = timm.create_model(timm_id, pretrained=False, dynamic_img_size=True)
    return DinoBuild(enc)


def load(path, device="cpu"):
    """Build and load strictly; a partial match is a failure, not a warning.

    `weights_only=True` is kept on. The checkpoint stores its validation
    scores as numpy scalars, so the three numpy globals that implies are
    allow-listed explicitly rather than opening the file to arbitrary
    pickles - the weights arrive over a chat app and are not to be trusted
    with code execution.
    """
    import numpy as _np
    allow = [_np._core.multiarray.scalar, _np.dtype]
    for name in ("Float64DType", "Int64DType", "Float32DType"):
        t = getattr(_np.dtypes, name, None)
        if t is not None:
            allow.append(t)
    with torch.serialization.safe_globals(allow):
        ck = torch.load(path, map_location="cpu", weights_only=True)
    sd = ck.get("model", ck)
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    net = build(ck.get("timm_id") or TIMM_ID)
    missing, unexpected = net.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.endswith(("mean", "std"))]
    if missing or unexpected:
        raise RuntimeError(
            "building weights do not match this architecture: "
            f"{len(missing)} missing, {len(unexpected)} unexpected "
            f"({missing[:3]} / {unexpected[:3]})")
    net.float().eval().to(device)
    val = ck.get("val") or {}
    return net, {"loaded": True, "tensors": len(sd), "epoch": ck.get("epoch"),
                 "classes": ck.get("classes") or CLASSES,
                 "val_f1": float(val["f1"]) if "f1" in val else None,
                 "val_iou": float(val["iou"]) if "iou" in val else None,
                 "timm_id": ck.get("timm_id")}


# ── inference ────────────────────────────────────────────────────────────
# The training script's own sliding window: 512 px tiles at 30 cm, stride
# 384, blended with a pyramid ramp clipped at 96 px, and horizontal-flip TTA.
TILE = 512
STRIDE = 384
BATCH = 4

_ramp = {}


def _ramp_for(t):
    if t not in _ramp:
        r = np.minimum(np.arange(t) + 1, t - np.arange(t)).astype(np.float32)
        _ramp[t] = np.minimum.outer(r, r).clip(max=96) / 96
    return _ramp[t]


@torch.no_grad()
def predict(net, img, tile=TILE, stride=STRIDE, batch=BATCH, tta=True,
            device=None):
    """RGB uint8 at 30 cm -> float32 [3, H, W] softmax probabilities."""
    device = device or next(net.parameters()).device
    h, w = img.shape[:2]
    if h < tile or w < tile:
        img = np.pad(img, ((0, max(0, tile - h)), (0, max(0, tile - w)), (0, 0)))
    Hh, Ww = img.shape[:2]
    acc = np.zeros((3, Hh, Ww), np.float32)
    wsum = np.zeros((Hh, Ww), np.float32)
    ramp = _ramp_for(tile)

    ys = list(range(0, max(1, Hh - tile + 1), stride))
    xs = list(range(0, max(1, Ww - tile + 1), stride))
    if ys[-1] + tile < Hh:
        ys.append(Hh - tile)
    if xs[-1] + tile < Ww:
        xs.append(Ww - tile)
    # An all-black tile is nodata, not background: skipping it saves the
    # forward pass and leaves wsum at zero, which the caller reads as "no
    # opinion" rather than "confidently background".
    pos = [(y, x) for y in ys for x in xs if img[y:y + tile, x:x + tile].any()]

    use_amp = torch.device(device).type == "cuda"
    for k in range(0, len(pos), batch):
        pp = pos[k:k + batch]
        xb = torch.from_numpy(np.stack([
            ((img[y:y + tile, x:x + tile].astype(np.float32) / 255 - 0.5) / 0.25
             ).transpose(2, 0, 1) for y, x in pp])).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            pr = net(xb).float().softmax(1)
            if tta:
                pr = (pr + net(xb.flip(-1)).float().softmax(1).flip(-1)) / 2
        for (y, x), q in zip(pp, pr.cpu().numpy()):
            acc[:, y:y + tile, x:x + tile] += q * ramp
            wsum[y:y + tile, x:x + tile] += ramp
    out = acc / np.maximum(wsum, 1e-6)
    return out[:, :h, :w]


def building_prob(q, params=None):
    """The one number land cover wants: P(this pixel is a building).

    `use_c` decides whether the edge band counts as building. It is 1 for
    the shipped checkpoint: the edge is the 1 m band straddling the outline,
    so half of it is roof, and excluding it shrinks every footprint by half
    a metre all round. Measured on the held-out 2026 cells, including it is
    worth 0.077 IoU (0.560 against 0.483).
    """
    P = dict(DEFAULTS, **(params or {}))
    return (q[1] + q[2]) if P.get("use_c", 1) else q[1]


# ── instances (tune_buildings.py, behaviour unchanged) ───────────────────
def make_instances(q, P, res=RES):
    """q: [3, H, W] probabilities -> int32 building ids, 0 = none."""
    from skimage.segmentation import expand_labels
    bld = ((q[1] + q[2]) if P.get("use_c", 1) else q[1]) > P["t_b"]
    core = (q[1] > P["t_c"]) & bld
    lab, n = ndi.label(core)
    if n:
        sz = np.bincount(lab.ravel())
        tiny = sz < P["min_core"]
        tiny[0] = False
        lab[tiny[lab]] = 0
    # Every building pixel joins its nearest core, so two roofs that touch
    # are split along the gap between their cores rather than merged.
    lab = expand_labels(lab, distance=P["grow"]) * bld
    if P["orphans"]:
        rest, m = ndi.label(bld & (lab == 0))
        nxt = lab.max() + 1
        for i, sl in enumerate(ndi.find_objects(rest), 1):
            if sl is None:
                continue
            r = rest[sl] == i
            a = r.sum()
            if a < P["min_area"] / res ** 2:
                continue
            filled = ndi.binary_fill_holes(r).sum()
            if filled > 1.3 * a or a < 0.45 * r.size:
                continue                      # a ring or a sliver, not a roof
            lab[sl][r] = nxt
            nxt += 1
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        if sl is None:
            continue
        r = lab[sl] == i
        f = ndi.binary_fill_holes(r) & (lab[sl] == 0)
        lab[sl][f] = i
    if P["shrink"]:
        k = 2 * P["shrink"] + 1
        keep = ((ndi.minimum_filter(lab, k) == lab)
                & (ndi.maximum_filter(lab, k) == lab))
        lab = lab * keep
    sz = np.bincount(lab.ravel())
    small = sz < P["min_area"] / res ** 2
    small[0] = False
    lab[small[lab]] = 0
    return lab.astype(np.int32)


def to_polygons(lab, transform, P, res=RES):
    """building ids -> {id: straightened polygon}."""
    from rasterio.features import shapes
    from shapely.geometry import Polygon, shape

    parts = {}
    for g, v in shapes(lab, mask=lab > 0, transform=transform):
        parts.setdefault(int(v), []).append(shape(g))
    out = {}
    for v, gs in parts.items():
        poly = max(gs, key=lambda g: g.area)
        poly = Polygon(poly.exterior).buffer(0)
        if poly.is_empty:
            continue
        rect = poly.minimum_rotated_rectangle
        if P["rect"] <= 1 and rect.area > 0 and poly.area / rect.area >= P["rect"]:
            g = rect                          # near-rectangular: square it up
        else:
            g = poly.simplify(P["simp"], preserve_topology=True)
        if not g.is_empty and g.area >= P["min_area"]:
            out[v] = g
    return out
