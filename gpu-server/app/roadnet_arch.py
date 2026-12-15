"""Road extraction: DINOv3 ViT-L/16 (SAT-493M) under a UPerNet head.

Copied from the project's own training/inference script `ortho_roads.py`
rather than reconstructed from the weights. The previous module in this slot
was a reconstruction, and its docstring listed four details the checkpoint
could not pin down - which blocks are tapped, whether the encoder's final
LayerNorm is applied, what the parameter-free rescale entries do, and whether
the detail branch sees the normalized tensor. The script answers all four,
and disagrees with the reconstruction on one that matters: the input is
upscaled 2x before the encoder, so the ViT sees 15 cm ground sample distance
where the reconstruction fed it 30 cm.

The classes below are the script's, unchanged. The checkpoint loads with
strict=True against them - 439 of 439 tensors, nothing missing, nothing
unexpected - which is the only proof that matters that this is the model the
weights were trained in.

Input contract, also from the script: an RGB tile is resampled to half size
(1024 px at 15 cm becomes 512 px at 30 cm), scaled to (rgb/255 - 0.5) / 0.25,
and handed in NCHW. The model undoes that scaling internally and applies the
SAT-493M statistics, then upscales 2x. Feed it anything else and it loads
perfectly and predicts very little, which is the failure mode this comment
exists to prevent.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# The ground sample distance the post-processing measures in, when a caller
# does not say otherwise. The geometry stage works in pixels, so whatever
# resolution a raster is read at has to be passed along with it.
RES = 0.15
# What the model itself sees, always, whatever the imagery is. ortho_roads.py:
# "the model sees every tile at 30 cm", which is why the 15 cm drone ortho is
# halved before the network and 30 cm satellite is not touched.
MODEL_RES = 0.30
TIMM_ID = "vit_large_patch16_dinov3.sat493m"

SAT_MEAN, SAT_STD, UPSCALE = (0.430, 0.411, 0.296), (0.213, 0.156, 0.143), 2


class UperNetHead(nn.Module):
    def __init__(self, cin, ch=256, scales=(1, 2, 3, 6)):
        super().__init__()
        self.rescale = nn.ModuleList([nn.Sequential(nn.ConvTranspose2d(cin, cin // 2, 2, 2), nn.BatchNorm2d(cin // 2), nn.GELU()),
                                      nn.Identity(), nn.MaxPool2d(2), nn.MaxPool2d(4)])
        ins = [cin // 2, cin, cin, cin]
        self.lat = nn.ModuleList([nn.Sequential(nn.Conv2d(c, ch, 1), nn.BatchNorm2d(ch), nn.ReLU()) for c in ins[:-1]])
        self.ppm = nn.ModuleList([nn.Sequential(nn.AdaptiveAvgPool2d(s), nn.Conv2d(ins[-1], ch, 1), nn.BatchNorm2d(ch), nn.ReLU()) for s in scales])
        self.bottleneck = nn.Sequential(nn.Conv2d(ins[-1] + len(scales) * ch, ch, 3, padding=1), nn.BatchNorm2d(ch), nn.ReLU())
        self.fpn = nn.ModuleList([nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1), nn.BatchNorm2d(ch), nn.ReLU()) for _ in ins[:-1]])
        self.fuse = nn.Sequential(nn.Conv2d(4 * ch, ch, 3, padding=1), nn.BatchNorm2d(ch), nn.ReLU())
    def forward(self, feats):
        xs = [m(f) for m, f in zip(self.rescale, feats)]
        top = xs[-1]
        p = self.bottleneck(torch.cat([top] + [F.interpolate(m(top), top.shape[-2:], mode="bilinear", align_corners=False) for m in self.ppm], 1))
        lat = [l(x) for l, x in zip(self.lat, xs[:-1])] + [p]
        for i in range(len(lat) - 1, 0, -1):
            lat[i - 1] = lat[i - 1] + F.interpolate(lat[i], lat[i - 1].shape[-2:], mode="bilinear", align_corners=False)
        outs = [f(l) for f, l in zip(self.fpn, lat[:-1])] + [lat[-1]]
        outs = [outs[0]] + [F.interpolate(o, outs[0].shape[-2:], mode="bilinear", align_corners=False) for o in outs[1:]]
        return self.fuse(torch.cat(outs, 1))


class DinoRoad(nn.Module):
    def __init__(self, enc, ch=256):
        super().__init__()
        self.enc = enc
        nl = len(enc.blocks); self.layers = [nl // 4 - 1, nl // 2 - 1, 3 * nl // 4 - 1, nl - 1]
        self.head = UperNetHead(enc.embed_dim, ch)
        self.detail = nn.Sequential(nn.Conv2d(3, 32, 3, 2, 1), nn.BatchNorm2d(32), nn.ReLU(),
                                    nn.Conv2d(32, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.ReLU())
        self.mix = nn.Sequential(nn.Conv2d(ch + 64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
                                 nn.Conv2d(128, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU())
        self.cls = nn.Conv2d(64, 1, 1)
        self.register_buffer("mean", torch.tensor(SAT_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(SAT_STD).view(1, 3, 1, 1), persistent=False)
    def forward(self, x):
        H, W = x.shape[-2:]
        rgb = (x[:, :3].float() * 0.25 + 0.5 - self.mean) / self.std
        big = F.interpolate(rgb, scale_factor=UPSCALE, mode="bilinear", align_corners=False)
        feats = self.enc.forward_intermediates(big, indices=self.layers, output_fmt="NCHW", intermediates_only=True, norm=True)
        f = self.head(feats); d = self.detail(rgb)
        f = F.interpolate(f, d.shape[-2:], mode="bilinear", align_corners=False)
        return F.interpolate(self.cls(self.mix(torch.cat([f, d], 1))), (H, W), mode="bilinear", align_corners=False)


# ── building and loading ──────────────────────────────────────────────────
def build(timm_id=TIMM_ID):
    """The model the checkpoint was trained in, with no weights loaded."""
    import timm
    enc = timm.create_model(timm_id, pretrained=False, dynamic_img_size=True)
    return DinoRoad(enc)


def load(path, device="cpu", half=False):
    """Build and load strictly. A partial match is treated as a failure.

    The model stays in float32 and precision is handled by autocast at
    inference, which is what the training script does. Halving the weights
    does not work here and fails in a confusing place: `forward` calls
    `.float()` on the input before normalising, so a half-precision weight
    then meets a float32 activation inside the patch embedding and torch
    complains about the bias dtype, several frames away from the cause.

    `mean` and `std` are registered non-persistent, so they are absent from
    the checkpoint by design and are not counted as missing. Everything else
    must match: a head that quietly tolerates missing tensors is how a
    mismatched pair ends up predicting confident nonsense.
    """
    ck = torch.load(path, map_location="cpu", weights_only=True)
    sd = ck.get("model", ck)
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    net = build(ck.get("timm_id") or TIMM_ID)
    missing, unexpected = net.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.endswith(("mean", "std"))]
    if missing or unexpected:
        raise RuntimeError(
            "road weights do not match this architecture: "
            f"{len(missing)} missing, {len(unexpected)} unexpected "
            f"({missing[:3]} / {unexpected[:3]})")
    net = net.half() if half else net.float()
    net.eval().to(device)
    net._half = bool(half)
    return net, {"loaded": True, "tensors": len(sd), "epoch": ck.get("epoch"),
                 "val_f1": ck.get("val_f1"), "timm_id": ck.get("timm_id"),
                 "half": bool(half)}


# ── inference ─────────────────────────────────────────────────────────────
# The script's own sliding window: a 154 m square per tile, stride 3/4 of it,
# resampled so the model always sees NET px at MODEL_RES, blended with a
# triangular ramp clipped at 128 px so the middle of a tile carries full
# weight. At 15 cm that is a 1024 px tile halved to 512; at 30 cm a 512 px
# tile passed straight through.
NET = 512
TILE = 1024
STRIDE = 768
BATCH = 8

_ramp = {}


def _ramp_for(t):
    if t not in _ramp:
        r = np.minimum(np.arange(t) + 1, t - np.arange(t)).astype(np.float32)
        _ramp[t] = np.minimum.outer(r, r).clip(max=128) / 128
    return _ramp[t]


@torch.no_grad()
def predict(net, img, tile=None, stride=None, batch=BATCH, tta=True, device=None,
            gsd=None):
    """RGB uint8 at `gsd` metres per pixel -> road probability, same shape.

    The model always sees NET px at MODEL_RES, whatever the imagery's own
    pixel size is. ortho_roads.py does this with

        FACTOR = RES / MODEL_RES            # 0.5 drone, 1.0 satellite
        tile   = round(512 / FACTOR / 32) * 32
        stride = tile * 3 // 4
        if FACTOR != 1: resize(tile -> tile * FACTOR)

    so a 15 cm drone tile is 1024 px halved to 512, and a 30 cm satellite tile
    is 512 px passed straight through. Both give the model a 154 m square.

    This used to assume 15 cm input and halve unconditionally, which was right
    for the drone ortho and wrong for everything else: a 30 cm satellite tile
    was halved to 60 cm, so the model saw roads at half the scale it was
    trained on. `gsd` is the pixel size of `img`; leave it out only when the
    caller really has resampled to RES.
    """
    import cv2
    device = device or next(net.parameters()).device
    res = float(gsd or RES)
    factor = res / MODEL_RES
    if tile is None:
        tile = max(NET, int(round(NET / factor / 32) * 32))
    if stride is None:
        stride = tile * 3 // 4
    # The encoder is a ViT with a 16 px patch, and `forward` upsamples its
    # input by UPSCALE before the patch embedding - so what the patch embed
    # actually sees is net_px * UPSCALE and that has to divide by 16, or timm
    # raises "Input height (1012) should be divisible by patch size (16)".
    #
    # At 30 cm (factor 1) and 15 cm (factor 0.5) the arithmetic landed on a
    # multiple of 16 by luck and nothing complained. The 2017 scene is 27.9
    # cm: factor 0.93, tile 544, net_px 506, upscaled 1012 - and every road
    # job on that imagery died there. Rounding to the patch grid also puts
    # the encoder back on exactly NET px in the usual cases, which is the
    # contract this model was trained to.
    _P = 16
    net_px = max(_P, int(round(tile * factor / _P)) * _P)
    H0, W0 = img.shape[:2]
    if H0 < tile or W0 < tile:                      # small edge block: pad to one tile
        img = np.pad(img, ((0, max(0, tile - H0)), (0, max(0, tile - W0)), (0, 0)))
    Hh, Ww = img.shape[:2]
    acc = np.zeros((Hh, Ww), np.float32)
    wsum = np.zeros((Hh, Ww), np.float32)
    ramp = _ramp_for(tile)

    ys = list(range(0, max(1, Hh - tile + 1), stride))
    xs = list(range(0, max(1, Ww - tile + 1), stride))
    if ys[-1] + tile < Hh: ys.append(Hh - tile)
    if xs[-1] + tile < Ww: xs.append(Ww - tile)
    pos = [(y, x) for y in ys for x in xs]

    dt = torch.float16 if getattr(net, "_half", False) else torch.float32
    use_amp = torch.device(device).type == "cuda" and not getattr(net, "_half", False)
    for k in range(0, len(pos), batch):
        pp = pos[k:k + batch]
        bat = []
        for y, x in pp:
            sm = img[y:y + tile, x:x + tile]
            if net_px != tile:
                sm = cv2.resize(sm, (net_px, net_px), interpolation=cv2.INTER_AREA)
            bat.append(((sm.astype(np.float32) / 255 - 0.5) / 0.25).transpose(2, 0, 1))
        xb = torch.from_numpy(np.stack(bat)).to(device, dtype=dt)
        # bfloat16 autocast, as the script runs it: the weights stay fp32 and
        # only the matmuls drop precision, which a ViT-L tolerates and a 6 GB
        # card needs.
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            pr = torch.sigmoid(net(xb).float())
            if tta:
                pr = (pr + torch.sigmoid(net(xb.flip(-1)).float()).flip(-1)) / 2
        pr = F.interpolate(pr, (tile, tile), mode="bilinear", align_corners=False)[:, 0]
        pr = pr.cpu().numpy()
        for (y, x), q in zip(pp, pr):
            acc[y:y + tile, x:x + tile] += q * ramp
            wsum[y:y + tile, x:x + tile] += ramp
    return (acc / np.maximum(wsum, 1e-6))[:H0, :W0]


def verify(sd):
    """Build from a state dict, reporting what did not match.

    Kept for roadnet.py's loader, which expects (model, missing, unexpected)
    and raises if either list is non-empty. `mean` and `std` are registered
    non-persistent and are absent from every checkpoint by design, so they
    are filtered out rather than reported as missing.
    """
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    net = build()
    missing, unexpected = net.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.endswith(("mean", "std"))]
    return net, missing, list(unexpected)


def is_dino_road(sd):
    """Does this state dict belong to the DINOv3 v2 road model?"""
    keys = sd.keys() if hasattr(sd, "keys") else []
    return any(k.startswith("detail.") for k in keys) and any(k.startswith("enc.") for k in keys)
