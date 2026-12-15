"""Open-plot instance segmentation — DINOv3 ViT-L/16 (SAT-493M) under Mask2Former.

Ported from the project's own training script, `train_m2f_dinov3_final.py`,
rather than inferred from the checkpoint. An earlier version of this file was
reconstructed from the weights before that script was available; the strict
load proved the architecture right, but two things about inference cannot be
read off a state dict and both were wrong:

  * the class index. "open_plot" is label 0 and no-object is 1, so the plot
    probability is softmax(...)[..., 0]. The reconstruction used index 1.
  * the score. It is not the class probability on its own but that multiplied
    by the mean mask probability inside the mask - a confident class with a
    smeared mask scores low, which is the whole point of the term.

Both now follow the training script line for line, so what runs here is what
was validated there.

Recorded validation, 52 held-out tiles of 200 m at 0.195 m/px, spatially
separate from training, 0.4 cut-off with duplicate removal, IoU >= 0.5 to
count as correct:

    recall     0.76   (476 of 625 labelled plots found)
    precision  0.63   (476 of 752 predictions match a label)
    plot F1    0.69
    pixel IoU  0.56

The project's own report notes that most of the 276 "extra" predictions sit
on vacant ground that was never labelled, so precision is likely understated.
That is their finding, recorded here so nobody quotes 0.63 as a ceiling.
"""
import numpy as np
import torch
import torch.nn as nn
from types import SimpleNamespace

# The ground sample distance the training tiles were cut at. Imagery is
# resampled to this before inference whatever it arrives as: the model has
# only ever seen plots at this scale, and a plot is defined by its size.
WORK_GSD = 0.195
TILE = 1024
LAYERS = (5, 11, 17, 23)
OUT_CH = (192, 384, 768, 1536)
EMB = 1024

# DINOv3 SAT-493M normalisation — not the ImageNet numbers.
MEAN = (0.430, 0.411, 0.296)
STD = (0.213, 0.156, 0.143)

# label 0 is "open_plot"; label 1 is Mask2Former's no-object slot.
PLOT_LABEL = 0
SCORE_THR = 0.40      # the cut-off the validation report was produced at
MASK_THR = 0.50
MIN_MASK_PX = 20      # from the training script's postprocess

# Two queries that overlap this much have found the same plot. Mask2Former
# runs a fixed query set and several routinely settle on one object; without
# this a tile comes back with the same plot three or four times over.
MASK_IOU_THR = 0.45
# A plot smaller than this is a sliver, not a parcel (~120 m2 at 0.195 m).
MIN_PLOT_PX = 3200

VITL_SAT_CONFIG = dict(hidden_size=EMB, num_hidden_layers=24, num_attention_heads=16,
                       intermediate_size=4096, patch_size=16, num_register_tokens=4,
                       rope_theta=100.0, pos_embed_rescale=2.0, layer_norm_eps=1e-5,
                       image_size=224)


class DinoV3Pyramid(nn.Module):
    """DINOv3 ViT -> the 4-level pyramid a Swin-L Mask2Former expects.

    192/384/768/1536 channels at strides 4/8/16/32, so the COCO pixel decoder
    weights load unchanged. Verbatim from the training script.
    """

    def __init__(self, vit, layers=LAYERS, out_ch=OUT_CH):
        super().__init__()
        self.vit, self.layers = vit, list(layers)
        C = vit.config.hidden_size
        self.n_prefix = 1 + vit.config.num_register_tokens
        self.patch = vit.config.patch_size
        self.channels = list(out_ch)
        self.norms = nn.ModuleList([nn.LayerNorm(C) for _ in layers])

        def gn(c):
            return nn.GroupNorm(32, c)

        self.s4 = nn.Sequential(nn.ConvTranspose2d(C, C // 2, 2, 2), gn(C // 2), nn.GELU(),
                                nn.ConvTranspose2d(C // 2, out_ch[0], 2, 2), gn(out_ch[0]), nn.GELU(),
                                nn.Conv2d(out_ch[0], out_ch[0], 3, padding=1), gn(out_ch[0]))
        self.s8 = nn.Sequential(nn.ConvTranspose2d(C, out_ch[1], 2, 2), gn(out_ch[1]), nn.GELU(),
                                nn.Conv2d(out_ch[1], out_ch[1], 3, padding=1), gn(out_ch[1]))
        self.s16 = nn.Sequential(nn.Conv2d(C, out_ch[2], 1), gn(out_ch[2]),
                                 nn.Conv2d(out_ch[2], out_ch[2], 3, padding=1), gn(out_ch[2]))
        self.s32 = nn.Sequential(nn.Conv2d(C, out_ch[3], 3, stride=2, padding=1), gn(out_ch[3]),
                                 nn.Conv2d(out_ch[3], out_ch[3], 3, padding=1), gn(out_ch[3]))

    def forward(self, pixel_values, **kw):
        B, _, H, W = pixel_values.shape
        h, w = H // self.patch, W // self.patch
        hs = self.vit(pixel_values=pixel_values, output_hidden_states=True).hidden_states
        feats = []
        for norm, li in zip(self.norms, self.layers):
            t = norm(hs[li + 1][:, self.n_prefix:, :])
            feats.append(t.transpose(1, 2).reshape(B, -1, h, w))
        maps = (self.s4(feats[0]), self.s8(feats[1]), self.s16(feats[2]), self.s32(feats[3]))
        return SimpleNamespace(feature_maps=maps)


def build():
    """The model the checkpoint was trained in, with no weights loaded."""
    from transformers import (DINOv3ViTConfig, DINOv3ViTModel, Mask2FormerConfig,
                              Mask2FormerForUniversalSegmentation, SwinConfig)
    vit = DINOv3ViTModel(DINOv3ViTConfig(**VITL_SAT_CONFIG))
    # The decoder was initialised from the Swin-LARGE COCO checkpoint, so the
    # pixel decoder's input projections are sized 192/384/768/1536. The ViT
    # replaces the Swin entirely; this config only fixes those channel counts.
    swin = SwinConfig(embed_dim=192, depths=[2, 2, 2, 2], num_heads=[6, 12, 24, 48],
                      window_size=7, out_features=["stage1", "stage2", "stage3", "stage4"])
    cfg = Mask2FormerConfig(backbone_config=swin, num_labels=1,
                            id2label={0: "open_plot"}, label2id={"open_plot": 0},
                            num_queries=200)
    m2f = Mask2FormerForUniversalSegmentation(cfg)
    m2f.model.pixel_level_module.encoder = DinoV3Pyramid(vit)
    return m2f


@torch.no_grad()
def infer(net, x, score_thr=SCORE_THR, mask_thr=MASK_THR):
    """One tile in, (scores, masks) out — masks at the tile's resolution.

    The scoring is the training script's `postprocess`, unchanged.
    """
    import torch.nn.functional as F
    out = net(pixel_values=x)
    cls = out.class_queries_logits.float().softmax(-1)[..., PLOT_LABEL]        # B,Q
    masks = F.interpolate(out.masks_queries_logits.float(), size=x.shape[-2:],
                          mode="bilinear", align_corners=False).sigmoid()      # B,Q,H,W
    m = masks[0] > mask_thr
    area = m.flatten(1).sum(1).clamp(min=1)
    # Mask quality: how confident the mask is where it claims to be. A sharp
    # mask scores near 1, a smeared one much less, and the class probability
    # is discounted by it.
    mscore = (masks[0] * m).flatten(1).sum(1) / area
    score = cls[0] * mscore
    keep = (score > score_thr) & (m.flatten(1).sum(1) > MIN_MASK_PX)
    if not bool(keep.any()):
        return score.new_zeros(0), masks.new_zeros(0, x.shape[-2], x.shape[-1])
    return dedup(score[keep], masks[0][keep])


def dedup(scores, masks, iou_thr=MASK_IOU_THR, min_px=MIN_PLOT_PX):
    """Drop queries that have found the same plot as a better-scoring one.

    The validation report measures with duplicate removal on, and records
    that it is worth 0.01 of F1 — small, because only 8 of 276 extras were
    duplicates. It matters far more over a whole city than over one tile.
    """
    if len(scores) == 0:
        return scores, masks
    binm = masks > MASK_THR
    area = binm.flatten(1).sum(1)
    order = sorted(range(len(scores)), key=lambda i: -float(scores[i]))
    kept = []
    for i in order:
        if int(area[i]) < min_px:
            continue
        a = binm[i]
        dup = False
        for j in kept:
            inter = float((a & binm[j]).sum())
            if inter == 0:
                continue
            union = float(area[i]) + float(area[j]) - inter
            # Either a genuine overlap, or this mask sitting almost wholly
            # inside one already kept — both mean the same plot.
            if inter / union >= iou_thr or inter / max(1.0, float(area[i])) >= 0.80:
                dup = True
                break
        if not dup:
            kept.append(i)
    idx = torch.tensor(kept, device=scores.device, dtype=torch.long)
    return scores[idx], masks[idx]


def normalise(rgb):
    """uint8 HWC -> normalised 1CHW float tensor."""
    x = torch.from_numpy(np.ascontiguousarray(rgb)).float().div(255).permute(2, 0, 1)[None]
    return (x - torch.tensor(MEAN)[:, None, None]) / torch.tensor(STD)[:, None, None]


def load(path, device="cpu", half=None):
    """Build and strictly load. A partial match is treated as a failure.

    Half precision is the default on CUDA, and not an optimisation: a ViT-L
    at 1024 px peaks at 5.3 GB in fp32, which is the whole of a 6 GB card and
    leaves the allocator to fail mid-job once another model is resident. In
    fp16 it peaks at 3.5 GB and returns the same plots.
    """
    ck = torch.load(path, map_location="cpu", weights_only=True)
    sd = ck.get("model", ck)
    net = build()
    missing, unexpected = net.load_state_dict(sd, strict=False)
    # The criterion's empty_weight buffer is saved by the trainer and is not
    # part of inference; everything else must match.
    missing = [k for k in missing if "criterion" not in k]
    unexpected = [k for k in unexpected if "criterion" not in k]
    if missing or unexpected:
        raise RuntimeError("open-plot weights do not match this architecture: "
                           "%d missing, %d unexpected (%s / %s)"
                           % (len(missing), len(unexpected), missing[:3], unexpected[:3]))
    if half is None:
        half = str(device).startswith("cuda")
    if half:
        net = net.half()
    net.eval().to(device)
    net._half = bool(half)
    net._device = device
    return net, {"loaded": True, "tensors": len(sd), "epoch": ck.get("epoch"),
                 "half": bool(half), "metrics": ck.get("metrics")}
