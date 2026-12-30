"""Building footprint delineation — HiSup, fine-tuned on Ongole drone imagery.

Where SegFormer answers "which pixels are building", this answers "how many
buildings are there and where does each one end". They are different jobs and
this one is harder in dense Indian low-rise fabric, where houses share walls
and a semantic mask merges a whole terrace into one blob.

The pipeline is four stages, each chosen by measurement rather than by
reasoning (see PIPELINE.md in the training repo for the numbers):

  1. SCALE.  The network is trained at 512 px, so buildings land around 55 px
     across - the range HiSup's attraction field can represent. Feeding the
     native 3 cm imagery puts them at 400 px and the output collapses. The
     imagery is resampled to a set of working resolutions instead.

  2. SEPARATE.  HiSup takes one polygon per connected component of its mask,
     which merges terraces. Seeding a watershed from the network's own
     confidence and flooding -probability puts the boundary on the party wall,
     where the model is genuinely least certain. Measured: F1 0.235 -> 0.506.

  3. VOTE.  Each resolution is run independently and a building is kept only
     if two or more passes agree on it. Without the vote, merging makes things
     worse, because single-pass noise accumulates. Measured: 0.743 -> 0.791.

  4. REGULARIZE.  Rectilinear footprints in a block-consistent frame, so
     neighbours share walls instead of nearly-sharing them.

Held out on 450 hand-drawn buildings the model never trained on:
P 0.819 · R 0.764 · F1 0.791, against 0.531 for a Western-trained baseline.

Named buildings.py rather than hisup.py on purpose: a module called
hisup would shadow the vendored HiSup package and every internal
`from hisup.utils import ...` would resolve back to this file.

Swapping in a newer checkpoint is a file copy plus POST /hisup/reload - the
weights path is read from HISUP_WEIGHTS and the model is loaded lazily, so
nothing needs restarting.
"""
import io
import json
import os
import sys
import threading
import time

import cv2
import numpy as np
import torch
from fastapi import APIRouter, Body, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse

_VENDOR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "vendor")
if _VENDOR not in sys.path:
    sys.path.insert(0, _VENDOR)

router = APIRouter(prefix="/hisup", tags=["hisup"])

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The drone checkpoint. v2 where the machine has it, the previous one where
# it does not.
#
# The fallback is not tidiness: the serving nodes are updated by `git pull`
# and their weights arrive on a separate sync, so for a window after a pull a
# node has this code and not the file. Naming v2 unconditionally would make
# every drone building run on that node fail with "weights not found" until
# the sync caught up. Falling back keeps it answering with the checkpoint it
# does have.
#
# HISUP_WEIGHTS overrides both, so going back to the previous checkpoint
# deliberately is one variable and a POST /hisup/reload - no code change, no
# restart.
_DRONE_V2 = os.path.join(HERE, "weights", "hisup_drone_v2.pth")
_DRONE_V1 = os.path.join(HERE, "weights", "hisup_ongole.pth")
# v1 is the default again. Measured instance-level at IoU >= 0.5 inside the
# labelled region of the Ongole drone AOI, v1 alone scored F1 0.780
# (precision 0.848, recall 0.722) and v2 alone 0.636 (0.802 / 0.527): v2
# draws a cleaner boundary on the roofs it finds and finds fewer of them,
# and the misses are mostly small houses - of the 184 labels v1 found and v2
# did not, the median footprint is 69.7 m2 against 144.3 m2 for those both
# found, and 58 % had nothing drawn over them at all. Pairing the segmenter
# with the checkpoint that has the recall is the point of the pairing.
#
# HISUP_WEIGHTS still selects v2 for a comparison, with its own statistics.
# v3 replaces both as the drone default (21 Dec 2026): fine-tuned on the
# merged 36,844-building Ongole drone set, mean val IoU 0.827 on 461 held-out
# chips. Same HRNetV2-W48 architecture and the same 128/50 input statistics
# as v2, so it is a file swap - _IS_V1 below stays false for it. A node that
# has the code before the file falls back to v1, then v2, as before.
_DRONE_V3 = os.path.join(HERE, "weights", "hisup_drone_v3.pth")
WEIGHTS = os.environ.get(
    "HISUP_WEIGHTS",
    _DRONE_V3 if os.path.exists(_DRONE_V3)
    else _DRONE_V1 if os.path.exists(_DRONE_V1) else _DRONE_V2)
# Which file is loaded, not which slot it sits in. The two drone checkpoints
# want different input statistics, so the statistics have to follow the file:
# a node that fell back to the previous checkpoint, or an operator who set
# HISUP_WEIGHTS back to it, must get that checkpoint's own normalisation and
# therefore the same footprints this laptop has always produced. Deciding it
# by slot instead would have two machines returning different buildings for
# the same ground, with nothing to show why.
_IS_V1 = os.path.basename(WEIGHTS).lower() == os.path.basename(_DRONE_V1).lower()
# The satellite checkpoint is the one the change-detection suite was
# fine-tuned with, on Ongole 2017 and 2026 at 30 cm. It lives in the suite's
# own weight folder and is shared with the building-change task rather than
# copied, because it is the same 298 MB file and two copies drift.
_SAT_DIR = (os.environ.get("BLDGCHANGE_WEIGHTS")
            or os.path.join(HERE, "weights", "bldgchange"))
_SAT_V2 = os.path.join(_SAT_DIR, "hisup_sat_v2.pth")
_SAT_V1 = os.path.join(_SAT_DIR, "hisup_finetuned.pth")
# v2 where it exists, falling back for the same reason the drone pair does:
# a node is updated by git pull and its weights arrive on a separate sync,
# so for a window after a pull it has this code and not the file.
#
# v2 is fine-tuned on Ongole 2017 and 2026 at both 1x and 2x scale. On its
# own held-out validation the previous checkpoint scored IoU 0.0046 on 2017
# and 0.0925 on 2026 - which is the same "finds next to nothing on 2017"
# this platform measured independently - against 0.6086 and 0.6670 for v2,
# mean IoU 0.0485 to 0.6378.
# The satellite V3 package's checkpoint (21 Dec 2026) is preferred: multi-
# contrast + soft-Dice fine-tune on 2017 and 2026, val IoU 0.616 (2017) and
# 0.672 (2026), shadow IoU 0.746. ImageNet statistics, like v2.
_SAT_V3 = os.path.join(_SAT_DIR, "hisup_sat_v3.pth")
WEIGHTS_SAT = os.environ.get(
    "HISUP_WEIGHTS_SAT",
    _SAT_V3 if os.path.exists(_SAT_V3)
    else _SAT_V2 if os.path.exists(_SAT_V2) else _SAT_V1)
# The statistics follow the FILE, as with the drone pair above. v2 was
# trained with ImageNet normalisation and the previous checkpoint is read
# here at 128/50; feeding either one the other's numbers is the quiet
# failure that looks like a bad model.
# "v2" here means the ImageNet-normalised family: v2 and v3 both.
_SAT_IS_V2 = os.path.basename(WEIGHTS_SAT).lower() in (
    os.path.basename(_SAT_V2).lower(), os.path.basename(_SAT_V3).lower())
DEVICE = os.environ.get("SEG_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")

# The tuned operating point. These were swept per-checkpoint; a new checkpoint
# shifts the probability calibration, so they are overridable per request.
SCALES = [float(x) for x in os.environ.get("HISUP_SCALES", "0.08,0.10,0.125,0.15").split(",")]
MIN_VOTES = int(os.environ.get("HISUP_MIN_VOTES", "2"))
CORE = float(os.environ.get("HISUP_CORE", "0.90"))
LO = float(os.environ.get("HISUP_LO", "0.50"))
# 18.6 m2, not the 31 that was used first. The largest single category of missed
# buildings was not merged terraces but small houses discarded outright - 56 of
# 106 misses had no prediction at all, median 38 m2 against 71 m2 overall - and a
# 31 m2 core floor was throwing them away, because a building's confident core is
# smaller than its footprint. Confirmed on a second validation window that no
# threshold was tuned on: F1 0.726 -> 0.759 there, 0.790 -> 0.811 on the first.
CORE_M2 = float(os.environ.get("HISUP_CORE_M2", "18.6"))  # smallest confident core, m2

# ── the smallest thing allowed to leave here as a building ───────
#
# Separate from CORE_M2, which is the smallest confident *core* a detector
# needs before it will commit to a footprint - an internal property of a
# checkpoint, swept per checkpoint, and deliberately generous because a
# building's confident core is smaller than its footprint.
#
# This is the other question: having drawn a footprint, is the thing drawn
# big enough to be a building at all. The satellite checkpoint inherits the
# change suite's floor of 35 px2, which at 30 cm is 3.15 m2 - and measured
# against the department's 48,968 surveyed buildings, a 3.15 m2 floor
# excludes FOUR of them. It is a noise floor, not a building floor, so
# compound walls, shed corners and bright fragments of yard left the server
# as footprints, which is what an operator sees as "it is finding things that
# are not buildings".
#
# Both numbers below are measured on those same 48,968 records:
#
#     floor          excludes          of the surveyed buildings
#     3.15 m2               4                           0.01 %
#     10.0 m2             503                           1.03 %
#     15.0 m2           1,776                           3.63 %
#     18.6 m2           3,393                           6.93 %
#
#     2.5 m square-equivalent width excludes 0.43 % of them
#     (p1 of that width is 2.85 m, p0.5 is 2.56 m)
#
# 10 m2 is the point where the cost in real buildings first reaches one in a
# hundred, and it is three times the floor it replaces. The width rule is
# there because area alone passes a 30 m x 0.4 m field boundary; 4*area/
# perimeter is the side of a square with the same ratio, so it reads in
# metres. The same 2.5 m is used by changefilter.MIN_WIDTH_M, so the
# detection pass and the change pass agree on what a sliver is.
MIN_BUILDING_M2 = float(os.environ.get("HISUP_MIN_BUILDING_M2", "10.0"))
MIN_BUILDING_WIDTH_M = float(os.environ.get("HISUP_MIN_BUILDING_WIDTH_M", "2.5"))

TILE = 512
OVERLAP = 64
SCORE = 0.50

# ImageNet statistics: the drone checkpoint was fine-tuned with these, not
# with the 128/50 its shipped config advertises. Swapping them measurably
# lowers F1.
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1) * 255.0
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1) * 255.0
# The satellite checkpoint is the opposite case: the change-detection suite
# feeds it through hisup's own build_transform(cfg), which is
# Normalize(PIXEL_MEAN, PIXEL_STD) = 128/50 from its config. Feeding that
# checkpoint ImageNet statistics is the kind of mistake that does not raise
# anything - it just quietly finds fewer buildings - so the normalisation is
# carried with the weights, not with the module.
MEAN_SAT = torch.tensor([128.0, 128.0, 128.0]).view(3, 1, 1)
STD_SAT = torch.tensor([50.0, 50.0, 50.0]).view(3, 1, 1)

# ── the two checkpoints ──────────────────────────────────────────
#
# Drone imagery keeps the model that was fine-tuned on the drone ortho.
# Satellite imagery uses the 2017/2026 fine-tune from the change-detection
# suite, which is the same architecture trained on 30 cm satellite of the same
# town - which is what a satellite building run is actually looking at.
#
# Each entry carries its own normalisation and its own size floor, because the
# two files are 1191 MB and 298 MB and a single floor would either wave a
# truncated drone checkpoint through or reject a complete satellite one.
VARIANTS = {
    "drone": {
        # 128/50, not the ImageNet statistics the previous drone checkpoint
        # wanted. v2 was fine-tuned from the satellite checkpoint - the two
        # files are the same 298 MB architecture - and it inherited that
        # checkpoint's input statistics with it.
        #
        # Measured rather than assumed, because the wrong statistics raise
        # nothing and simply find fewer buildings. Over 14 chips centred on
        # labelled buildings from the drone training set, at 0.125 m/px,
        # scored against those labels:
        #
        #     v2, ImageNet      IoU 0.7581  precision 0.885  recall 0.841
        #     v2, 128/50        IoU 0.7964  precision 0.880  recall 0.894
        #
        # Six points of recall, which is the difference between finding a
        # house and not. The previous checkpoint keeps ImageNet, which is
        # what it was fine-tuned with and what every drone result on record
        # was produced with.
        "weights": WEIGHTS,
        "mean": MEAN if _IS_V1 else MEAN_SAT,
        "std": STD if _IS_V1 else STD_SAT,
        # 298 MB for v2, where the checkpoint it replaces is 1191 - that one
        # also carried the optimiser state. The floor is the smaller of the
        # two, since either file may be the one in use; it is there to catch a
        # half-downloaded checkpoint, and 250 MB still does that.
        "min_bytes": 250_000_000, "about_mb": 298,
        "config": "hisup_config.yaml",
        # None = the module's own SCALES. The four-resolution vote was swept
        # against this checkpoint.
        "scales": None, "work": 0.125,
        # The chip the model is actually run on, and the smallest core a
        # footprint may have. Both were swept against THIS checkpoint at
        # 12.5 cm and are not transferable to the other one.
        "tile": TILE, "overlap": OVERLAP, "core_m2": CORE_M2,
        "note": ("v3, fine-tuned on 36,844 Ongole drone buildings" if "v3" in os.path.basename(WEIGHTS)
                 else "fine-tuned on the Ongole drone ortho" if _IS_V1 else
                 "v2, fine-tuned on the Ongole drone ortho at 0.12-0.24 m/px"),
    },
    "satellite": {
        "weights": WEIGHTS_SAT,
        "mean": MEAN if _SAT_IS_V2 else MEAN_SAT,
        "std": STD if _SAT_IS_V2 else STD_SAT,
        "min_bytes": 250_000_000, "about_mb": 298,
        "config": "bldgchange_hisup.yaml",
        # One pass at 30 cm, which is what this checkpoint was trained on and
        # what the change-detection suite runs it at - 512 px chips off the
        # native raster, no multi-scale vote. The drone preset would have
        # resampled a 30 cm image UP to 8 cm, which is both 14 times the
        # pixels and a scale this checkpoint has never seen.
        "scales": [0.30], "work": 0.30,
        # The suite's own chip for this checkpoint: 384 px with 96 overlap,
        # not the drone preset's 512/64. It also keeps 35 px2 of core, which
        # at 30 cm is 3.15 m2 - the drone's 18.6 m2 floor is six times
        # stricter and, on a dense low-rise settlement at 30 cm, throws away
        # most of the houses before they are ever polygonised.
        "tile": 384, "overlap": 96, "core_m2": 35 * 0.30 * 0.30,
        "note": ("v2, fine-tuned on Ongole 2017 + 2026 satellite at 1x and 2x"
                 if _SAT_IS_V2 else
                 "fine-tuned on Ongole 2017 + 2026 satellite at 30 cm"),
    },
}
DEFAULT_VARIANT = "drone"


def variant_for(kind):
    """Which checkpoint a piece of imagery should be read with."""
    k = str(kind or "").strip().lower()
    return "satellite" if k.startswith("sat") else "drone"


_models = {}
_lock = threading.Lock()
LOAD_INFO = {"loaded": False, "weights": WEIGHTS, "device": DEVICE}
LOADS = {name: {"loaded": False, "weights": v["weights"]}
         for name, v in VARIANTS.items()}


def _load(variant=None):
    """The HiSup checkpoint for this kind of imagery, loaded once and kept.

    One entry per variant, not one model: a drone run and a satellite run in
    the same session must not evict each other's weights, and free_vram drops
    the whole registry between jobs anyway.
    """
    variant = variant if variant in VARIANTS else DEFAULT_VARIANT
    spec = VARIANTS[variant]
    weights = spec["weights"]
    m = _models.get(variant)
    if m is not None:
        return m
    with _lock:
        m = _models.get(variant)
        if m is not None:
            return m
        if not os.path.exists(weights):
            raise HTTPException(503,
                f"HiSup {variant} weights not found at {weights}")
        size = os.path.getsize(weights)
        # A truncated or still-downloading file is the likeliest way this goes
        # wrong, and torch then raises something unreadable about a corrupted
        # zip, so name the real problem first.
        if size < spec["min_bytes"]:
            raise HTTPException(503,
                f"HiSup {variant} weights at {weights} are {size / 1e6:.0f} MB; "
                f"the checkpoint is about {spec['about_mb']} MB, so this copy "
                f"is incomplete. Delete it and let the sync pull it again.")
        print(f"[hisup] loading {variant} {weights} on {DEVICE}…", flush=True)
        t0 = time.time()
        # Named here rather than left to bubble up: every vendored HiSup config
        # module begins with `from yacs.config import CfgNode`, so a machine
        # that never got yacs fails with a bare "No module named 'yacs'" in a
        # QGIS dialog, which says nothing about what to do. It went undeclared
        # for a long time because it was installed by hand on the laptop the
        # model was developed on.
        try:
            from hisup.config import cfg
            from hisup.detector import BuildingDetector
        except ModuleNotFoundError as e:
            raise HTTPException(503,
                f"the building model needs the '{e.name}' package, which is not "
                f"installed in the environment this server is running under "
                f"({sys.executable}). Run SETUP SERVER.bat once on this machine, "
                f"or: pip install {e.name}") from e
        cfg.merge_from_file(os.path.join(HERE, "app", spec["config"]))
        cfg.MODEL.DEVICE = DEVICE
        m = BuildingDetector(cfg, test=True)
        try:
            sd = torch.load(weights, map_location="cpu", weights_only=False)
        except Exception as e:
            raise HTTPException(503,
                f"HiSup weights at {weights} could not be read ({size / 1e6:.0f} "
                f"MB): {type(e).__name__}: {str(e)[:200]}. If this says the "
                f"archive is corrupt the file arrived damaged - delete it and "
                f"let the sync pull it again.") from e
        sd = sd.get("model", sd.get("state_dict", sd))
        sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
        miss, _ = m.load_state_dict(sd, strict=False)
        tot = len(m.state_dict())
        # strict=False is here so a checkpoint may omit buffers, not so a
        # mismatched one can load a tenth of the network and then quietly
        # predict noise. A clean load matches every tensor; refuse anything
        # that does not, because a half-initialised model returns plausible
        # polygons in the wrong places, which is worse than an error.
        if len(miss) > 0.02 * tot:
            raise HTTPException(503,
                f"HiSup {variant} checkpoint does not match this architecture: "
                f"only {tot - len(miss)} of {tot} tensors matched. The weights "
                f"and the vendored HiSup are different versions - do not trust "
                f"predictions from this pair.")
        m = m.to(DEVICE).eval()
        _models[variant] = m
        info = dict(loaded=True, weights=weights,
                    matched=f"{tot - len(miss)}/{tot}",
                    seconds=round(time.time() - t0, 1),
                    mtime=os.path.getmtime(weights))
        LOADS[variant] = info
        LOAD_INFO.update(info, variant=variant)
        print(f"[hisup] {variant} ready — matched {tot - len(miss)}/{tot} in "
              f"{info['seconds']}s", flush=True)
        return m


def _split(mask, lo, core, min_px):
    """One label per building, not one per connected blob.

    A party wall is 3 px of shared masonry; the silhouette barely notches
    there, so a distance transform cannot find it. The mask probability does
    dip, because the network is genuinely unsure which house those pixels
    belong to - so the confident cores become watershed seeds and the flood
    settles on the dip.
    """
    from scipy import ndimage as ndi
    from skimage.segmentation import watershed

    import fastmorph as fm

    # Every call below is the same operation it has always been - see
    # fastmorph.py, and test_fastmorph.py for the equality proof. This is
    # the hottest CPU path on the server: it runs once per tile per scale,
    # so four times over every pixel of a building run.
    fg = mask > lo
    if not fg.any():
        return np.zeros(fg.shape, np.int32)
    fg = fm.fill_holes(fg)
    seeds = fm.binary_opening3(mask > core)
    lbl, k = ndi.label(seeds)
    if k:
        sz = fm.label_sizes(lbl, k)
        if (sz[1:] < min_px).any():
            keep = np.zeros(k + 1, bool)
            keep[1:] = sz[1:] >= min_px
            lbl, k = ndi.label(seeds & keep[lbl])
    if k == 0:
        lbl, k = ndi.label(fg)
    lab = watershed(-mask, lbl, mask=fg)
    return fm.relabel_large(lab, min_px)


@torch.no_grad()
def _detect_one(img_rgb, gsd, core, lo, core_m2, variant=None,
                tile_px=None, overlap_px=None, score_min=None):
    """Run one resolution over a whole image, returning pixel-space polygons.

    `variant` picks the checkpoint, and with it the normalisation: the two
    checkpoints were trained with different input statistics.
    """
    from hisup.utils.polygon import generate_polygon
    from skimage.measure import regionprops

    variant = variant if variant in VARIANTS else DEFAULT_VARIANT
    spec = VARIANTS[variant]
    model = _load(variant)
    mean, std = spec["mean"], spec["std"]
    # HiSup's own score for the polygon it traced, as distinct from the mask
    # thresholds above. Hardcoded at SCORE until a satellite scene showed why
    # it cannot be: this checkpoint's mask is far flatter than the drone one's
    # (it clears 0.25 on 0-8 % of 2017 pixels and often peaks at 0.15), and a
    # polygon traced off a flat mask scores low even where it is a real
    # building. A floor swept against the drone checkpoint therefore rejects
    # the satellite one's work for a reason that has nothing to do with
    # whether a building is there.
    score_min = SCORE if score_min is None else float(score_min)
    tile_px = int(tile_px or spec.get("tile") or TILE)
    overlap_px = int(overlap_px if overlap_px is not None
                     else spec.get("overlap", OVERLAP))
    H, W = img_rgb.shape[:2]
    step = max(32, tile_px - overlap_px)
    min_px = max(16, int(core_m2 / (gsd * gsd)))
    polys = []
    for r in range(0, H, step):
        for c in range(0, W, step):
            h, w = min(tile_px, H - r), min(tile_px, W - c)
            if h < 64 or w < 64:
                continue
            tile = img_rgb[r:r + h, c:c + w]
            if (tile.max(axis=2) > 6).mean() < 0.05:
                continue
            if (h, w) != (tile_px, tile_px):
                tile = cv2.copyMakeBorder(tile, 0, tile_px - h, 0, tile_px - w,
                                          cv2.BORDER_CONSTANT, value=0)
            t = torch.from_numpy(np.ascontiguousarray(tile.transpose(2, 0, 1))).float()
            t = ((t - mean) / std).unsqueeze(0).to(DEVICE)
            try:
                out, _ = model(t, [{"height": tile_px, "width": tile_px,
                                    "filename": "x.png"}])
            except Exception:
                continue
            mask = out["mask_pred"][0]
            juncs = out["juncs_pred"][0]
            lab = _split(mask, lo, core, min_px)
            if lab.max() == 0:
                continue
            for prop in regionprops(lab):
                try:
                    poly, js, _, sc, _ = generate_polygon(prop, mask, juncs, 0, False)
                except Exception:
                    continue
                if js.shape[0] == 0 or float(sc) < score_min:
                    continue
                p = np.asarray(poly, np.float64).reshape(-1, 2)
                if len(p) < 3:
                    continue
                polys.append((p + [c, r], float(sc)))
    return polys


# ── seamless: blend overlapping chips into one map, trace once ───────
#
# _detect_one decides each 512 px chip on its own and keeps whatever polygon
# a chip traced, with 64 px of overlap - 8 m at 12.5 cm. A roof crossing a
# chip seam is traced twice, once cut by each chip's edge, and _dedup keeps
# one of the two halves. Here every chip's PROBABILITY is blended into one
# map for the whole window, weighted so each pixel comes from chips that saw
# it near their centre (50 % overlap), and the window is split into buildings
# and traced once, so there is no seam left to cut a roof on.
#
# Measured on 8 fully-labelled 128 m squares of the Ongole drone ortho (726
# hand-drawn buildings), one-to-one at IoU >= 0.5, after regularisation:
#
#                                      P      R      F1    outline IoU
#   _detect_one, one 12.5 cm pass    0.757  0.709  0.733   0.811
#   _detect_one, 4-scale vote        0.819  0.711  0.761   0.814  (before reg.)
#   seamless, 12.5 cm, 50 % overlap  0.819  0.749  0.783   0.836
#
# and about 4x faster than the 4-scale vote. Averaging several resolutions'
# maps measured WORSE than 12.5 cm alone (0.764 for all four), so this runs
# at the window's own resolution only; 75 % overlap adds 0.004 F1 for twice
# the chips and is what "Best" asks for. Of the buildings still missed, 60 %
# are small houses merged with a neighbour; splitting them on mask dips was
# tried (component-tree seeds, image edges) and lost more precision than it
# gained recall - the dips do not sit on the party walls.
SEAMLESS_STRIDE = int(os.environ.get("HISUP_SEAMLESS_STRIDE", "256"))
SEAMLESS_BATCH = int(os.environ.get("HISUP_SEAMLESS_BATCH", "4"))


def _starts(n, tile, stride):
    if n <= tile:
        return [0]
    s = list(range(0, n - tile + 1, stride))
    if s[-1] != n - tile:
        s.append(n - tile)
    return s


@torch.no_grad()
def prob_map(img_rgb, variant=None, stride=None, batch=None):
    """The model's building probability and corner points over a whole image.

    Chips overlap by `stride`; masks are blended with a weight flat over the
    chip's centre half and falling off toward its edges, and corner points
    are kept only from the part of the chip it owns, so nothing is counted
    twice. Returns (H x W float32, N x 2 junctions as x, y).
    """
    variant = variant if variant in VARIANTS else DEFAULT_VARIANT
    spec = VARIANTS[variant]
    model = _load(variant)
    mean, std = spec["mean"], spec["std"]
    tile = TILE                     # the config's ORIGIN size; junctions scale by it
    stride = int(stride or SEAMLESS_STRIDE)
    batch = max(1, int(batch or SEAMLESS_BATCH))
    H0, W0 = img_rgb.shape[:2]
    H, W = max(H0, tile), max(W0, tile)
    img = img_rgb
    if (H, W) != (H0, W0):
        img = cv2.copyMakeBorder(img_rgb, 0, H - H0, 0, W - W0, cv2.BORDER_REFLECT)
    rs, cs = _starts(H, tile, stride), _starts(W, tile, stride)
    q = max(0, (tile - stride) // 2)
    i = np.arange(tile, dtype=np.float32)
    ramp = np.clip(np.minimum(i + 1, tile - i) / float(q or tile // 8), 1e-3, 1.0)
    wt = np.outer(ramp, ramp)
    acc = np.zeros((H, W), np.float32)
    wsum = np.zeros((H, W), np.float32)
    juncs = []
    chips = [(r, c) for r in rs for c in cs
             if (img[r:r + tile, c:c + tile].max(axis=2) > 6).mean() >= 0.05]
    # The model traces polygons inside its own forward pass, which nothing
    # here reads; test_inria skips that. Restored, as the model is shared.
    was = getattr(model, "test_inria", False)
    model.test_inria = True
    try:
        for k in range(0, len(chips), batch):
            group = chips[k:k + batch]
            t = torch.from_numpy(np.ascontiguousarray(np.stack(
                [img[r:r + tile, c:c + tile] for r, c in group]).transpose(0, 3, 1, 2))).float()
            t = ((t - mean) / std).to(DEVICE)
            out, _ = model(t, [{"height": tile, "width": tile, "filename": "x.png"}] * len(group))
            for n, (r, c) in enumerate(group):
                acc[r:r + tile, c:c + tile] += out["mask_pred"][n] * wt
                wsum[r:r + tile, c:c + tile] += wt
                j = out["juncs_pred"][n]
                if len(j):
                    lr = 0 if r == rs[0] else q
                    hr = tile if r == rs[-1] else tile - q
                    lc = 0 if c == cs[0] else q
                    hc = tile if c == cs[-1] else tile - q
                    keep = (j[:, 0] >= lc) & (j[:, 0] < hc) & (j[:, 1] >= lr) & (j[:, 1] < hr)
                    juncs.append(j[keep] + [c, r])
    finally:
        model.test_inria = was
    mask = (acc / np.maximum(wsum, 1e-6))[:H0, :W0]
    J = np.concatenate(juncs, 0) if juncs else np.zeros((0, 2), np.float32)
    if len(J):
        J = J[(J[:, 0] < W0) & (J[:, 1] < H0)]
    return mask, J


class _Region:
    """The one attribute of a regionprops entry that generate_polygon reads."""
    __slots__ = ("coords",)

    def __init__(self, coords):
        self.coords = coords


def trace_map(mask, juncs, gsd, core, lo, core_m2, score_min=None, pad=8):
    """The same split and HiSup polygon tracer as _detect_one, once per map.

    Each region is traced in a small crop of the map: generate_polygon
    allocates a full-size mask per region, which over a whole window would
    be quadratic in its size.
    """
    from hisup.utils.polygon import generate_polygon
    from skimage.measure import regionprops

    score_min = SCORE if score_min is None else float(score_min)
    min_px = max(16, int(core_m2 / (gsd * gsd)))
    lab = _split(mask, lo, core, min_px)
    H, W = mask.shape
    polys = []
    for prop in regionprops(lab):
        r0, c0, r1, c1 = prop.bbox
        r0, c0 = max(0, r0 - pad), max(0, c0 - pad)
        r1, c1 = min(H, r1 + pad), min(W, c1 + pad)
        js = juncs
        if len(juncs):
            sel = ((juncs[:, 0] >= c0 - 6) & (juncs[:, 0] < c1 + 6)
                   & (juncs[:, 1] >= r0 - 6) & (juncs[:, 1] < r1 + 6))
            js = juncs[sel] - [c0, r0]
        try:
            poly, jsa, _, sc, _ = generate_polygon(
                _Region(prop.coords - [r0, c0]), mask[r0:r1, c0:c1], js, 0, False)
        except Exception:
            continue
        if jsa.shape[0] == 0 or float(sc) < score_min:
            continue
        p = np.asarray(poly, np.float64).reshape(-1, 2)
        if len(p) < 3:
            continue
        p = _trust_mask(p, prop.coords - [r0, c0], (r1 - r0, c1 - c0))
        polys.append((p + [c0, r0], float(sc)))
    return polys


# How closely HiSup's corner polygon must agree with the region's own mask
# before it is trusted. The tracer swaps the mask outline for a polygon
# through the corners it predicted whenever three or more lie near it, so a
# long roof with three corners found comes back as a triangle over half of
# it - and align_buildings cannot repair that, since the true rectangle is
# about twice the triangle and it may grow a shape 1.6x at most. Below this
# IoU the mask's own outline is used instead and regularisation squares it.
# Measured on the 726 labelled buildings, after regularisation:
#   no check   P 0.819 R 0.749 F1 0.783 outline IoU 0.836, 52 triangles
#   IoU 0.8    P 0.846 R 0.777 F1 0.810 outline IoU 0.857,  3 triangles
TRUST_MASK_IOU = float(os.environ.get("HISUP_TRUST_MASK_IOU", "0.8"))


def _trust_mask(poly_px, coords, shape):
    """The corner polygon, or the region's mask outline where they disagree."""
    from shapely.geometry import Polygon
    if TRUST_MASK_IOU <= 0:
        return poly_px
    rm = np.zeros(shape, np.uint8)
    rm[coords[:, 0], coords[:, 1]] = 1
    cs, _ = cv2.findContours(rm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return poly_px
    c = cv2.approxPolyDP(max(cs, key=cv2.contourArea), 1.0, True).reshape(-1, 2)
    if len(c) < 3:
        return poly_px
    m = Polygon(c.astype(np.float64) + 0.5)
    g = Polygon(poly_px)
    m = m if m.is_valid else m.buffer(0)
    g = g if g.is_valid else g.buffer(0)
    if m.is_empty:
        return poly_px
    u = g.union(m).area if not g.is_empty else m.area
    iou = (g.intersection(m).area / u) if (u > 0 and not g.is_empty) else 0.0
    if iou >= TRUST_MASK_IOU:
        return poly_px
    if m.geom_type == "MultiPolygon":
        m = max(m.geoms, key=lambda x: x.area)
    return np.asarray(m.exterior.coords, np.float64)


def _detect_seamless(img_rgb, gsd, core, lo, core_m2, variant=None,
                     stride=None, score_min=None, fuse_2x=False):
    """Pixel-space polygons for a whole image, like _detect_one, with no seams.

    fuse_2x also reads the image upsampled 2x and averages the two maps - what
    the satellite package's own script does, and what measured best for the
    satellite checkpoint (SAT_V2). Corners come from the 1x pass."""
    mask, juncs = prob_map(img_rgb, variant=variant, stride=stride)
    if fuse_2x:
        h, w = img_rgb.shape[:2]
        up = cv2.resize(img_rgb, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
        m2, _ = prob_map(up, variant=variant, stride=stride)
        mask = (mask + cv2.resize(m2, (w, h), interpolation=cv2.INTER_AREA)) / 2.0
    return trace_map(mask, juncs, gsd, core, lo, core_m2, score_min=score_min)


# Satellite v2: the same seamless reading on the satellite checkpoint, with no
# segmenter - a choice next to the default (SAM 3.1 pairing), not a
# replacement. This checkpoint's mask is high (median pixel ~0.6 over town),
# so it splits buildings at much higher thresholds than the drone one.
# Swept on the A100 (2026-12-23) against hand-drawn labels: 4 fully labelled
# 160 m squares per epoch, 428 buildings on 2017 and 448 on 2026, one-to-one
# matching, F1 at IoU >= 0.3 / >= 0.5:
#
#                                      2017           2026        average
#   default (SAM 3.1 + HiSup 384/96)   0.619 / .369   0.663 / .470   0.641 / .419
#   SAM, 512/64, 512/256, 384/192      0.598 - 0.611  0.648 - 0.659   no better
#   v2: 1x+2x mean, lo 0.7, core 0.88  0.687 / .496   0.723 / .502   0.705 / .499
#
# Precision 0.71-0.78 -> ~0.86 with recall a little higher. 1x alone and 2x
# alone both scored below the mean of the two; separating touching houses at
# 30 cm stays the hard part for every method (~50 merged pairs in each).
SAT_V2 = {"lo": 0.7, "core": 0.88, "core_m2": 3.15, "fuse_2x": True, "score_min": 0.0}


def _to_shapely(polys, scale):
    """Pixel polygons at one working resolution -> shapes in a common frame."""
    from shapely.geometry import Polygon
    out = []
    for p, s in polys:
        g = Polygon(p * scale)
        if not g.is_valid:
            g = g.buffer(0)
        if g.geom_type == "Polygon" and not g.is_empty and g.area > 4:
            out.append((g, s))
    return out


def _dedup(items, thr=0.4):
    from shapely.strtree import STRtree
    items = sorted(items, key=lambda x: -x[1])
    geoms = [g for g, _ in items]
    if not geoms:
        return []
    tree = STRtree(geoms)
    dead, keep = set(), []
    for i, g in enumerate(geoms):
        if i in dead:
            continue
        keep.append(g)
        for j in tree.query(g):
            j = int(j)
            if j <= i or j in dead:
                continue
            m = min(g.area, geoms[j].area)
            if m > 0 and g.intersection(geoms[j]).area / m > thr:
                dead.add(j)
    return keep


def _vote(passes, iou_thr, min_votes):
    """Keep only what two or more resolutions agree on.

    A building seen at one scale alone is usually a shadow, a tarpaulin or a
    water tank. One seen at two is almost always real. Without this filter
    multi-scale merging is worse than a single pass.
    """
    from shapely.strtree import STRtree
    order = sorted(range(len(passes)), key=lambda i: -len(passes[i]))
    kept, votes = [], []
    for pi in order:
        for g in passes[pi]:
            hit = -1
            if kept:
                tree = STRtree(kept)
                for j in tree.query(g):
                    j = int(j)
                    u = kept[j].union(g).area
                    if u > 0 and kept[j].intersection(g).area / u >= iou_thr:
                        hit = j
                        break
            if hit >= 0:
                votes[hit] += 1
                if len(g.exterior.coords) > len(kept[hit].exterior.coords):
                    kept[hit] = g
            else:
                kept.append(g)
                votes.append(1)
    survived = [g for g, v in zip(kept, votes) if v >= min_votes]
    return _drop_contained(survived), votes


def _drop_contained(geoms, thr=0.7):
    """Remove a footprint that sits inside another one.

    Voting matches by IoU, which punishes a size difference hard: a small
    polygon wholly inside a larger one scores small/large, so at 16 m2 inside
    32 m2 the IoU is 0.5 even though containment is 98%. Such a pair is not
    two buildings, it is one building found at two scales - one of them having
    caught only part of the roof - and the vote lets both through.

    Measured on a real run: 4 scales returned 18 footprints to a single pass's
    16, and one of the extra two was exactly this, a 16.3 m2 polygon 98.4%
    inside a 31.9 m2 one. Judging containment by the SMALLER area, the way
    _dedup already does within a pass, is what catches it.

    The larger polygon is kept: the partial detection is the broken one.
    """
    if len(geoms) < 2:
        return list(geoms)
    from shapely.strtree import STRtree
    order = sorted(range(len(geoms)), key=lambda i: -geoms[i].area)
    tree = STRtree(geoms)
    dead = set()
    for i in order:
        if i in dead:
            continue
        g = geoms[i]
        for j in tree.query(g):
            j = int(j)
            if j == i or j in dead or geoms[j].area > g.area:
                continue
            m = geoms[j].area
            if m > 0 and g.intersection(geoms[j]).area / m > thr:
                dead.add(j)
    return [g for i, g in enumerate(geoms) if i not in dead]


# ── endpoints ────────────────────────────────────────────────────
@router.get("/health")
def health():
    return {
        "status": "ok",
        "model": "HiSup HRNetV2-W48, fine-tuned on Ongole drone imagery",
        "task": "building footprint delineation (instances, not semantics)",
        "weights": os.path.basename(WEIGHTS),
        "weights_present": os.path.exists(WEIGHTS),
        # Two checkpoints, chosen by what the imagery is: drone keeps the
        # drone fine-tune, satellite uses the 2017/2026 satellite fine-tune
        # that the change-detection task also runs on.
        "variants": {name: {"weights": os.path.basename(v["weights"]),
                            "present": os.path.exists(v["weights"]),
                            "loaded": bool(_models.get(name)),
                            "note": v["note"]}
                     for name, v in VARIANTS.items()},
        "device": DEVICE,
        "load": LOAD_INFO,
        "defaults": {"scales": SCALES, "min_votes": MIN_VOTES,
                     "core": CORE, "lo": LO, "core_m2": CORE_M2},
        "held_out": {"precision": 0.792, "recall": 0.831, "f1": 0.811,
                     "note": "450 buildings outside the training footprint; "
                             "0.759 on a second window of 653"},
    }


@router.post("/reload")
def reload_weights():
    """Pick up a new checkpoint without restarting the server.

    Training produces a better model every few days. Copying the file over
    weights/hisup_ongole.pth and calling this is the whole update procedure.
    """
    with _lock:
        _models.clear()
        LOAD_INFO.update(loaded=False)
        for name, v in VARIANTS.items():
            LOADS[name] = {"loaded": False, "weights": v["weights"]}
    return {"reloaded": True,
            "variants": {name: {"weights": v["weights"],
                                "present": os.path.exists(v["weights"]),
                                "mtime": (os.path.getmtime(v["weights"])
                                          if os.path.exists(v["weights"]) else None)}
                         for name, v in VARIANTS.items()},
            "note": "the next request loads them"}


# The resize factor search. The network represents buildings 30-100 px across
# and an Ongole house is ~63 px at the resolution that scored best, so the
# factor that puts the median detection near 63 px is the one to run at.
AUTO_TARGET_PX = 63.0
AUTO_FACTORS = (0.15, 0.22, 0.33, 0.5, 0.75, 1.0, 1.5, 2.2)
AUTO_PROBE = 1024          # probe a centre crop: the search costs the same for any image


def _decode(raw, filename=""):
    """Decode an upload to RGB, and read its real GSD when the file carries one.

    A GeoTIFF states its own ground resolution in its transform, which is
    better than anything we could infer - so for TIFFs go through rasterio
    first and only fall back to the generic decoder. This is also what lets a
    full-size orthophoto tile load at all: cv2 has no notion of a BigTIFF.
    """
    ext = os.path.splitext(filename or "")[1].lower()
    if ext in (".tif", ".tiff"):
        import tempfile
        import rasterio
        from rasterio.enums import Resampling
        fd, tmp = tempfile.mkstemp(suffix=ext)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(raw)
            with rasterio.open(tmp) as src:
                gsd, geo = None, None
                if src.crs:
                    a = abs(src.transform.a)
                    if src.crs.is_geographic:          # degrees -> metres at this latitude
                        lat = (src.bounds.top + src.bounds.bottom) / 2
                        a = a * 111320 * float(np.cos(np.radians(lat)))
                    gsd = float(a)
                    # Kept so the result can be put on the map at the place it
                    # came from, instead of only in the upload's own pixels.
                    geo = {"transform": list(src.transform)[:6], "crs": src.crs.to_string()}
                n = min(3, src.count)
                arr = src.read(list(range(1, n + 1)), out_dtype="uint8",
                               resampling=Resampling.average)
                if n == 1:
                    arr = np.repeat(arr, 3, axis=0)
                return np.ascontiguousarray(np.transpose(arr[:3], (1, 2, 0))), gsd, geo
        except Exception as e:
            print(f"[hisup] rasterio could not read {filename}: {e}", flush=True)
        finally:
            try:
                os.remove(tmp)
            except OSError:
                pass

    arr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        raise HTTPException(400, f"could not decode {filename or 'the image'}")
    return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB), None, None


def _auto_factor(img, core, lo):
    """Work out how much to resize an image whose ground resolution is unknown.

    Detect on a small centre crop at a ladder of factors and keep the one whose
    buildings come out closest to the size the network was trained to see. A
    wrong guess shows up clearly: too coarse and nothing is found, too fine and
    the few detections are enormous. Scoring on detection count alone would
    always pick the finest factor, so count is weighted by how far the median
    building is from the trained size, on a log scale because being 2x too big
    and 2x too small are equally wrong.
    """
    H, W = img.shape[:2]
    y0 = max(0, (H - AUTO_PROBE) // 2)
    x0 = max(0, (W - AUTO_PROBE) // 2)
    crop = img[y0:y0 + AUTO_PROBE, x0:x0 + AUTO_PROBE]

    best, best_score, tried = 1.0, -1.0, []
    for f in AUTO_FACTORS:
        h, w = int(crop.shape[0] * f), int(crop.shape[1] * f)
        if min(h, w) < TILE // 2:
            continue
        im = cv2.resize(crop, (w, h), interpolation=(cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC))
        try:
            px = _detect_one(im, 0.125, core, lo, CORE_M2)
        except Exception as e:
            print(f"[hisup] auto probe failed at {f}: {e}", flush=True)
            continue
        polys = _dedup(_to_shapely(px, 1.0))
        if len(polys) < 2:
            tried.append({"factor": f, "n": len(polys), "score": 0.0})
            continue
        med_px = float(np.median([np.sqrt(g.area) for g in polys]))
        fit = np.exp(-((np.log(max(med_px, 1.0) / AUTO_TARGET_PX)) ** 2) / 0.5)
        score = len(polys) * fit
        tried.append({"factor": f, "n": len(polys), "median_px": round(med_px, 1),
                      "score": round(float(score), 2)})
        if score > best_score:
            best, best_score = f, score
    return best, tried


def _world_geojson(polys, geo):
    """The same footprints in EPSG:4326, for dropping straight on the map.

    Only possible when the upload was georeferenced; a plain PNG has no place
    in the world and gets pixel coordinates alone.
    """
    if not polys or not geo:
        return None
    try:
        import geopandas as gpd
        from affine import Affine as _A
        import shapely
        T = _A(*geo["transform"])
        out = []
        for g in polys:
            xy = list(g.exterior.coords)
            out.append(shapely.Polygon([T * (x, y) for x, y in xy]))
        s = gpd.GeoSeries(out, crs=geo["crs"]).to_crs(4326)
        return json.loads(gpd.GeoDataFrame(
            {"area_m2": [round(p.area, 1) for p in out]}, geometry=list(s), crs=4326).to_json())
    except Exception as e:
        print(f"[hisup] could not georeference the result: {e}", flush=True)
        return None


@router.post("/predict")
async def predict(
    file: UploadFile = File(...),
    gsd: float = Form(0.0),
    scales: str = Form(""),
    min_votes: int = Form(0),
    core: float = Form(0.0),
    lo: float = Form(0.0),
    regularize_out: bool = Form(True),
):
    """Delineate buildings in an uploaded image.

    `gsd` is the ground sample distance of the upload in metres per pixel.
    It no longer has to be supplied: a GeoTIFF states its own, and for
    everything else the resolution is found by probing (`_auto_factor`).
    Passing it explicitly still wins, since a known value beats a measured one.
    """
    raw = await file.read()
    img, geo_gsd, geo = _decode(raw, file.filename or "")

    want = [float(x) for x in scales.split(",") if x.strip()] or SCALES
    mv = min_votes or MIN_VOTES
    co = core or CORE
    l0 = lo or LO

    probe = None
    if gsd > 0:
        src_gsd, gsd_source = gsd, "declared"
    elif geo_gsd and geo_gsd > 0:
        src_gsd, gsd_source = geo_gsd, "georeferenced"
    else:
        f, probe = _auto_factor(img, co, l0)
        src_gsd, gsd_source = f * 0.125, "auto"

    t0 = time.time()
    passes = []
    for target in want:
        f = src_gsd / target            # >1 upsamples, <1 downsamples
        if abs(f - 1.0) < 0.02:
            im = img
        else:
            w = max(64, int(round(img.shape[1] * f)))
            h = max(64, int(round(img.shape[0] * f)))
            im = cv2.resize(img, (w, h), interpolation=(
                cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC))
        px = _detect_one(im, target, co, l0, CORE_M2)
        # back to the source pixel grid so the passes are comparable
        passes.append(_dedup(_to_shapely(px, 1.0 / f if f else 1.0)))

    merged, votes = _vote(passes, 0.5, mv) if len(passes) > 1 else (passes[0], [])

    # Kept so the client can show what the detector drew before the
    # regularizer squared it off - the two stages the pipeline actually has.
    raw_polys = list(merged)

    if regularize_out and merged:
        # The server already carries a block-consistent rectilinear
        # regularizer; reuse it rather than shipping a second one. Its
        # distances are metric, so they are converted from metres to the
        # pixels these polygons are expressed in.
        try:
            from regularize import regularize_all
            px = max(src_gsd, 1e-6)
            reg, _methods = regularize_all(merged,
                                           neighbour_m=25.0 / px,
                                           simplify=0.30 / px,
                                           min_edge=0.80 / px,
                                           min_iou=0.65)
            # regularize() returns None where it refuses to change a shape
            merged = [r if r is not None and not r.is_empty else g
                      for r, g in zip(reg, merged)]
        except Exception as e:
            print(f"[hisup] regularization skipped: {e}", flush=True)

    raw_feats = [{"type": "Feature", "properties": {"building_id": i},
                  "geometry": {"type": "Polygon",
                               "coordinates": [[[round(x, 2), round(y, 2)]
                                                for x, y in g.exterior.coords]]}}
                 for i, g in enumerate(raw_polys, 1)]

    feats = []
    for i, g in enumerate(merged, 1):
        feats.append({
            "type": "Feature",
            "properties": {"building_id": i,
                           "area_px2": round(g.area, 1),
                           "area_m2": round(g.area * src_gsd * src_gsd, 1),
                           "n_vertices": len(g.exterior.coords) - 1},
            "geometry": {"type": "Polygon",
                         "coordinates": [[[round(x, 2), round(y, 2)]
                                          for x, y in g.exterior.coords]]},
        })

    return JSONResponse({
        "ok": True,
        "model": "hisup",
        "count": len(feats),
        "seconds": round(time.time() - t0, 1),
        "image": {"width": img.shape[1], "height": img.shape[0], "gsd": src_gsd,
                  "gsd_source": gsd_source},
        "settings": {"scales": want, "min_votes": mv, "core": co, "lo": l0},
        "auto": probe,
        "geojson": {"type": "FeatureCollection", "features": feats},
        "geojson_raw": {"type": "FeatureCollection", "features": raw_feats},
        "geo": _world_geojson(merged, geo) if geo else None,
    })


# ── running over an area of a registered orthomosaic ─────────────
#
# These sit on the /hisup router rather than the generic /jobs API on purpose.
# /jobs requires SP_API_KEY, which a browser cannot hold without publishing it,
# and /hisup/* is already the unauthenticated model surface that the data
# server proxies - so an area job reaches the same place a single upload does.

def _pick_imagery(aoi_geojson, imagery_id=None):
    """Which registered raster covers the drawn area."""
    import db
    if imagery_id:
        img = db.get_imagery(imagery_id)
        if not img:
            raise HTTPException(404, f"no imagery {imagery_id}")
        return img

    import shapely
    g = shapely.geometry.shape(aoi_geojson.get("geometry", aoi_geojson))
    best, best_gsd = None, None
    for row in db.list_imagery():
        r = dict(row)
        if r.get("status") != "ready" or not r.get("bounds"):
            continue
        b = r["bounds"] if isinstance(r["bounds"], (list, tuple)) else json.loads(r["bounds"])
        if not shapely.box(*b).intersects(g):
            continue
        # Finest ground resolution wins: it is the one with the detail the
        # model was tuned on, and the job downsamples to 12.5 cm anyway.
        if best is None or (r.get("gsd_m") or 9e9) < best_gsd:
            best, best_gsd = r, (r.get("gsd_m") or 9e9)
    if not best:
        raise HTTPException(404, "no ingested imagery covers that area")
    return best


# Models that can run over a drawn area, and what the map should call them.
# What the platform offers, and the only wording the user ever sees.
#
# Two rules this list exists to hold:
#
#   1. No architecture or checkpoint names. A note says what the task is for
#      and what it returns, never what it is built from. Which network does
#      the work is ours, and naming it tells a reader nothing they can act on.
#
#   2. Nothing here is served by the retired five-class segmentation network.
#      Building change and vegetation change are differenced from the
#      land-cover classes instead, on the same grid as everything else, so
#      the three change products and the land-cover map agree.
AREA_TASKS = {
    "hisup":   {"label": "Building delineation", "kind": "vector",
                "note": "individual building footprints as separate polygons, "
                        "not one merged mask - trained on our own city survey"},
    "roadnet": {"label": "Road extraction", "kind": "vector",
                "note": "carriageway surface and centrelines. The detector was "
                        "retrained on this city's own 2017 and 2026 satellite "
                        "imagery as well as the drone survey, so it reads the "
                        "hazier older imagery far better than before and no "
                        "longer mistakes railway track for road."},
    "parking": {"label": "Parking lot detection", "kind": "vector",
                "note": "parking lots as polygons, each confirmed by the vehicles "
                        "parked in it and kept off the streets. Needs the drone "
                        "survey: a vehicle has to be visible at 6 cm"},
    "pothole": {"label": "Road damage (potholes & cracks)", "kind": "vector",
                "note": "potholes, longitudinal, transverse and alligator cracks "
                        "and repaired patches on the roads in the area, each a "
                        "box with its size and confidence; detections off the "
                        "carriageway are dropped. Needs drone imagery - a "
                        "pothole is a few pixels wide at satellite resolution"},
    "openplot": {"label": "Open plot detection", "kind": "vector",
                 "note": "vacant and undeveloped plots as separate polygons, each "
                         "with its own boundary and a confidence score"},
    "landcover": {"label": "Land-use classification", "kind": "raster",
                  "note": "bareland / rangeland / developed / road / tree / water / "
                          "agriculture / building. A raster product: every pixel is "
                          "classified and drawn as a coloured overlay, downloadable "
                          "as a GeoTIFF with its own colour table. No vectors - pass "
                          "vectorize:[...] to get a GeoPackage as well. The building "
                          "and road classes come from two detectors trained on this "
                          "city for those two things alone; the other six classes "
                          "come from the general land-cover model."},
    "water": {"label": "Water detection", "kind": "raster",
              "note": "Tanks, ponds and channels as they stand on one date. "
                      "This is the land-cover model with every other class "
                      "set aside - the same weights and the same `water` "
                      "class that water change is computed from, so the "
                      "single-date layer and the change layer can never "
                      "disagree about where a tank is. Draws as an overlay; "
                      "each water body also comes out as a polygon."},
    "waterquality": {
        "label": "Water quality (Sentinel-2)", "kind": "raster",
        "picks": ["date"],
        "dates_from": "sentinel",
        "note": "Turbidity and chlorophyll over the water, graded on a "
                "five-step scale and drawn in colour on top of the detected "
                "water. Finds the water first with the land-cover model on "
                "this host's own imagery, then reads Sentinel-2 at 10 m for "
                "the date you pick - the red edge where algae show is not in "
                "an aerial photograph, whatever its resolution. These are "
                "optical indicators of how turbid and how green the water "
                "looks, not a laboratory water quality index: they say "
                "nothing about dissolved oxygen, coliform or pH.",
    },
    "waterchange": {"label": "Water change & encroachment (2 epochs)", "kind": "raster",
                    "needs": ["imagery_id", "imagery_id_b"],
                    "note": "Water gained, lost, encroached or receded between two "
                            "dates. Both epochs are classified on one shared grid, "
                            "and what REPLACED the water decides the verdict: built "
                            "over is encroachment, bare or vegetated is recession. "
                            "Draws as a coloured overlay; each finding also comes "
                            "out as a polygon."},
    "buildingchange": {"label": "Building change (2 epochs)", "kind": "raster",
                       "needs": ["imagery_id", "imagery_id_b"],
                       "note": "New, demolished and enlarged buildings between two "
                               "dates. Individual footprints are drawn on each date "
                               "and matched as whole buildings, with a two-metre "
                               "tolerance so a roof leaning a different way on the "
                               "two passes is not read as a demolition beside a new "
                               "build. Overlay plus a polygon for every finding."},
    "roadchange": {"label": "Road change (2 epochs)", "kind": "vector",
                   "needs": ["imagery_id", "imagery_id_b"],
                   "note": "New road, road that is gone, and carriageway that "
                           "widened between two dates. The same road "
                           "extractor runs on each date and the two networks "
                           "are differenced - not matched as objects, because "
                           "widening a road does not create a second road. "
                           "Each finding is a 25 m piece of centreline, so a "
                           "road extended at one end reports the extension "
                           "and not the whole road. Width is only compared "
                           "when both dates are the same kind of imagery: a "
                           "width measured on 3 cm drone against one measured "
                           "on 30 cm satellite reports the resolution gap."},
    "floorchange": {
        "label": "Building floor change",
        "kind": "vector",
        # The floor records this host can compare. The survey is always
        # offered; the elevation surveys are read from the height server at
        # request time, so the list cannot claim a surface the server does
        # not hold - which is exactly how this ended up hardwired to one
        # pair in the first place.
        "epochs": [
            {"id": "survey_2017", "label": "2017 municipal survey",
             "note": "floors counted on the ground by the ULB"},
        ],
        "epochs_from": "height",
        "picks": ["epoch_a", "epoch_b"],
        "note": "Floors per building between two records, with the survey's "
                "land use, ward and locality carried through. Reads no "
                "imagery - pick the two records to compare. The earlier one "
                "may be the 2017 municipal survey, where the floors were "
                "counted on the ground, or any elevation survey this host "
                "serves; the later one is an elevation survey. Against the "
                "municipal survey a building is only called grown where its "
                "measured height is an outlier for its own recorded floor "
                "class, because one side was counted and the other inferred. "
                "Between two surfaces both sides are inferred, so the bar is "
                "measured from the buildings that did not change. The ward "
                "table is the reliable reading; the pins are prompts to "
                "check."},
    "scene3d": {"label": "3D city model", "kind": "vector",
                "note": "The drawn area rebuilt in 3D on the basemap. Buildings come "
                        "from this platform's building delineation and open plots "
                        "from its open plot model; trees, cars, trucks and buses are "
                        "found by name. Each is drawn on the map as it is found, then "
                        "rebuilt as a 3D model fitted to its outline, appearing one by "
                        "one; every open plot gets a fence along its boundary. Switch "
                        "to 3D view to tilt and turn around. Best on the drone survey. "
                        "Heights are read from a top-down photograph, so treat them as "
                        "approximate. About 10 s per model - keep the area to a few "
                        "hundred metres for a run of under half an hour."},
    "vegchange": {"label": "Vegetation change (2 epochs)", "kind": "raster",
                  "needs": ["imagery_id", "imagery_id_b"],
                  "note": "Green cover gained and lost between two dates - tree, "
                          "scrub and crop counted together, so a field turning to "
                          "scrub is not reported as a loss. Green that was built "
                          "over is separated from green that became bare ground."},
}

area_router = APIRouter(prefix="/area", tags=["area"])

# Below this, report elapsed only and no estimate. Above the largest opening
# "started" marker any task sets (0.04, building change), and below the first
# real reading of every task that counts windows (done/n, so 1/n on a job
# worth estimating). Deliberately not imported from jobs.py: the rule is
# "too early to extrapolate", not "equal to that one marker".
ETA_MIN_PROGRESS = 0.06


@area_router.get("/sentinel-dates")
def sentinel_dates(bbox: str, start: str = "", end: str = "",
                   maxcc: int = 60, limit: int = 40):
    """Which Sentinel-2 passes exist over this box, newest first.

    The date picker calls this instead of showing a calendar. Sentinel-2
    revisits every few days, so most dates have no pass at all; offering a
    free calendar means most picks return an empty raster and a run that
    failed for a reason nothing on the screen explains.

    Cloud cover comes back with each date because it decides whether a pass
    is worth using - a 90 % cloudy scene is a date that exists and tells you
    nothing about the water.
    """
    import datetime as _dt

    import sentinel
    if not sentinel.configured():
        return {"configured": False, "dates": [],
                "why": "this server has no Copernicus credentials"}
    try:
        b = [float(x) for x in bbox.split(",")]
        if len(b) != 4:
            raise ValueError
    except ValueError:
        raise HTTPException(400, "bbox must be minx,miny,maxx,maxy in EPSG:4326")
    if not end:
        end = _dt.date.today().isoformat()
    if not start:
        start = (_dt.date.fromisoformat(end) - _dt.timedelta(days=180)).isoformat()
    try:
        rows = sentinel.search_dates(b, start=start, end=end,
                                     maxcc=maxcc, limit=limit)
    except Exception as e:
        return {"configured": True, "dates": [], "why": str(e)}
    return {"configured": True, "start": start, "end": end, "dates": rows}


@area_router.get("/tasks")
def area_tasks():
    """What the map may offer, so the list cannot drift from what runs.

    A task marked `epochs_from: "height"` has its epoch list completed here
    from the surveys the height server is actually serving, rather than from
    a literal in this file. Floor change was hardwired to one pair because
    the list was a literal and the host gained two more surfaces afterwards;
    reading it live is what stops that happening again.
    """
    import sentinel as _sen
    out = []
    served = None
    for k, v in AREA_TASKS.items():
        v = dict(v)
        # A task that needs an outside service says here whether that
        # service is actually reachable, so the map can grey the option with
        # a reason instead of offering a run that is certain to fail.
        if v.pop("dates_from", None) == "sentinel":
            v["dates_from"] = "sentinel"
            v["available"] = bool(_sen.configured())
            if not v["available"]:
                v["unavailable_why"] = (
                    "this server has no Copernicus credentials, so Sentinel-2 "
                    "cannot be read. Water detection on its own still works.")
        if k == "scene3d":
            import scene3d as _s3
            ok, why = _s3.available()
            if not ok:
                # The detectors still run; only the 3D step is missing.
                v["note"] = v["note"] + " On this server: " + why + \
                    ", so the run finds the objects and stands them as raised outlines."
        if v.pop("epochs_from", None) == "height":
            if served is None:
                try:
                    import height as H
                    served = [e for e in H.epochs(force=True) if e.get("ready")]
                except Exception as e:                           # noqa: BLE001
                    print("[tasks] height epochs unavailable: %s" % e, flush=True)
                    served = []
            v["epochs"] = list(v.get("epochs") or []) + [
                {"id": e["key"],
                 "label": e.get("label") or e["key"],
                 "year": e.get("year"), "platform": e.get("platform"),
                 "gsd_m": e.get("gsd_m"),
                 "note": e.get("note") or "height measured from the surface model"}
                for e in served]
        out.append(dict(id=k, **v))
    return {"tasks": out}


@area_router.get("/imagery")
def area_imagery():
    """The rasters a job can be run on, so a client can offer a choice.

    This duplicates /imagery on purpose. That route is NOT proxied by the data
    server - both servers answer it from their own store and the data server's
    answer is the right one for the map - but `imagery_id` has to be one of
    THIS server's ids for _pick_imagery to find it. Living under /area, which
    is proxied, is what makes the choice reachable from QGIS and the webapp.
    Registered above /area/{jid} so "imagery" is not read as a job id.

    Without this, every run silently takes the finest raster that intersects
    the area - which with 3 cm drone cover means the satellite epochs can
    never be selected at all, however much the operator wants to compare them.
    """
    import db
    out = []
    for row in db.list_imagery():
        r = dict(row)
        if r.get("status") != "ready":
            continue
        b = r.get("bounds")
        if isinstance(b, str):
            try:
                b = json.loads(b)
            except ValueError:
                b = None
        out.append({"id": r.get("id"), "name": r.get("name"),
                    "kind": r.get("kind"), "gsd_m": r.get("gsd_m"),
                    "bounds": b, "district": r.get("district")})
    # Finest first: the same order _pick_imagery would choose in, so the top
    # entry is what "auto" gives you.
    out.sort(key=lambda r: (r.get("gsd_m") is None, r.get("gsd_m") or 9e9))
    return {"imagery": out}


@area_router.post("")
@router.post("/area")
async def area_start(payload: dict = Body(...)):
    """Queue a model run over a drawn polygon (EPSG:4326)."""
    import db
    import jobs

    aoi = payload.get("aoi")
    if not aoi:
        raise HTTPException(400, "send an 'aoi' polygon as GeoJSON (EPSG:4326)")
    img = _pick_imagery(aoi, payload.get("imagery_id"))

    params = {"aoi": aoi, "regularize": bool(payload.get("regularize", True))}
    # reg_mode and threshold belong to the road model; the others to HiSup.
    # Both are carried on the same job row, and each task reads what it knows.
    for k in ("scales", "min_votes", "core", "lo", "work_gsd_m", "window",
              "reg_mode", "threshold", "vectorize", "min_area_m2",
              # Building delineation: the smallest footprint allowed out, and
              # the narrowest. Defaults are measured against the surveyed
              # records (see buildings.MIN_BUILDING_M2); 0 turns either off.
              "min_width_m",
              # Which elevation survey a detection run measures heights
              # against. Left out, the run picks the one matching its
              # imagery's own date and sensor.
              "height_epoch",
              # Floor change: the two floor records to compare. epoch_a may
              # be "survey_2017" or an elevation survey key; epoch_b is an
              # elevation survey key. Left out, the pair is the original
              # 2017 survey against the 2022 drone DSM.
              "epoch_a", "epoch_b",
              "imagery_id_b", "min_water_m2", "min_change_m2",
              # building change: SAM confidence, roof-lean match tolerance,
              # and the two tile sizes. All optional - left out, the run uses
              # the values the model was validated with.
              "conf", "lean_tol_m", "tile_size", "chunk_px",
              # An explicit co-registration (dx, dy) in metres instead
              # of the measured one, for reproducing a published run
              # exactly. Left out, the shift is measured, which is
              # what any real pair of scenes needs.
              "shift_m",
              # Buildings: cut a footprint on the boundary of the
              # drawn area to that boundary, instead of keeping the
              # whole building whose centre is inside it.
              "clip_aoi",
              # Building delineation internals, for sweeps: the
              # smallest confident core and the model chip.
              "core_m2", "tile_px", "overlap_px", "hisup_only", "align", "tiling",
              # Which segmenter pairs with HiSup, and SAM 2.1's own
              # generator settings. Comparison knobs, for the same
              # reason as the two below: without them here a sweep
              # asking for a different backend gets the default one
              # and reports it as the backend it asked for.
              "suite_backend", "sam2_points", "sam2_pred_iou",
              "sam2_stability", "sam_overlap",
              # Water quality: which Sentinel-2 date to read, and how many
              # days either side of it to accept if that exact pass is
              # cloudy. Without these the task has no input at all.
              "date", "window_days",
              # Turn the v2 package's shadow/vegetation/shape filter off,
              # for a comparison against the unfiltered detection.
              "shadow_filter",
              # Which detector draws satellite footprints: "hisup"
              # (the v2 package's watershed pipeline, HiSup weights
              # only) or "sam3" (the previous path), for comparing
              # the two on the same ground.
              "sat_detector", "sat_lo", "sat_core",
              # Which detector draws DRONE footprints: "v4" is the
              # fine-tuned package, anything else leaves the default.
              # The rest are its own thresholds, overridable for a
              # comparison but never changed silently.
              "drone_detector", "v4_full_conf", "v4_zoom_conf",
              "v4_unmerge_conf", "v4_min_px", "v4_exg_max", "v4_step",
              # Which land-cover classes survive into the result. Water
              # detection is this set to ["water"].
              "only_classes",
              # The polygon-score floor inside the HiSup-native path. See
              # _detect_one: swept against the drone checkpoint, and the
              # satellite one's masks are flatter, so a satellite run needs to
              # be able to move it or a sweep measures this constant rather
              # than the model.
              "score_min",
              # Building delineation: which checkpoint, and the resolutions to
              # run it at. Both are for deliberate comparisons - the task
              # picks them from the imagery on its own - but they have to
              # survive this filter to be worth having. They did not, so a
              # run that asked for the other checkpoint silently got the
              # default one and looked identical, which is how a comparison
              # quietly becomes a tautology.
              "hisup_variant", "hisup_scales",
              # The recall pass a change run needs: the two SAM acceptance
              # scores and the HiSup prior threshold, plus the switches for
              # the overlap repair and the height lookup. Every one of these
              # was read by the task and dropped here, so a job that asked
              # for them got the defaults and looked identical - the same
              # way `hisup_variant` once did.
              "bldg_thresh", "score_hi", "score_lo", "repair", "height",
              # Roads, "neat" mode (roadneat.py): road ends, bend rounding,
              # width snapping and how close two junction points have to be
              # to become one. Defaults are the road package's own, so these
              # are only for deliberate comparisons - but an option the
              # server reads and this filter drops is the trap described
              # above, and it is cheaper to list them than to find out.
              "caps", "smooth_bends", "snap_widths", "junction_m",
              # Building change: measure height on both dates, and reject
              # detections that are not buildings. Both default ON, so these
              # exist to turn them OFF - which is exactly the case that would
              # fail silently if they were not listed.
              "heights", "filter_changes",
              # Building change: which comparison to run. "vector" (the
              # default) differences the delineation each epoch gets on its
              # own; "raster" is the original suite path, kept so a published
              # run can be reproduced exactly.
              "method",
              # Building change, vector mode: the over-eager second read that
              # tells a missed detection from a real absence. "t1" (default)
              # guards new builds, "both" also guards demolitions at the cost
              # of another pass, false turns it off.
              "recall",
              # Road change. The segment length a finding is reported at, how
              # much of a segment's corridor has to sit on the other date's
              # surface to count as present, the width increase worth calling
              # widening, and the shortest run kept.
              "seg_m", "cover", "widen_m", "min_run_m"):
        if payload.get(k) not in (None, "", []):
            params[k] = payload[k]

    task = payload.get("task") or "hisup"
    if task not in AREA_TASKS:
        raise HTTPException(400, f"task must be one of {', '.join(AREA_TASKS)}")

    jid = db.add_job(img["id"], task, params)
    jobs.ensure_worker()
    return {"id": jid, "task": task, "status": "queued",
            "imagery": {"id": img["id"], "name": img["name"],
                        "gsd_m": img["gsd_m"]}}


@area_router.get("/queue")
@router.get("/area/queue")
def area_queue():
    """Everything queued or running on THIS machine, newest first.

    Deliberately under /area rather than on /jobs. The data server in front
    of this one answers /jobs from its own store - a catalogue of result
    files on disk, every one of them "done" - so a webapp asking there for
    pending work is told there is none while a job runs. /area is one of the
    prefixes that server passes straight through, so this reaches the real
    queue.

    Registered BEFORE /area/{jid}, or "queue" is read as a job id.
    """
    import db
    rows = [j for j in db.list_jobs() if j.get("status") in ("queued", "running")]
    return [{"id": j["id"], "task": j.get("task"), "status": j.get("status"),
             "progress": j.get("progress"), "message": j.get("message"),
             "imagery_id": j.get("imagery_id"), "created": j.get("created")}
            for j in rows]


@area_router.get("/{jid}")
@router.get("/area/{jid}")
def area_status(jid: str):
    """Progress for the map's progress bar, with an estimate of what is left.

    The estimate is elapsed/progress, which is honest once progress reflects
    finished work: every window costs about the same - same pixel count, same
    four passes. It is NOT honest before then. A task may set a small opening
    value to mean "started", and dividing elapsed by that marker produces a
    number with no measurement in it: building change on a one-chunk AOI sat
    at 0.04 and told the map "~41m left" for a run that took 135 s. So no
    estimate below ETA_MIN_PROGRESS - an estimate needs two readings, and a
    start marker is one. Elapsed still shows, which is the honest part.
    """
    import db
    row = db.get_job(jid)
    if not row:
        raise HTTPException(404, "no such job")
    j = dict(row)
    p = float(j.get("progress") or 0.0)
    started = j.get("started") or 0
    elapsed = (time.time() - started) if started else 0
    eta = None
    if j.get("status") == "running" and ETA_MIN_PROGRESS <= p < 1:
        eta = max(0, round(elapsed / p - elapsed))
    stats = j.get("stats")
    if isinstance(stats, str):
        try:
            stats = json.loads(stats)
        except ValueError:
            stats = None
    # Whether a footprint from this job may be measured, and against which
    # elevation survey. The webapp asks this endpoint before it measures
    # anything, so this answer decides whether a run gets heights at all.
    #
    # This used to read `variant_for(kind) != "satellite"` - the drone-only
    # rule. That was right when the host served one surface, the 2022 drone
    # flight, and measuring a satellite footprint against it would have
    # returned a 2022 height under a 2017 label. It became wrong the moment
    # the host gained a 2017 and a 2026 satellite nDSM: that single line then
    # made every satellite run report "Heights come from the 2022 drone
    # survey ... only measured on drone imagery" while a surface of exactly
    # that run's own vintage sat on disk, registered and ready, unused.
    #
    # The webapp had the same rule and gave it up for this reason - a rule in
    # two places drifts. It was left behind here, which put it back in two
    # places with the stale copy answering. So it is now asked of the one
    # thing that knows: the height server's epoch table.
    img = db.get_imagery(j.get("imagery_id"))
    imgd = dict(img) if img else {}
    kind = imgd.get("kind") or ""
    jparams = j.get("params")
    if isinstance(jparams, str):
        try:
            jparams = json.loads(jparams)
        except ValueError:
            jparams = {}
    epoch = (jparams or {}).get("height_epoch")
    label, why = None, ""
    try:
        import height as H
        # _epoch_year rather than a second copy of the date rule here; the
        # detection path resolves the epoch with exactly these two inputs.
        import jobs as J
        if not epoch:
            epoch = H.epoch_for(year=J._epoch_year(imgd), platform=kind)
        if epoch:
            # epochs() returns a LIST of epoch dicts, not a wrapper object.
            for e in (H.epochs() or []):
                if e.get("key") == epoch:
                    label = e.get("label")
                    break
    except Exception as e:                                       # noqa: BLE001
        epoch = None
        why = "the height server could not be reached (%s)" % e
    apply_h = bool(epoch)
    if not apply_h and not why:
        why = ("No elevation survey on this host covers %s imagery of %s, so "
               "a height here would be read off a surface of the wrong date."
               % (kind or "this", J._epoch_year(imgd) or "this vintage"))
    return {"id": jid, "status": j.get("status"), "progress": round(p, 4),
            "percent": round(p * 100, 1), "elapsed_s": round(elapsed),
            "eta_s": eta, "message": j.get("message"),
            "buildings": ((stats or {}).get("features") or {}).get("buildings"),
            "windows": (stats or {}).get("windows"), "stats": stats,
            "imagery_kind": kind,
            "heights": {"apply": apply_h, "epoch": epoch, "label": label,
                        "why": "" if apply_h else why}}


@area_router.post("/{jid}/cancel")
@router.post("/area/{jid}/cancel")
def area_cancel(jid: str):
    import db
    row = db.get_job(jid)
    if not row:
        raise HTTPException(404, "no such job")
    # The runner checks this between windows; there is no way to
    # interrupt one mid-window and no reason to.
    if dict(row).get("status") in ("queued", "running"):
        db.update_job(jid, status="cancelled")
    return {"id": jid, "status": "cancelled"}


@area_router.delete("/{jid}")
@router.delete("/area/{jid}")
def area_delete(jid: str):
    """Delete a run and its results from this node, for good.

    Deleting in the webapp used only to drop the run from the Recent runs
    list; the job row and its GeoPackage stayed here, so the disk never came
    back and the run was still in /area/tasks. This removes both.

    A job still queued or running is cancelled and left alone: the runner
    holds its result directory open between windows, and removing the row
    underneath it would have the worker write into a directory that no
    longer has an owner. Cancel, wait for it to stop, then delete.
    """
    import shutil
    import db
    from config import RESULTS
    row = db.get_job(jid)
    if not row:
        raise HTTPException(404, "no such job")
    row = dict(row)
    if row.get("status") in ("queued", "running"):
        db.update_job(jid, status="cancelled")
        raise HTTPException(409, "that run is still going - it has been "
                                 "cancelled, delete it once it has stopped")
    # Only ever inside RESULTS, and only this job's own directory: the id
    # comes off the wire, and a result_dir recorded by an older version of
    # this server is not to be trusted with shutil.rmtree.
    root = os.path.realpath(str(RESULTS))
    freed, removed = 0, None
    d = os.path.realpath(os.path.join(root, jid))
    if os.path.commonpath([root, d]) == root and os.path.isdir(d):
        for base, _, files in os.walk(d):
            for f in files:
                try:
                    freed += os.path.getsize(os.path.join(base, f))
                except OSError:
                    pass
        shutil.rmtree(d, ignore_errors=True)
        removed = d
    db.delete_job(jid)
    return {"deleted": jid, "results_removed": removed,
            "bytes_freed": freed}


@area_router.post("/{jid}/resume")
@router.post("/area/{jid}/resume")
def area_resume(jid: str):
    """Run a cancelled or failed job again, from the start, on the queue."""
    import db
    import jobs
    row = db.get_job(jid)
    if not row:
        raise HTTPException(404, "no such job")
    st = dict(row).get("status")
    if st in ("cancelled", "failed", "stopped"):
        db.update_job(jid, status="queued", progress=0.0, message="resumed",
                      started=None, finished=None)
        jobs.ensure_worker()
        return {"id": jid, "status": "queued"}
    return {"id": jid, "status": st}


@area_router.get("/{jid}/live")
@router.get("/area/{jid}/live")
def area_live(jid: str, since: int = 0):
    """Buildings found so far, from `since` onwards.

    The map calls this while the job runs and draws what comes back, so a
    minutes-long job shows its work instead of a bar and a wait. Only whole
    lines are returned: the writer appends one complete JSON object per
    building, so a partial last line simply waits for the next call.
    """
    import db
    from config import RESULTS
    row = db.get_job(jid)
    if not row:
        raise HTTPException(404, "no such job")
    j = dict(row)
    path = os.path.join(str(RESULTS), jid, "live.jsonl")
    items, n = [], 0
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if not line.endswith("\n"):
                    break                      # still being written
                n += 1
                if n > since:
                    try:
                        items.append(json.loads(line))
                    except ValueError:
                        break
    p = float(j.get("progress") or 0.0)
    return {"id": jid, "status": j.get("status"), "percent": round(p * 100, 1),
            "next": n, "count": n, "items": items}


@area_router.get("/{jid}/scene3d")
@router.get("/area/{jid}/scene3d")
def area_scene3d(jid: str):
    """A 3D city model run's objects and the models finished so far.

    Polled by the map while the run builds, so each model appears as soon as
    it exists. Under /area so the data server passes it through.
    """
    import db
    import scene3d as S3
    from config import RESULTS
    row = db.get_job(jid)
    if not row:
        raise HTTPException(404, "no such job")
    j = dict(row)
    out = S3.scene_payload(os.path.join(str(RESULTS), jid, "scene3d"))
    out.update(id=jid, status=j.get("status"))
    _model_links(jid, out)
    if out.get("model_store") == "uploading":
        try:
            from main import r2
            r2()
        except Exception:                                            # noqa: BLE001
            out.pop("model_store", None)          # no R2 on this host: nothing to wait for
    return out


# ── 3D models served from the R2 bucket ────────────────────────────────
# A full run is thousands of models (Repalle: 2,724, ~650 MB); pulled through
# the quick tunnel they take a quarter of an hour. Each finished run's models
# are copied to R2 under models3d/<job>/, and the scene payload carries a
# presigned link per model, so the map loads them from Cloudflare directly.
MODELS_KEEP = 3          # runs whose models stay in the bucket (with 2 exports, ~4.5 GB)
_MODELS_UP = {}          # jid -> "uploading" | "failed"


def _models_marker(jid):
    from config import RESULTS
    return os.path.join(str(RESULTS), jid, "scene3d", "models.r2.json")


def models_to_r2(jid):
    """Copy a finished run's models to R2 (idempotent), then keep only the
    newest MODELS_KEEP runs' models there."""
    import glob as _glob
    from concurrent.futures import ThreadPoolExecutor
    from config import RESULTS
    if os.path.exists(_models_marker(jid)) or _MODELS_UP.get(jid) == "uploading":
        return
    try:
        from main import r2, R2_BUCKET
        c = r2()
    except Exception:                                                # noqa: BLE001
        return                                    # no R2 here: the tunnel serves them
    _MODELS_UP[jid] = "uploading"
    try:
        md = os.path.join(str(RESULTS), jid, "scene3d", "models")
        names = sorted(f for f in os.listdir(md) if f.endswith(".glb"))
        prefix = "models3d/%s/" % jid

        def put(f):
            c.upload_file(os.path.join(md, f), R2_BUCKET, prefix + f, ExtraArgs={
                "ContentType": "model/gltf-binary", "CacheControl": "public, max-age=86400"})
        with ThreadPoolExecutor(16) as ex:
            list(ex.map(put, names))
        import scene3d as S3
        ver = S3.scene_payload(os.path.join(str(RESULTS), jid, "scene3d")).get("version", 1)
        with open(_models_marker(jid), "w") as fh:
            json.dump({"prefix": prefix, "n": len(names), "version": ver, "at": time.time()}, fh)
        _MODELS_UP.pop(jid, None)
        print("[scene3d] %d models of %s now load from R2" % (len(names), jid), flush=True)
        # Keep the bucket small: older runs' models go (they fall back to the tunnel).
        marks = sorted(_glob.glob(os.path.join(str(RESULTS), "*", "scene3d", "models.r2.json")),
                       key=lambda m: json.load(open(m)).get("at", 0), reverse=True)
        for m in marks[MODELS_KEEP:]:
            old = json.load(open(m)).get("prefix")
            while old:
                objs = c.list_objects_v2(Bucket=R2_BUCKET, Prefix=old).get("Contents", [])
                if not objs:
                    break
                c.delete_objects(Bucket=R2_BUCKET, Delete={"Objects": [{"Key": o["Key"]} for o in objs]})
            os.remove(m)
            print("[scene3d] removed older run's models from R2: %s" % old, flush=True)
    except Exception as e:                                           # noqa: BLE001
        _MODELS_UP[jid] = "failed"
        print("[scene3d] copying models to R2 failed, the tunnel serves them: %s" % e, flush=True)


def _model_links(jid, payload):
    """Presigned R2 links per model id, or why there are none yet."""
    if payload.get("status") != "done":
        return
    mk = _models_marker(jid)
    if os.path.exists(mk):
        try:
            meta = json.load(open(mk))
            if meta.get("version", 1) != payload.get("version", 1):
                os.remove(mk)                     # models were replaced: copy again
            else:
                from main import r2, R2_BUCKET
                c = r2()
                payload["model_urls"] = {
                    str(m["id"]): c.generate_presigned_url(
                        "get_object", Params={"Bucket": R2_BUCKET,
                                              "Key": "%s%05d.glb" % (meta["prefix"], m["id"])},
                        ExpiresIn=12 * 3600)
                    for m in payload.get("models") or []}
                payload["model_store"] = "r2"
                return
        except Exception:                                            # noqa: BLE001
            return
    if _MODELS_UP.get(jid) == "failed":
        return
    payload["model_store"] = "uploading"
    if _MODELS_UP.get(jid) != "uploading":
        threading.Thread(target=models_to_r2, args=(jid,), name="models-r2-" + jid, daemon=True).start()


@area_router.get("/{jid}/model/{name}")
@router.get("/area/{jid}/model/{name}")
def area_model(jid: str, name: str):
    """One finished 3D model (glTF binary)."""
    import re as _re
    from fastapi.responses import FileResponse
    from config import RESULTS
    if not _re.fullmatch(r"[A-Za-z0-9_]{1,40}", jid) or not _re.fullmatch(r"\d{5}(_r)?\.glb", name):
        raise HTTPException(400, "bad model name")
    path = os.path.join(str(RESULTS), jid, "scene3d", "models", name)
    if not os.path.exists(path):
        raise HTTPException(404, "no such model")
    return FileResponse(path, media_type="model/gltf-binary",
                        headers={"Cache-Control": "public, max-age=300"})


_EXPORTS = {}            # jid -> {"state", "why", "bytes"} for 3D city model packages


def _export_path(jid):
    from config import RESULTS
    return os.path.join(str(RESULTS), jid, "city3d_%s.zip" % jid)


# At most this many 3D packages stay in the R2 bucket; each upload deletes the
# oldest beyond it. A full run packs to ~1.3 GB and the free tier is 10 GB.
EXPORT_KEEP = 2


def _export_to_r2(jid, path):
    """Put the package in the R2 bucket, so the browser downloads it from
    Cloudflare directly - a 1.3 GB zip through the quick tunnel is slow and
    breaks. Returns the object key, or None when R2 is not set up here."""
    try:
        from main import r2, R2_BUCKET
        c = r2()
    except Exception as e:                                           # noqa: BLE001
        print("[export3d] no R2 here, the zip is served through the tunnel: %s" % e, flush=True)
        return None
    key = "exports/city3d_%s.zip" % jid
    c.upload_file(path, R2_BUCKET, key, ExtraArgs={
        "ContentType": "application/zip",
        "ContentDisposition": 'attachment; filename="city3d_%s.zip"' % jid})
    with open(path + ".r2.json", "w") as fh:
        json.dump({"key": key, "at": time.time()}, fh)
    try:                                   # keep only the newest EXPORT_KEEP packages
        objs = c.list_objects_v2(Bucket=R2_BUCKET, Prefix="exports/").get("Contents", [])
        others = [o["Key"] for o in sorted(objs, key=lambda o: o["LastModified"], reverse=True)
                  if o["Key"] != key]
        for old in others[max(EXPORT_KEEP - 1, 0):]:     # the new one + the newest others
            c.delete_object(Bucket=R2_BUCKET, Key=old)
            print("[export3d] removed old package from the bucket: %s" % old, flush=True)
    except Exception as e:                                           # noqa: BLE001
        print("[export3d] could not tidy the bucket: %s" % e, flush=True)
    return key


def _export_state(jid):
    """ready (+ a download link from R2 when it is there) / building / failed / none."""
    p = _export_path(jid)
    if os.path.exists(p):
        out = {"state": "ready", "bytes": os.path.getsize(p)}
        meta = p + ".r2.json"
        if os.path.exists(meta):
            try:
                from main import r2, R2_BUCKET
                key = json.load(open(meta))["key"]
                try:
                    r2().head_object(Bucket=R2_BUCKET, Key=key)
                except Exception:                                    # noqa: BLE001
                    # Removed from the bucket to make room: forget it, so the
                    # next click uploads it again rather than giving a dead link.
                    os.remove(meta)
                    key = None
                if key:
                    out["url"] = r2().generate_presigned_url(
                        "get_object", Params={"Bucket": R2_BUCKET, "Key": key}, ExpiresIn=6 * 3600)
            except Exception:                                        # noqa: BLE001
                pass
        st = _EXPORTS.get(jid) or {}
        if st.get("state") == "uploading":
            return st
        return out
    return _EXPORTS.get(jid) or {"state": "none"}


@area_router.post("/{jid}/export3d")
@router.post("/area/{jid}/export3d")
def area_export3d_start(jid: str):
    """Pack a finished 3D city model run for QGIS (3D Tiles + GeoPackage +
    imagery + a ready project + one scene.glb). Built in the background - a
    large run takes longer than the tunnel's 100 s request limit - then
    downloaded with GET. Reads only finished files; touches no running job."""
    import re as _re
    import db
    from config import RESULTS
    if not _re.fullmatch(r"[A-Za-z0-9_]{1,40}", jid):
        raise HTTPException(400, "bad job id")
    row = db.get_job(jid)
    if not row or dict(row).get("task") != "scene3d":
        raise HTTPException(404, "no such 3D city model run")
    j = dict(row)
    if j.get("status") != "done":
        raise HTTPException(409, "the run has not finished yet - export it when it is done")
    st = _EXPORTS.get(jid)
    if st and st.get("state") in ("building", "uploading"):
        return st
    # A package made with an older QGIS project template is rebuilt, so a fix
    # to the project (2026-12-24: the 3D layer had no 3D renderer) reaches it.
    try:
        import scene3d_export as _X
        # ... and so is one older than the exporter (2026-12-24: QGIS colours).
        newest = max(os.path.getmtime(_X.TEMPLATE), os.path.getmtime(_X.__file__))
        if os.path.exists(_export_path(jid)) and os.path.getmtime(_export_path(jid)) < newest:
            for f in (_export_path(jid), _export_path(jid) + ".r2.json"):
                if os.path.exists(f):
                    os.remove(f)
    except Exception:                                                # noqa: BLE001
        pass
    if os.path.exists(_export_path(jid)):
        if not os.path.exists(_export_path(jid) + ".r2.json"):
            # Built before R2 was set up (or the upload failed): upload now.
            _EXPORTS[jid] = {"state": "uploading"}

            def up():
                try:
                    _export_to_r2(jid, _export_path(jid))
                finally:
                    _EXPORTS.pop(jid, None)
            threading.Thread(target=up, name="export3d-up-" + jid, daemon=True).start()
            return _EXPORTS.get(jid) or _export_state(jid)
        return _export_state(jid)
    _EXPORTS[jid] = {"state": "building"}

    def run():
        try:
            import scene3d_export as X
            img = db.get_imagery(j.get("imagery_id")) if j.get("imagery_id") else None
            img = dict(img) if img else {}
            res = X.build(os.path.join(str(RESULTS), jid, "scene3d"), _export_path(jid),
                          img.get("name") or "3D city model",
                          results_gpkg=os.path.join(str(RESULTS), jid, "results.gpkg"),
                          image_path=img.get("cog_path"))
            _EXPORTS[jid] = {"state": "uploading", "bytes": res["bytes"]}
            try:
                _export_to_r2(jid, _export_path(jid))
            except Exception as e:                                   # noqa: BLE001
                print("[export3d] R2 upload failed, serving through the tunnel: %s" % e, flush=True)
            _EXPORTS.pop(jid, None)
        except Exception as e:                                       # noqa: BLE001
            _EXPORTS[jid] = {"state": "failed", "why": str(e)[:300]}
    threading.Thread(target=run, name="export3d-" + jid, daemon=True).start()
    return _EXPORTS[jid]


@area_router.get("/{jid}/export3d")
@router.get("/area/{jid}/export3d")
def area_export3d_get(jid: str, download: int = 0):
    """The package's state, or with ?download=1 the zip itself."""
    import re as _re
    from fastapi.responses import FileResponse
    if not _re.fullmatch(r"[A-Za-z0-9_]{1,40}", jid):
        raise HTTPException(400, "bad job id")
    p = _export_path(jid)
    if download and os.path.exists(p):
        return FileResponse(p, media_type="application/zip", filename="city3d_%s.zip" % jid)
    return _export_state(jid)


@area_router.get("/{jid}/result.geojson")
@router.get("/area/{jid}/result.geojson")
def area_result(jid: str):
    """The finished footprints in EPSG:4326, ready to drop on the map."""
    import db
    from config import RESULTS
    row = db.get_job(jid)
    if not row:
        raise HTTPException(404, "no such job")
    j = dict(row)
    if j.get("status") != "done":
        raise HTTPException(409, f"job is {j.get('status')}, not done")
    path = os.path.join(str(RESULTS), jid, "results.gpkg")
    if not os.path.exists(path):
        return JSONResponse({"type": "FeatureCollection", "features": []})

    # Segmentation writes one layer per class, HiSup only "buildings". Return
    # them together, each feature tagged, so the map can colour by layer
    # without having to know which model produced the file.
    import geopandas as gpd
    import pyogrio
    feats = []
    import shapely.ops
    for layer in pyogrio.list_layers(path)[:, 0]:
        g = gpd.read_file(path, layer=layer).to_crs(4326)
        # Wound as GeoJSON requires before it leaves the server: exterior
        # ring counter-clockwise, holes clockwise. Mapbox reads holes off the
        # winding, so a polygon stored the other way round is drawn solid -
        # a road network loses its blocks and gains wedges across them. Done
        # here as well as on write so results already on disk draw correctly
        # without being re-run.
        try:
            g["geometry"] = [
                shapely.ops.orient(x, 1.0)
                if x is not None and x.geom_type in ("Polygon", "MultiPolygon")
                else x for x in g.geometry]
        except Exception as e:                                   # noqa: BLE001
            print("[area] ring orientation skipped: %s" % e, flush=True)
        for f in json.loads(g.to_json())["features"]:
            f["properties"] = {**(f.get("properties") or {}), "layer": str(layer)}
            feats.append(f)
    return JSONResponse({"type": "FeatureCollection", "features": feats})
