"""
Building change detection - the model and the per-epoch building extractor.

HiSup gives a semantic building probability and SAM 3.1, prompted with the
word "building", proposes instances; a proposal is kept when SAM is confident
on its own or moderately confident with HiSup backing it. That pairing is the
point of the model: HiSup alone merges terraces, and SAM alone finds
courtyards and shadows as readily as roofs.

The five functions below are copied byte-for-byte from the
Satellite_Change_Detection_Suite (core/ongole_change_pipeline.py). Only
load_models() is this project's own, because the suite reads its weights from
a folder beside itself and here they live in gpu-server/weights.

Source of truth: ml/building-change-suite/core/ongole_change_pipeline.py
"""
import os
import sys
import time

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import shift as nd_shift
from shapely.geometry import MultiPolygon, Polygon
from shapely.strtree import STRtree

from bldgchange_crisp import crisp_regularize_building

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_VENDOR = os.path.join(HERE, "vendor")
if _VENDOR not in sys.path:
    sys.path.insert(0, _VENDOR)

WEIGHT_DIR = os.environ.get("BLDGCHANGE_WEIGHTS") or os.path.join(HERE, "weights", "bldgchange")
# The satellite checkpoint for the change suite. v2 where it is present.
#
# It needs IMAGENET normalisation, not the vendored config's
# [109.730, 103.832, 98.681] / [22.275, 22.124, 23.229] - so a caller that
# loads v2 must hand the extractor a transform built from those statistics
# rather than letting it build the config's. SAT_IS_V2 says which file is
# loaded so the caller can do that without guessing from the path.
_SAT_V2 = os.path.join(WEIGHT_DIR, "hisup_sat_v2.pth")
_SAT_V1 = os.path.join(WEIGHT_DIR, "hisup_finetuned.pth")
_SAT_V3 = os.path.join(WEIGHT_DIR, "hisup_sat_v3.pth")
HISUP_WEIGHTS = os.environ.get(
    "BLDGCHANGE_HISUP_WEIGHTS",
    _SAT_V3 if os.path.exists(_SAT_V3) else
    _SAT_V2 if os.path.exists(_SAT_V2) else _SAT_V1)
# The ImageNet-normalised family: v2 and the V3 package's checkpoint.
SAT_IS_V2 = os.path.basename(HISUP_WEIGHTS).lower() in (
    os.path.basename(_SAT_V2).lower(), os.path.basename(_SAT_V3).lower())
SAM3_WEIGHTS = os.path.join(WEIGHT_DIR, "sam3.1_multiplex_fp16.safetensors")
# SAM 2.1, for the drone pipeline. A different job from SAM 3.1's: there the
# model is told the word "building" and proposes buildings; here it is told
# nothing and proposes every object in the tile, and HiSup's mask is what
# decides which of those proposals is a building. That is why the sam2 branch
# of the extractor intersects each mask with HiSup's and the sam3 branch does
# not - with no text prompt there is nothing else to separate a roof from the
# yard beside it.
SAM2_WEIGHTS = os.environ.get("SAM2_WEIGHTS") or os.path.join(
    HERE, "weights", "sam2", "sam2.1_hiera_large.pt")
# Hydra resolves this inside the installed sam2 package, not on disk here.
SAM2_CONFIG = os.environ.get("SAM2_CONFIG", "configs/sam2.1/sam2.1_hiera_l.yaml")
HISUP_CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bldgchange_hisup.yaml")
# SAM 3.1's text encoder needs the CLIP BPE vocabulary. The sam3 wheel does not
# ship it: model_builder defaults to <site-packages>/assets/, which is empty on
# a clean install, so the load dies with FileNotFoundError. Carry our own copy
# (1.3 MB, MIT, byte-identical to the one in the clip package) so the server
# works under any interpreter rather than only one with the file dropped in by
# hand. Falls back to sam3's default if this copy is ever missing.
BPE_VOCAB = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "assets", "bpe_simple_vocab_16e6.txt.gz")

DEVICE = os.environ.get("SEG_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")

# Defaults lifted from the suite's CLI so a job that passes nothing behaves
# exactly like the validated command line.
CONF = float(os.environ.get("BLDGCHANGE_CONF", "0.18"))
# These are the suite's own tiling and they are NOT varied by card size.
# A 4 GB machine does run building change at 384/1536 - an earlier reading
# that it could not was really PYTORCH_CUDA_ALLOC_CONF=expandable_segments
# breaking the allocator on that card, not the tiles being too big. Shrinking
# them to 256/768 would also have been the wrong fix even if it had worked:
# measured on the same area, 384/1536 gives 91 buildings in T1 against 108 in
# T2, and 256/768 gives 99 against 124. Tiling changes which instances get
# separated, so a per-machine default would quietly make two laptops disagree
# about the same place. One number, every card.
TILE_SIZE = int(os.environ.get("BLDGCHANGE_TILE", "384"))
TILE_OVERLAP = int(os.environ.get("BLDGCHANGE_TILE_OVERLAP", "96"))
CHUNK_PX = int(os.environ.get("BLDGCHANGE_CHUNK", "1536"))
CHUNK_OVERLAP = int(os.environ.get("BLDGCHANGE_CHUNK_OVERLAP", "192"))
LEAN_TOL_M = float(os.environ.get("BLDGCHANGE_LEAN_TOL_M", "2.0"))
MIN_AREA_PX = int(os.environ.get("BLDGCHANGE_MIN_AREA_PX", "35"))

# Resident models, dropped by jobs.free_vram between tasks. SAM 3.1 at
# fp16 plus HiSup is most of a 6 GB card, so nothing else may stay loaded
# alongside them.
_HISUP = None
_SAM = None
# Keyed by backend. A single slot was enough while sam3 was the only engine,
# but a session that runs a satellite job and then a drone job now wants both,
# and `if _SAM is not None: return` would have handed the second job the first
# job's engine - silently, and with no way to tell from the output.
_SAM_BY_BACKEND = {}
LOAD_INFO = {"loaded": False, "hisup": HISUP_WEIGHTS, "sam3": SAM3_WEIGHTS, "device": DEVICE}

# Bound by load_models(), which is also where the vendored HiSup and SAM 3.1
# are first imported - keeping a 2 GB import off the server's startup path.
cfg = None
build_transform = None
to_single_device = None


def weights_present():
    return os.path.exists(HISUP_WEIGHTS) and os.path.exists(SAM3_WEIGHTS)


def sam2_present():
    return os.path.exists(SAM2_WEIGHTS)


def hisup_runtime():
    """cfg, build_transform and to_single_device, which the extractor needs.

    These used to be bound only as a side effect of load_models() loading the
    satellite HiSup. The drone pipeline brings its own HiSup - a different
    checkpoint, loaded by buildings.py - so it needs them without that, or
    the extractor fails on its first line with build_transform being None.
    """
    global cfg, build_transform, to_single_device
    if build_transform is None:
        from hisup.config import cfg as _cfg
        from hisup.dataset.build import build_transform as _bt
        from hisup.utils.comm import to_single_device as _tsd
        cfg, build_transform, to_single_device = _cfg, _bt, _tsd
    return cfg, build_transform, to_single_device


def load_sam2(device=None, points_per_side=None, pred_iou=None,
              stability=None):
    """SAM 2.1's automatic mask generator, loaded once and kept.

    Returned on its own rather than through load_models, because the drone
    pipeline pairs it with the drone HiSup checkpoint and load_models is
    hard-wired to the satellite one.

    The generator settings are the ones that matter for separating houses in
    a dense block, and they are deliberately not SAM's defaults:

      points_per_side 32 is a prompt every 16 px on a 512 tile - at 12.5 cm
      that is a point every 2 m, so a 6 m house still gets several and a
      shared wall between two houses falls between two sets of prompts
      rather than inside one.

      pred_iou_thresh and stability_score_thresh are LOWER than the defaults
      of 0.8/0.95. The model is confident about a whole terrace and much less
      so about where one house in it ends, which is exactly the mask wanted
      here; the default thresholds keep the confident terrace and throw away
      the split. HiSup's mask and the overlap gate are what reject rubbish,
      so this stage can afford to be generous.

      crop_n_layers 0: the extractor already tiles the image itself, and a
      second cropping pass inside each tile multiplies the cost for overlap
      that tiling has covered.
    """
    device = device or DEVICE
    # Keyed on the settings as well as the backend. A sweep that asks for a
    # different points_per_side must not be handed the generator built for
    # the last one, which is what a bare per-backend cache would do - and it
    # would do it silently, so every run after the first would report the
    # first run's numbers under the new settings' name.
    key = ("sam2", int(points_per_side or os.environ.get("SAM2_POINTS_PER_SIDE", "32")),
           round(float(pred_iou if pred_iou is not None
                       else os.environ.get("SAM2_PRED_IOU", "0.7")), 4),
           round(float(stability if stability is not None
                       else os.environ.get("SAM2_STABILITY", "0.88")), 4))
    eng = _SAM_BY_BACKEND.get(key)
    if eng is not None:
        return eng
    if not os.path.exists(SAM2_WEIGHTS):
        raise RuntimeError(
            f"SAM 2.1 weights not found at {SAM2_WEIGHTS}. Fetch "
            f"sam2.1_hiera_large.pt into gpu-server/weights/sam2/, or set "
            f"SAM2_WEIGHTS.")
    try:
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
        from sam2.build_sam import build_sam2
    except ModuleNotFoundError as e:
        raise RuntimeError(
            f"the drone building pipeline needs the '{e.name}' package, which "
            f"is not installed under {sys.executable}. Install it with: pip "
            f"install git+https://github.com/facebookresearch/sam2.git") from e
    print(f"[sam2] loading {os.path.basename(SAM2_WEIGHTS)} on {device}", flush=True)
    t0 = time.time()
    model = build_sam2(SAM2_CONFIG, SAM2_WEIGHTS, device=device,
                       apply_postprocessing=False)
    eng = SAM2AutomaticMaskGenerator(
        model,
        points_per_side=key[1],
        pred_iou_thresh=key[2],
        stability_score_thresh=key[3],
        crop_n_layers=0,
        output_mode="binary_mask",
    )
    _SAM_BY_BACKEND[key] = eng
    print(f"[sam2] ready in {time.time() - t0:.1f}s "
          f"(points {key[1]}, iou {key[2]}, stability {key[3]})", flush=True)
    return eng


def load_models(backend="sam3", device=None):
    """HiSup + SAM 3.1, loaded once and kept until free_vram drops them.

    The suite builds both every run because it is a one-shot CLI; here a run
    is one job among many, and reloading 2 GB per job would dominate the
    runtime. The construction itself follows the suite exactly - same config
    overrides, same strict HiSup load, same detector-only SAM state dict,
    same processor resolution.
    """
    global _HISUP, _SAM, cfg, build_transform, to_single_device
    device = device or DEVICE
    if _HISUP is not None and _SAM is not None:
        return _HISUP, _SAM

    if not os.path.exists(HISUP_WEIGHTS):
        raise RuntimeError(f"building-change HiSup weights not found at {HISUP_WEIGHTS}")
    if not os.path.exists(SAM3_WEIGHTS):
        raise RuntimeError(f"SAM 3.1 weights not found at {SAM3_WEIGHTS}")

    import safetensors.torch
    from hisup.config import cfg as _cfg
    from hisup.dataset.build import build_transform as _bt
    from hisup.detector import BuildingDetector
    from hisup.utils.comm import to_single_device as _tsd
    cfg, build_transform, to_single_device = _cfg, _bt, _tsd

    print(f"[bldgchange] loading HiSup {os.path.basename(HISUP_WEIGHTS)} on {device}", flush=True)
    cfg.merge_from_file(HISUP_CONFIG)
    cfg.DATASETS.IMAGE.HEIGHT = 512
    cfg.DATASETS.IMAGE.WIDTH = 512
    cfg.DATASETS.ORIGIN.HEIGHT = 512
    cfg.DATASETS.ORIGIN.WIDTH = 512
    cfg.MODEL.DEVICE = device
    hisup_model = BuildingDetector(cfg, test=True)
    sd = torch.load(HISUP_WEIGHTS, map_location="cpu", weights_only=False)
    sd = sd.get("model", sd.get("state_dict", sd))
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    # strict: this checkpoint is for this architecture and nothing else. A
    # partial load returns plausible footprints in the wrong places, which a
    # change map then reports as demolitions.
    hisup_model.load_state_dict(sd)
    matched = len(hisup_model.state_dict())
    _HISUP = hisup_model.to(device).eval()

    if backend != "sam3":
        raise RuntimeError("only the sam3 backend is installed; SAM 2.1 weights "
                           "are not shipped with the suite")
    print("[bldgchange] loading SAM 3.1 Multiplex ViT-Large", flush=True)
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model
    sam3_model = build_sam3_image_model(load_from_HF=False, device="cpu",
                                        enable_inst_interactivity=False,
                                        bpe_path=BPE_VOCAB if os.path.exists(BPE_VOCAB) else None)
    s3_sd = safetensors.torch.load_file(SAM3_WEIGHTS, device="cpu")
    det_sd = {k.replace("detector.", ""): v for k, v in s3_sd.items() if "detector" in k}
    sam3_model.load_state_dict(det_sd, strict=False)
    del s3_sd, det_sd
    sam3_model = sam3_model.to(device).eval()
    _SAM = Sam3Processor(sam3_model, resolution=1008, device=device,
                         confidence_threshold=CONF)
    LOAD_INFO.update(loaded=True, device=device, hisup_tensors=matched,
                     hisup_epoch=None)
    print(f"[bldgchange] ready - HiSup {matched} tensors + SAM 3.1", flush=True)
    return _HISUP, _SAM


def stretch_2026_bgrn_to_rgb_and_ndvi(arr_chw):
    """Converts 4-band BGR+NIR (UInt16 or uint8) into crisp uint8 RGB + float32 NDVI."""
    bands = arr_chw.shape[0]
    if bands >= 4:
        b, g, r, nir = arr_chw[0], arr_chw[1], arr_chw[2], arr_chw[3]
        ndvi = (nir.astype(np.float32) - r.astype(np.float32)) / (
            nir.astype(np.float32) + r.astype(np.float32) + 1e-6
        )
        rgb_f = np.stack([r, g, b], axis=-1).astype(np.float32)
    else:
        ndvi = None
        rgb_f = np.transpose(arr_chw[:3], (1, 2, 0)).astype(np.float32)

    out = np.zeros_like(rgb_f, dtype=np.uint8)
    for c in range(3):
        vals = rgb_f[..., c]
        valid = vals[vals > 0]
        if len(valid) > 100:
            lo, hi = np.percentile(valid, [2.0, 98.5])
        else:
            lo, hi = 0.0, max(1.0, float(vals.max()))
        stretched = np.clip((vals - lo) / (hi - lo + 1e-6), 0.0, 1.0)
        out[..., c] = (stretched * 255.0).astype(np.uint8)
    return out, ndvi


def preprocess_2017_rgb(arr_chw, apply_clahe=True):
    """Normalizes hazy 2017 uint8 RGB via gentle LAB CLAHE so faint roofs pop clearly."""
    rgb = np.transpose(arr_chw[:3], (1, 2, 0)).astype(np.uint8)
    if not apply_clahe:
        return rgb
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    rgb_eq = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2RGB)
    return rgb_eq


def estimate_bounded_shift(rgb17, rgb26, max_shift_px=50, px_size_m=0.30):
    """
    Finds local alignment shift (dY, dX) to warp rgb17 onto rgb26 within +-max_shift_px:
    coarse NCC at 2x downsample, then exact 1px refinement around the coarse peak.
    """
    gray17_full = cv2.cvtColor(rgb17, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gray26_full = cv2.cvtColor(rgb26, cv2.COLOR_RGB2GRAY).astype(np.float32)
    g17 = gray17_full[::2, ::2]
    g26 = gray26_full[::2, ::2]
    pad = max(4, max_shift_px // 2)
    if g17.shape[0] <= 2 * pad + 32 or g17.shape[1] <= 2 * pad + 32:
        return 0.0, 0.0, 0.0

    tmpl = g17[pad:-pad, pad:-pad]
    res = cv2.matchTemplate(g26, tmpl, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    dy_coarse = (max_loc[1] - pad) * 2
    dx_coarse = (max_loc[0] - pad) * 2

    # Full-resolution (+-4 px) refinement
    r_pad = max_shift_px + 6
    if gray17_full.shape[0] > 2 * r_pad + 64 and gray26_full.shape[1] > 2 * r_pad + 64:
        t_full = gray17_full[r_pad:-r_pad, r_pad:-r_pad]
        y0 = max(0, r_pad + dy_coarse - 4)
        y1 = min(gray26_full.shape[0], r_pad + dy_coarse + 4 + t_full.shape[0] + 1)
        x0 = max(0, r_pad + dx_coarse - 4)
        x1 = min(gray26_full.shape[1], r_pad + dx_coarse + 4 + t_full.shape[1] + 1)
        search_patch = gray26_full[y0:y1, x0:x1]
        if search_patch.shape[0] >= t_full.shape[0] and search_patch.shape[1] >= t_full.shape[1]:
            res_f = cv2.matchTemplate(search_patch, t_full, cv2.TM_CCOEFF_NORMED)
            _, max_val_f, _, loc_f = cv2.minMaxLoc(res_f)
            dy_px = float((y0 + loc_f[1]) - r_pad)
            dx_px = float((x0 + loc_f[0]) - r_pad)
            return dy_px, dx_px, float(max_val_f)

    return float(dy_coarse), float(dx_coarse), float(max_val)


def align_image_by_shift(rgb17, dy_px, dx_px):
    if abs(dy_px) < 0.5 and abs(dx_px) < 0.5:
        return rgb17
    aligned = np.zeros_like(rgb17)
    for c in range(3):
        aligned[..., c] = np.clip(
            nd_shift(rgb17[..., c].astype(np.float32), shift=(dy_px, dx_px), mode="reflect", order=1),
            0,
            255,
        ).astype(np.uint8)
    return aligned


def extract_epoch_buildings(
    rgb,
    hisup_model,
    seg_engine,
    backend="sam3",
    device="cuda",
    tile_size=384,
    overlap=96,
    bldg_thresh=0.25,
    sam_overlap=0.25,
    min_area_px=35,
    on_tile=None,
    score_hi=0.28,
    score_lo=0.20,
    with_scores=False,
    max_area_px=25_000,
    big_area_px=4_500,
    transform=None,
    ndvi=None,
    px_size_m=None,
    post_filter=False,
):
    """Building footprints for one epoch of one macro-chunk, tile by tile.

    on_tile(done, total) is called as tiles finish, for a caller that wants to
    report progress. It is the only place that knows the tile count, and one
    pass over a chunk is the longest stretch of a change run: without it the
    caller can only move the bar between passes, which on a single-chunk AOI
    means one dead minute and an "estimate" built by dividing elapsed by a
    number that has not moved since the job began.

    transform converts a tile to the tensor the supplied HiSup expects. It
    defaults to the satellite config's, which is what every caller used while
    there was only one HiSup here.

    max_area_px and big_area_px are the two size rules, and they are
    arguments because they are in PIXELS and a pixel is not a fixed amount of
    ground. Their defaults are the suite's own numbers, which were chosen at
    30 cm: 25,000 px is 2,250 m2 there, which is a sensible ceiling for one
    building. The same constant at a drone ortho's 12.5 cm is 390 m2 - below
    a school, a market hall or an apartment block, every one of which would
    be dropped without a word. 4,500 px, the line above which a mask is
    treated as a courtyard rather than a house and pushed down the ranking,
    is 405 m2 at 30 cm and 70 m2 at 12.5 cm - at which point it is demoting
    ordinary houses.

    A caller that runs this at another resolution therefore has to convert
    from square metres, the way min_area_px already is at the call site.

    with_scores returns [(polygon, confidence)] instead of [polygon], where
    the confidence is SAM's own score for the mask the footprint was traced
    from - the number the model produced, on its own 0-1 scale. It is NOT the
    composite used to rank candidates below (`score + 0.15 * ov_hisup`),
    which can exceed 1 and is a sorting key rather than a probability. The
    SOP asks every detected feature to carry a confidence score; this is the
    only place one exists for a building, so it has to leave here or it is
    gone.
    """
    H_full, W_full = rgb.shape[:2]
    step = tile_size - overlap
    if H_full <= tile_size and W_full <= tile_size:
        tiles = [(0, 0, H_full, W_full)]
    else:
        r_starts = list(range(0, max(1, H_full - tile_size + 1), step))
        if r_starts[-1] + tile_size < H_full:
            r_starts.append(H_full - tile_size)
        c_starts = list(range(0, max(1, W_full - tile_size + 1), step))
        if c_starts[-1] + tile_size < W_full:
            c_starts.append(W_full - tile_size)
        tiles = [(r, c, min(r + tile_size, H_full), min(c + tile_size, W_full)) for r in r_starts for c in c_starts]

    raw_polygons = []
    # The caller's normalisation where it gave one. The two HiSup checkpoints
    # want different input statistics, and this function is now run with
    # either of them, so the statistics have to travel with the model rather
    # than be rebuilt here from whichever config was merged last.
    if transform is None:
        transform = build_transform(cfg)

    for t_i, (r1, c1, r2, c2) in enumerate(tiles):
        # Reported at the top of the NEXT tile rather than the bottom of this
        # one, so the `continue` below for a tile with no building pixels still
        # counts - and so the first value sent is a finished tile, never 0 of N,
        # which would be another unmeasured number for an estimate to divide by.
        if on_tile and t_i:
            on_tile(t_i, len(tiles))
        tile_rgb = rgb[r1:r2, c1:c2]
        t_H, t_W = tile_rgb.shape[:2]

        # 1. HiSup semantic building probability (soft booster, never kills SAM 3.1 across sensor domains)
        tensor = transform(tile_rgb.astype(float))[None].to(device)
        meta = {"height": t_H, "width": t_W, "pos": [0, 0, t_W, t_H]}
        with torch.no_grad():
            out, _ = hisup_model(tensor, [meta])
            out = to_single_device(out, "cpu")
        pred_m = np.asarray(out["mask_pred"][0])
        if pred_m.shape != (t_H, t_W):
            pred_m = cv2.resize(pred_m, (t_W, t_H), interpolation=cv2.INTER_LINEAR)
        bin_bldg = pred_m > bldg_thresh
        if backend != "sam3" and bin_bldg.sum() < min_area_px:
            continue

        # 2. SAM 3.1 (text-prompted "building") or SAM 2.1 instance proposals
        if backend == "sam3":
            state = seg_engine.set_image(Image.fromarray(tile_rgb))
            state = seg_engine.set_text_prompt("building", state)
            masks = state["masks"]
            scores = state["scores"].detach().cpu().numpy()
            # Keep reasonable individual houses ahead of giant courtyard/block masks of similar score
            #
            # One reduction and one transfer, not one of each per mask.
            # `.item()` synchronises the device, so the old line stalled the
            # GPU once for every mask SAM returned - and SAM returns tens to
            # hundreds per tile, with 16 tiles in a window and three passes in
            # a change run. The arithmetic is the same: the same elements of
            # the same tensor are summed, so the counts are the integers the
            # per-mask version produced.
            areas_est = [int(a) for a in
                         masks[:, 0].flatten(1).sum(1).detach().cpu().tolist()]
            order = sorted(
                range(len(scores)),
                key=lambda i: (areas_est[i] > big_area_px, -float(scores[i])),
            )
            cand_iter = [(masks[i, 0].detach().cpu().numpy().astype(bool), float(scores[i])) for i in order]
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16):
                masks = seg_engine.generate(tile_rgb)
            masks = sorted(masks, key=lambda x: x["predicted_iou"], reverse=True)
            cand_iter = [(m["segmentation"], float(m["predicted_iou"])) for m in masks]

        occupied = np.zeros((t_H, t_W), dtype=bool)
        for m, score in cand_iter:
            area = int(m.sum())
            if not (min_area_px < area < max_area_px):
                continue
            ov_hisup = np.logical_and(m, bin_bldg).sum() / (area + 1e-5)

            if backend == "sam3":
                # Dual confirmation: high SAM3 "building" confidence OR medium SAM3 + HiSup support
                # The acceptance gate, which used to be written in here as
                # 0.28 and 0.20. It is the only thing that decides how many
                # buildings a pass returns, so a caller that wants a
                # deliberately over-eager pass - to ask "is anything standing
                # here" before publishing a demolition - has to be able to
                # move it. The defaults are the suite's own numbers, so a run
                # that does not ask behaves exactly as before.
                if not (score >= score_hi
                        or (score >= score_lo and ov_hisup >= sam_overlap)):
                    continue
                mask_for_contour = m.astype(np.uint8)
            else:
                if ov_hisup < sam_overlap:
                    continue
                mask_for_contour = np.logical_and(m, bin_bldg).astype(np.uint8)

            unclaimed = np.logical_and(m, ~occupied)
            if unclaimed.sum() / (area + 1e-5) < 0.55:
                continue
            occupied = np.logical_or(occupied, m)

            # Trim 1px shadow spurs / bridges so crisp rectangles hug roof cores cleanly
            clean_mask = cv2.morphologyEx(mask_for_contour, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            cnts, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in cnts:
                if cv2.contourArea(cnt) < min_area_px:
                    continue
                c_pts = cnt.squeeze(1)
                if len(c_pts) < 3:
                    continue
                g_pts = c_pts + np.array([c1, r1])
                g_pts = np.concatenate((g_pts, g_pts[0:1]))
                try:
                    p = Polygon(g_pts)
                    if not p.is_valid:
                        p = p.buffer(0)
                    if isinstance(p, MultiPolygon):
                        p = max(p.geoms, key=lambda g: g.area)
                    if p.is_valid and p.area >= min_area_px:
                        p_crisp = crisp_regularize_building(p, rect_iou_thresh=0.77)
                        if p_crisp.is_valid and p_crisp.area >= min_area_px:
                            raw_polygons.append({
                                "polygon": p_crisp,
                                "score": score + 0.15 * ov_hisup,
                                "sam_score": float(score),
                                "area": p_crisp.area,
                            })
                except Exception:
                    pass

    if on_tile:
        on_tile(len(tiles), len(tiles))

    # Spatial NMS deduplication across overlapping tiles
    raw_polygons.sort(key=lambda x: x["score"], reverse=True)
    final_polys = []
    final_scores = []
    tree = None
    for item in raw_polygons:
        poly = item["polygon"]
        if not final_polys:
            final_polys.append(poly)
            final_scores.append(item["sam_score"])
            tree = STRtree(final_polys)
            continue
        is_dup = False
        for c in tree.query(poly):
            other = final_polys[c]
            try:
                inter = poly.intersection(other).area
                min_a = min(poly.area, other.area)
                if min_a > 0 and (inter / min_a) > 0.35:
                    is_dup = True
                    break
            except Exception:
                pass
        if not is_dup:
            final_polys.append(poly)
            final_scores.append(item["sam_score"])
            tree = STRtree(final_polys)
    if with_scores:
        return list(zip(final_polys, final_scores))
    # The V3 package's change pipeline ends extraction with the shadow /
    # vegetation / shape filter and CAD regularisation. Asked for by the
    # change runs; delineation applies the same filter itself afterwards.
    if post_filter and final_polys:
        from shadow_shape_filter import filter_and_regularize_buildings
        final_polys, _ = filter_and_regularize_buildings(
            final_polys, rgb, ndvi_map=ndvi, gsd_m=px_size_m or 0.30,
            min_area_m2=12.0, regularize=True)
    return final_polys
