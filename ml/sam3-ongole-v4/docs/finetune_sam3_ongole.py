"""
Deep Multi-Scale Fine-Tuning of SAM 3.1 Detector on Ongole Drone Footprints
===========================================================================
Trains the SAM 3.1 FPN neck (convs), last K ViT-L blocks, transformer encoder/decoder,
MaskFormer segmentation head, and dot-product scorer on 315 spatially disjoint
1008x1008 (0.12 m/px) Ongole drone clips with multi-scale zoom-crop augmentation.

Validates on the 16 held-out val tiles after each epoch and saves the best FP16
safetensors checkpoint without touching the 16 strictly unseen test tiles.
"""

import os
import sys
import json
import time
import math
import types
import random
import argparse

TECH_SP = r"C:\Users\TRAINER\anaconda3\envs\technomania\Lib\site-packages"
TECH_BIN = r"C:\Users\TRAINER\anaconda3\envs\technomania\Library\bin"
if TECH_SP not in sys.path:
    sys.path.append(TECH_SP)
if hasattr(os, "add_dll_directory"):
    if os.path.isdir(TECH_BIN):
        os.add_dll_directory(TECH_BIN)
    torch_lib = os.path.join(TECH_SP, "torch", "lib")
    if os.path.isdir(torch_lib):
        os.add_dll_directory(torch_lib)

import numpy as np
import cv2
from PIL import Image
import torch
import safetensors.torch
from shapely import wkt as shapely_wkt
from shapely.geometry import Polygon, MultiPolygon
from shapely.strtree import STRtree

# Stub optional Linux-only triton / torchmetrics dependencies before importing sam3.train
tm = types.ModuleType("torchmetrics")
tm.functional = types.ModuleType("torchmetrics.functional")
tm.functional.f1_score = lambda *a, **kw: torch.tensor(0.0)
sys.modules["torchmetrics"] = tm
sys.modules["torchmetrics.functional"] = tm.functional

sfl = types.ModuleType("sam3.train.loss.sigmoid_focal_loss")
sfl.triton_sigmoid_focal_loss = None
sfl.triton_sigmoid_focal_loss_reduce = None
sys.modules["sam3.train.loss.sigmoid_focal_loss"] = sfl

BASE = r"C:\Users\TRAINER\Desktop\50 lakh"
sys.path.insert(0, os.path.join(BASE, "change_detection_scripts"))

from sam3.model_builder import build_sam3_image_model
from sam3.model.data_misc import FindStage, BatchedFindTarget
from sam3.train.loss import loss_fns
from sam3.train.loss.loss_fns import Boxes, Masks, IABCEMdetr, CORE_LOSS_KEY
from sam3.train.loss.sam3_loss import Sam3LossWrapper
from sam3.train.matcher import BinaryOneToManyMatcher
from crisp_regularizer import crisp_regularize_building

_orig_sfl = loss_fns.sigmoid_focal_loss


def _sfl_no_triton(inputs, targets, num_boxes, alpha=0.25, gamma=2, loss_on_multimask=False, reduce=True, triton=False):
    return _orig_sfl(
        inputs, targets, num_boxes, alpha=alpha, gamma=gamma,
        loss_on_multimask=loss_on_multimask, reduce=reduce, triton=False,
    )


loss_fns.sigmoid_focal_loss = _sfl_no_triton

DATASET_DIR = os.path.join(BASE, "sam3_finetune", "dataset")
MANIFEST_PATH = os.path.join(DATASET_DIR, "manifest.json")
INIT_CKPT = os.path.join(BASE, "sam3_hisup_hybrid", "weights", "sam3.1_multiplex_fp16.safetensors")
OUT_WEIGHTS_DIR = os.path.join(BASE, "sam3_finetune", "weights")


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_sam3_for_finetune(ckpt_path, device="cuda", unfreeze_vit_blocks=2):
    model = build_sam3_image_model(
        load_from_HF=False,
        device="cpu",
        enable_segmentation=True,
        enable_inst_interactivity=False,
        eval_mode=False,
    )
    sd = safetensors.torch.load_file(ckpt_path, device="cpu")
    det_sd = {k.replace("detector.", "", 1): v for k, v in sd.items() if k.startswith("detector.")}
    model.load_state_dict(det_sd, strict=False)
    del sd, det_sd

    # Freeze text encoder & early ViT blocks in FP16 to fit 6 GB VRAM
    for p in model.backbone.parameters():
        p.requires_grad_(False)
    model.backbone = model.backbone.half().to(device).eval()

    # Unfreeze FPN neck (convs) and last K ViT blocks in FP32 for visual domain adaptation
    vb = model.backbone.vision_backbone
    vb.convs.float().to(device).train()
    for p in vb.convs.parameters():
        p.requires_grad_(True)

    if unfreeze_vit_blocks > 0:
        n_blocks = len(vb.trunk.blocks)
        for b in vb.trunk.blocks[n_blocks - unfreeze_vit_blocks:]:
            b.float().to(device).train()
            for p in b.parameters():
                p.requires_grad_(True)
        if hasattr(vb.trunk, "ln_post") and vb.trunk.ln_post is not None:
            vb.trunk.ln_post = vb.trunk.ln_post.float().to(device)

    for mod in (model.transformer, model.segmentation_head, model.dot_prod_scoring, model.geometry_encoder):
        mod.to(device).train()

    return model


def random_zoom_crop(rgb, boxes_cxcywh, masks_288, crop_size=576):
    """Crop a 576x576 sub-window and resize back to 1008x1008 so small sheds/roofs cover more ViT patches."""
    H, W = rgb.shape[:2]  # 1008, 1008
    MH, MW = masks_288.shape[1:]  # 288, 288
    # Choose crop aligned to mask_size grid (scale = 288/1008 = 2/7) -> crop_m = 576 * 2/7 = 164.57 -> use 560x560 (exact 160x160 on 288x288!)
    crop_px = 560
    crop_m = 160  # 560 * 288 / 1008 = 160.0 exact!

    for _ in range(8):
        x0_m = random.randint(0, MW - crop_m)
        y0_m = random.randint(0, MH - crop_m)
        x0 = int(round(x0_m * 1008 / 288))
        y0 = int(round(y0_m * 1008 / 288))
        x1, y1 = x0 + crop_px, y0 + crop_px

        sub_masks = masks_288[:, y0_m:y0_m + crop_m, x0_m:x0_m + crop_m]
        areas_full = masks_288.reshape(len(masks_288), -1).sum(axis=1)
        areas_sub = sub_masks.reshape(len(sub_masks), -1).sum(axis=1)
        # Keep buildings with at least 40% visibility and >= 12 mask pixels inside crop
        keep = (areas_sub >= 12) & (areas_sub >= 0.40 * np.maximum(1, areas_full))
        if keep.sum() >= 6:
            break
    else:
        return rgb, boxes_cxcywh, masks_288

    img_crop = cv2.resize(rgb[y0:y1, x0:x1], (W, H), interpolation=cv2.INTER_LINEAR)
    kept_m = sub_masks[keep]
    new_masks = np.zeros((len(kept_m), MH, MW), dtype=bool)
    new_boxes = []
    valid_idx = []
    for idx_k, m in enumerate(kept_m):
        m_up = cv2.resize(m.astype(np.uint8), (MW, MH), interpolation=cv2.INTER_NEAREST)
        ys, xs = np.where(m_up > 0)
        if len(ys) < 8 or len(xs) < 8:
            continue
        bx0, bx1 = xs.min() / float(MW), (xs.max() + 1) / float(MW)
        by0, by1 = ys.min() / float(MH), (ys.max() + 1) / float(MH)
        bw, bh = bx1 - bx0, by1 - by0
        if bw < 0.01 or bh < 0.01:
            continue
        new_masks[len(valid_idx)] = m_up.astype(bool)
        new_boxes.append([0.5 * (bx0 + bx1), 0.5 * (by0 + by1), bw, bh])
        valid_idx.append(idx_k)

    if len(new_boxes) < 4:
        return rgb, boxes_cxcywh, masks_288

    return img_crop, np.asarray(new_boxes, dtype=np.float32), new_masks[:len(new_boxes)]


def augment_sample(rgb, boxes_cxcywh, masks_288, zoom_prob=0.40):
    """Apply multi-scale zoom crop + D4 dihedral + subtle photometric augmentation."""
    img, boxes, masks = rgb, boxes_cxcywh, masks_288
    if zoom_prob > 0 and random.random() < zoom_prob:
        img, boxes, masks = random_zoom_crop(img, boxes, masks)
    else:
        img, boxes, masks = img.copy(), boxes.copy(), masks.copy()

    k = random.randint(0, 3)
    if k > 0:
        img = np.rot90(img, k).copy()
        masks = np.rot90(masks, k, axes=(1, 2)).copy()
        for _ in range(k):
            cx, cy, w, h = boxes[:, 0].copy(), boxes[:, 1].copy(), boxes[:, 2].copy(), boxes[:, 3].copy()
            boxes[:, 0] = cy
            boxes[:, 1] = 1.0 - cx
            boxes[:, 2] = h
            boxes[:, 3] = w

    if random.random() < 0.5:
        img = img[:, ::-1, :].copy()
        masks = masks[:, :, ::-1].copy()
        boxes[:, 0] = 1.0 - boxes[:, 0]

    if random.random() < 0.7:
        alpha = random.uniform(0.88, 1.12)
        beta = random.uniform(-12.0, 12.0)
        img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    return img, boxes, masks


def load_tile_sample(tile_id):
    img_path = os.path.join(DATASET_DIR, "images", f"{tile_id}.png")
    ann_path = os.path.join(DATASET_DIR, "annotations", f"{tile_id}.npz")
    rgb = np.array(Image.open(img_path).convert("RGB"))
    ann = np.load(ann_path, allow_pickle=True)
    boxes = ann["boxes_cxcywh"].astype(np.float32)
    masks = ann["masks_288"].astype(bool)
    wkts = list(ann["polys_wkt"])
    ann.close()
    return rgb, boxes, masks, wkts


def make_find_target(boxes_cxcywh, masks_288, device):
    n_gt = len(boxes_cxcywh)
    boxes_t = torch.from_numpy(boxes_cxcywh).to(device=device, dtype=torch.float32)
    masks_t = torch.from_numpy(masks_288).to(device=device, dtype=torch.bool)
    sem_t = masks_t.any(dim=0, keepdim=True)
    obj_ids = torch.arange(n_gt, dtype=torch.long, device=device)
    return BatchedFindTarget(
        num_boxes=torch.tensor([n_gt], dtype=torch.long, device=device),
        boxes=boxes_t,
        boxes_padded=boxes_t.unsqueeze(0),
        repeated_boxes=boxes_t.unsqueeze(0),
        segments=masks_t,
        semantic_segments=sem_t,
        is_valid_segment=torch.ones(n_gt, dtype=torch.bool, device=device),
        is_exhaustive=torch.ones(1, dtype=torch.bool, device=device),
        object_ids=obj_ids,
        object_ids_padded=obj_ids.unsqueeze(0),
    )


def masks_to_crisp_polys(masks_np, scores_np, min_area_px=350, max_area_px=120000, nms_iou=0.40):
    cands = []
    for i in range(len(scores_np)):
        m = masks_np[i, 0]
        area = int(m.sum())
        if area < min_area_px or area > max_area_px:
            continue
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in cnts:
            if cv2.contourArea(cnt) < min_area_px:
                continue
            pts = cnt.squeeze(1)
            if len(pts) < 3:
                continue
            p = Polygon(np.concatenate([pts, pts[:1]]))
            if not p.is_valid:
                p = p.buffer(0)
            if isinstance(p, MultiPolygon):
                p = max(p.geoms, key=lambda g: g.area)
            if not p.is_valid or p.area < min_area_px:
                continue
            mrr_a = p.minimum_rotated_rectangle.area
            if mrr_a <= 0 or (p.area / mrr_a) < 0.45:
                continue
            pc = crisp_regularize_building(p, rect_iou_thresh=0.70)
            if pc.is_valid and pc.area >= min_area_px:
                cands.append((float(scores_np[i]), pc))

    cands.sort(key=lambda x: x[0], reverse=True)
    kept = []
    tree = None
    for _, pc in cands:
        if not kept:
            kept.append(pc)
            tree = STRtree(kept)
            continue
        dup = False
        for idx in tree.query(pc):
            other = kept[idx]
            inter = pc.intersection(other).area
            min_a = min(pc.area, other.area)
            if min_a > 0 and (inter / min_a) > nms_iou:
                dup = True
                break
        if not dup:
            kept.append(pc)
            tree = STRtree(kept)
    return kept


def eval_split_metrics(model, tile_items, loss_fn, txt_out, fs, geom, device="cuda", conf_thresh=0.25):
    model.eval()
    total_loss = 0.0
    tp_all = pred_all = gt_all = 0
    inter_px_all = union_px_all = 0

    with torch.inference_mode():
        for item in tile_items:
            rgb, boxes, masks, wkts = load_tile_sample(item["tile_id"])
            H, W = rgb.shape[:2]
            gt_polys = [shapely_wkt.loads(w) for w in wkts]

            img_t = (torch.from_numpy(rgb).to(device=device, dtype=torch.float16).permute(2, 0, 1) / 127.5 - 1.0).unsqueeze(0)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                bb_out = model.backbone.forward_image(img_t)
                bb_out.update({k: v for k, v in txt_out.items()})
                find_target = make_find_target(boxes, masks, device)
                targets = model.back_convert(find_target)
                out = model.forward_grounding(bb_out, fs, find_target, geom)
                model._compute_matching(out, targets)
                losses = loss_fn.compute_loss(out, targets)
                total_loss += float(losses[CORE_LOSS_KEY].item())

            out_probs = (out["pred_logits"].sigmoid() * out["presence_logit_dec"].sigmoid().unsqueeze(1)).squeeze(-1)
            keep = out_probs > conf_thresh
            sel_masks = out["pred_masks"][keep]
            sel_scores = out_probs[keep].float().cpu().numpy()

            if len(sel_scores) > 0:
                up_masks = (torch.nn.functional.interpolate(
                    sel_masks.unsqueeze(1).float(), size=(H, W), mode="bilinear", align_corners=False
                ).sigmoid() > 0.5).cpu().numpy()
                pred_polys = masks_to_crisp_polys(up_masks, sel_scores)
            else:
                pred_polys = []

            gt_mask = np.zeros((H, W), dtype=np.uint8)
            for g in gt_polys:
                cv2.fillPoly(gt_mask, [np.round(np.array(g.exterior.coords)).astype(np.int32)], 1)
            pred_mask = np.zeros((H, W), dtype=np.uint8)
            for p in pred_polys:
                cv2.fillPoly(pred_mask, [np.round(np.array(p.exterior.coords)).astype(np.int32)], 1)
            inter_px_all += int(np.logical_and(gt_mask > 0, pred_mask > 0).sum())
            union_px_all += int(np.logical_or(gt_mask > 0, pred_mask > 0).sum())

            matched = set()
            tree_gt = STRtree(gt_polys)
            for p in pred_polys:
                best_iou, best_j = 0.0, -1
                for j in tree_gt.query(p):
                    if j in matched:
                        continue
                    g = gt_polys[j]
                    inter = p.intersection(g).area
                    if inter > 0:
                        iou = inter / (p.area + g.area - inter + 1e-6)
                        if iou > best_iou:
                            best_iou, best_j = iou, j
                if best_iou >= 0.50 and best_j >= 0:
                    matched.add(best_j)

            tp_all += len(matched)
            pred_all += len(pred_polys)
            gt_all += len(gt_polys)

    prec = tp_all / max(1, pred_all)
    rec = tp_all / max(1, gt_all)
    f1 = 2 * prec * rec / max(1e-6, prec + rec)
    px_iou = inter_px_all / max(1, union_px_all)
    return {
        "loss": total_loss / max(1, len(tile_items)),
        "prec": prec,
        "rec": rec,
        "f1": f1,
        "px_iou": px_iou,
        "tp": tp_all,
        "pred": pred_all,
        "gt": gt_all,
    }


def save_detector_fp16(model, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    sd = {}
    for k, v in model.state_dict().items():
        if k.startswith("matcher."):
            continue
        t = v.detach().cpu()
        if t.is_floating_point():
            t = t.half()
        sd[f"detector.{k}"] = t
    safetensors.torch.save_file(sd, out_path)
    print(f"[+] Saved FP16 checkpoint: {out_path} ({len(sd)} tensors)", flush=True)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--lr", type=float, default=1.5e-5)
    p.add_argument("--accum_steps", type=int, default=4)
    p.add_argument("--unfreeze_vit_blocks", type=int, default=2)
    p.add_argument("--zoom_prob", type=float, default=0.40)
    p.add_argument("--pos_weight", type=float, default=3.0)
    p.add_argument("--init_ckpt", type=str, default=INIT_CKPT)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry_run", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    train_items = manifest["splits"]["train"]
    val_items = manifest["splits"]["val"]
    print(f"[*] Dataset loaded: train={len(train_items)} tiles | val={len(val_items)} tiles | unseen_test={len(manifest['splits']['test_unseen'])} tiles (untouched)", flush=True)
    print(f"[*] Init checkpoint: {args.init_ckpt} | epochs={args.epochs} | lr={args.lr} | unfreeze_vit_blocks={args.unfreeze_vit_blocks} | zoom_prob={args.zoom_prob}", flush=True)

    model = load_sam3_for_finetune(args.init_ckpt, device=device, unfreeze_vit_blocks=args.unfreeze_vit_blocks)

    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("backbone.")]
    trainable = backbone_params + head_params
    print(f"[*] Trainable params: backbone(neck+ViT)={sum(p.numel() for p in backbone_params)/1e6:.2f}M + heads={sum(p.numel() for p in head_params)/1e6:.2f}M = {sum(p.numel() for p in trainable)/1e6:.2f}M", flush=True)

    loss_fn = Sam3LossWrapper(
        loss_fns_find=[
            IABCEMdetr(pos_weight=args.pos_weight, weight_dict={"loss_ce": 2.5, "presence_loss": 2.0}, weak_loss=False, use_presence=True),
            Boxes(weight_dict={"loss_bbox": 5.0, "loss_giou": 2.0}),
            Masks(weight_dict={"loss_mask": 100.0, "loss_dice": 5.0}, num_sample_points=12544, oversample_ratio=3.0, importance_sample_ratio=0.75),
        ],
        normalization="local",
        matcher=model.matcher,
        o2m_matcher=BinaryOneToManyMatcher(),
    )

    with torch.no_grad():
        txt_out = model.backbone.forward_text(["building"], device=device)
    fs = FindStage(
        img_ids=torch.tensor([0], device=device),
        text_ids=torch.tensor([0], device=device),
        input_boxes=None, input_boxes_mask=None, input_boxes_label=None,
        input_points=None, input_points_mask=None,
    )
    geom = model._get_dummy_prompt(1)

    t0 = time.time()
    val0 = eval_split_metrics(model, val_items, loss_fn, txt_out, fs, geom, device=device)
    print(f"[Epoch 0 Baseline] time={time.time()-t0:.1f}s | val_loss={val0['loss']:.3f} | F1={val0['f1']:.4f} (P={val0['prec']:.3f}, R={val0['rec']:.3f}) | PxIoU={val0['px_iou']:.4f} | pred={val0['pred']}/gt={val0['gt']}", flush=True)

    param_groups = [
        {"params": head_params, "lr": args.lr},
        {"params": backbone_params, "lr": args.lr * 0.35},
    ]
    opt = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda")

    if args.dry_run:
        print("[*] Dry run: executing 2 steps (1 full + 1 zoom crop)...", flush=True)
        model.train()
        model.backbone.eval()
        model.backbone.vision_backbone.convs.train()
        if args.unfreeze_vit_blocks > 0:
            for b in model.backbone.vision_backbone.trunk.blocks[-args.unfreeze_vit_blocks:]:
                b.train()
        for step_i, zp in enumerate([0.0, 1.0]):
            rgb, boxes, masks, _ = load_tile_sample(train_items[step_i]["tile_id"])
            rgb_a, boxes_a, masks_a = augment_sample(rgb, boxes, masks, zoom_prob=zp)
            img_t = (torch.from_numpy(rgb_a).to(device=device, dtype=torch.float16).permute(2, 0, 1) / 127.5 - 1.0).unsqueeze(0)
            ft = make_find_target(boxes_a, masks_a, device)
            tgts = model.back_convert(ft)
            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.float16):
                bb_out = model.backbone.forward_image(img_t)
                bb_out.update({k: v for k, v in txt_out.items()})
                out = model.forward_grounding(bb_out, fs, ft, geom)
                losses = loss_fn.compute_loss(out, tgts)
                loss = losses[CORE_LOSS_KEY]
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            print(f"    step {step_i+1} (zoom={zp}, bldgs={len(boxes_a)}): loss={float(loss):.3f} | peak_vram={torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)
        return

    total_opt_steps = max(1, (args.epochs * len(train_items)) // args.accum_steps)
    warmup_steps = max(15, int(0.08 * total_opt_steps))

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    best_f1 = val0["f1"]
    best_ckpt_path = os.path.join(OUT_WEIGHTS_DIR, "sam3.1_ongole_drone_best_fp16.safetensors")
    last_ckpt_path = os.path.join(OUT_WEIGHTS_DIR, "sam3.1_ongole_drone_last_fp16.safetensors")
    if args.init_ckpt != best_ckpt_path:
        save_detector_fp16(model, best_ckpt_path)

    history = [{"epoch": 0, "train_loss": None, **{f"val_{k}": v for k, v in val0.items()}}]

    for ep in range(1, args.epochs + 1):
        t_ep = time.time()
        model.train()
        model.backbone.eval()
        model.backbone.vision_backbone.convs.train()
        if args.unfreeze_vit_blocks > 0:
            for b in model.backbone.vision_backbone.trunk.blocks[-args.unfreeze_vit_blocks:]:
                b.train()

        order = list(range(len(train_items)))
        random.shuffle(order)
        opt.zero_grad()
        running_loss = 0.0

        for step_idx, idx in enumerate(order, 1):
            rgb, boxes, masks, _ = load_tile_sample(train_items[idx]["tile_id"])
            rgb_a, boxes_a, masks_a = augment_sample(rgb, boxes, masks, zoom_prob=args.zoom_prob)
            img_t = (torch.from_numpy(rgb_a).to(device=device, dtype=torch.float16).permute(2, 0, 1) / 127.5 - 1.0).unsqueeze(0)
            ft = make_find_target(boxes_a, masks_a, device)
            tgts = model.back_convert(ft)

            with torch.amp.autocast("cuda", dtype=torch.float16):
                bb_out = model.backbone.forward_image(img_t)
                bb_out.update({k: v for k, v in txt_out.items()})
                out = model.forward_grounding(bb_out, fs, ft, geom)
                losses = loss_fn.compute_loss(out, tgts)
                loss = losses[CORE_LOSS_KEY] / args.accum_steps

            scaler.scale(loss).backward()
            running_loss += float(losses[CORE_LOSS_KEY].item())

            if (step_idx % args.accum_steps == 0) or (step_idx == len(order)):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(trainable, max_norm=0.2)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
                sched.step()

        train_loss = running_loss / len(order)
        val_m = eval_split_metrics(model, val_items, loss_fn, txt_out, fs, geom, device=device)
        dt_ep = time.time() - t_ep

        is_best = val_m["f1"] > best_f1
        if is_best:
            best_f1 = val_m["f1"]
            save_detector_fp16(model, best_ckpt_path)

        print(
            f"[Epoch {ep:02d}/{args.epochs:02d}] time={dt_ep:.1f}s | lr={sched.get_last_lr()[0]:.2e} | "
            f"train_loss={train_loss:.3f} | val_loss={val_m['loss']:.3f} | "
            f"val_F1={val_m['f1']:.4f} (P={val_m['prec']:.3f}, R={val_m['rec']:.3f}) | "
            f"val_PxIoU={val_m['px_iou']:.4f}{'  [BEST]' if is_best else ''}",
            flush=True,
        )
        history.append({"epoch": ep, "train_loss": train_loss, **{f"val_{k}": v for k, v in val_m.items()}})

    save_detector_fp16(model, last_ckpt_path)
    hist_path = os.path.join(BASE, "sam3_finetune", "training_history.json")
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"[SUCCESS] Best val F1={best_f1:.4f} | History saved: {hist_path}", flush=True)


if __name__ == "__main__":
    main()
