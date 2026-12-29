# SAM 3.1 Fine-Tuned Ongole Drone Building Detector — Final Release

Self-contained release package containing the final fine-tuned SAM 3.1 FP16 checkpoint, standalone single testing & inference script with all latest post-processing adjustments, fine-tuning documentation/scripts, and full validation/unseen benchmark outputs.

---

## 1. Folder Contents

- **`weights/sam3.1_ongole_drone_best_fp16.safetensors`** (`1.69 GB`) — Final fine-tuned SAM 3.1 detector weights (saved at best validation epoch: **Epoch 3**, Val F1 = `0.8128`).
- **`test_final_sam3.py`** — Single standalone testing & inference script embedding all final pipeline adjustments:
  - Full `1008×1008` inference (`conf = 0.24`) + **5-crop `560×560` zoom rescue** (`conf = 0.35`, quadrants + center cross-seam crop `(224, 224)`, `10 px` interior border suppression).
  - **Excess Green (`ExG > 0.14`) filter** to reject trees/vegetation false positives.
  - **`crisp_gentle` CAD regularization** (`rect_iou_thresh = 0.70`, core trim `frac = (0.15, 0.25, 0.35)`) for crisp 90-degree buildings while preserving L-wings.
  - **Automatic un-merging** (`unmerge_conf = 0.44`): coarse full-frame merged blocks split automatically when `>= 2` high-confidence zoomed predictions cover `>= 60%`.
  - **Strict zero-overlap resolution** (`>1%` overlap pairs = `0`) + clipped-sliver guard (`min_px = 450`, remnant drop `< 550 px` or `< 45%` original area).
- **`docs/`** — Training & dataset preparation documentation and logs:
  - `finetune_sam3_ongole.py`, `prepare_drone_dataset.py`, `prepare_more_unseen.py`
  - `training_history.json` (Epoch `0..6` training & validation log)
  - `dataset_manifest.json` (`315` train / `16` val / `16` original unseen clips) & `more_unseen_manifest.json` (`32` additional unseen clips)
- **`validation_results/`** — Saved metrics JSONs, comparison grids, and `EPSG:32644` GeoPackage (`4,237` polygons across 48 unseen clips):
  - `all_48_unseen_audit.json`, `all_models_unseen_benchmark.json`, `unseen_eval_metrics.json`
  - `unseen_48clips_audit_comparison.png`, `all_models_unseen_shootout.png`, `unseen_4tile_zeroshot_vs_finetuned.png`
  - `unseen_48clips_final_fixed_sam3.gpkg`
- **`sample_clips/`** — 4 diverse unseen `1008×1008` drone clips (`orig_16_dense`, `new_16_dense`, `new_16_medium_suburban`) + `.npz` annotations & `sample_manifest.json` for immediate out-of-the-box testing.

---

## 2. How to Run Testing & Inference

Requires the `technomania` Python environment (`sam3`, `torch`, `shapely`, `geopandas`, `rasterio`, `opencv-python`).

```powershell
# 1) Quick self-test on the 4 bundled unseen sample clips (saves PNG grid, GPKG, and metrics JSON):
C:\Users\TRAINER\AppData\Local\Programs\Python\Python314\python.exe -u -W ignore test_final_sam3.py

# 2) Run inference on any custom folder of 1008x1008 PNG/JPG clips or a single image:
C:\Users\TRAINER\AppData\Local\Programs\Python\Python314\python.exe -u -W ignore test_final_sam3.py --input path\to\images --out-dir custom_outputs

# 3) Run tiled inference on a GeoTIFF orthomosaic:
C:\Users\TRAINER\AppData\Local\Programs\Python\Python314\python.exe -u -W ignore test_final_sam3.py --input path\to\drone.tif --out-dir tif_outputs
```

---

## 3. Fine-Tuning Summary

- **Dataset (`0.12 m/px` Ongole drone imagery):**
  - **Train:** `315` clips (`1008×1008`), **`16,270` GT buildings** (`~4.61 km²`), augmented with `40%` `560×560` multi-scale zoom crops, D4 rotations/flips, and brightness/contrast jitter.
  - **Validation:** `16` clips, **`1,071` GT buildings** (`~0.23 km²`).
  - **Strictly Unseen Test:** `48` clips (`16` original + `32` added), **`3,594` GT buildings**.
- **Schedule:** Ran for **6 epochs** (`AdamW`, gradient accumulation `= 4`), keeping text encoder and early ViT blocks frozen while training FPN neck (`convs`), last `2` ViT blocks, transformer, segmentation head, scorer, and geometry encoder. **Epoch 3** achieved the best validation F1 (`0.8128`) and was exported as `sam3.1_ongole_drone_best_fp16.safetensors`.

---

## 4. Verified Benchmark Summary (48 Strictly Unseen Clips, 3,594 GT)

| Metric | Overall (48 Clips) | `orig_16_dense` | `new_16_dense` | `new_16_medium_suburban` |
|---|---:|---:|---:|---:|
| **F1@50** | **`0.7544`** | `0.7716` | `0.7456` | `0.7206` |
| **Precision / Recall** | `0.6972` / `0.8219` | `0.7323` / `0.8153` | `0.6863` / `0.8161` | `0.6189` / `0.8621` |
| **Pixel IoU** | `0.7527` | `0.7580` | `0.7564` | `0.7359` |
| **Overlaps (`>1%` / `>5%`)** | **`0` / `0`** | `0` / `0` | `0` / `0` | `0` / `0` |
| **Merged Blocks** | `107` (down from `128`) | `51` | `45` | `11` |
| **Missed / Incomplete** | `198 (5.51%)` / `158 (4.40%)` | `100` / `87` | `77` / `55` | `21` / `16` |
