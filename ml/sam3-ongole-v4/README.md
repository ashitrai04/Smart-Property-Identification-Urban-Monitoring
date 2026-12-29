# Drone building delineation, Version 4 — the fine-tuned detector

The originals of the Version 4 drone building model, kept so the code running
on the server can always be diffed against what was delivered. Nothing here is
imported at runtime; the server runs its own copy under `gpu-server/app`.

Delivered as `SAM3_Ongole_Final.zip` (1.6 GB) on 2026-12-29.

## What runs on the server, and where it came from

| Server file | Taken from |
| --- | --- |
| `gpu-server/app/dronebuildings_v4.py` | `test_final_sam3.py` — eight functions |
| `gpu-server/weights/sam3_drone_v4/` | `weights/` — the 1.69 GB fp16 checkpoint |

The eight functions — `load_detector_low_mem`, `_infer_window`,
`_dominant_angle_deg`, `_snap_rectilinear_lshape`, `crisp_gentle`,
`masks_to_polys_exg`, `resolve_clean` and `infer_clip_1008` — were lifted with
`ast.get_source_segment` rather than retyped, and the generator asserts each
one appears byte-identical in the output before writing it. Every threshold is
the package's own: full-frame conf 0.24, five-crop zoom at 0.35 with 10 px
interior border suppression, ExG > 0.14 vegetation rejection, `crisp_gentle`
at rect_iou 0.70 with core trim (0.15, 0.25, 0.35), un-merge at 0.44, and the
zero-overlap resolution with its 450 px floor and clipped-sliver guard.

Three things are this project's own and are marked as such in the file:

- `extract_buildings()` does for a drawn area what the package's
  `run_geotiff()` does for a whole orthomosaic: resample the window to the
  0.12 m/px the checkpoint was trained at, tile it into 1008 px clips on the
  package's own 896 px step, run the package pipeline per clip, resolve
  overlaps across clip seams with the package's own cross-tile rule, and
  return polygons in the caller's pixel frame.
- `build_sam3_image_model` is a shim that fills in the CLIP BPE vocabulary.
  The sam3 wheel does not ship it and defaults to an empty `assets/`, so the
  load would die with `FileNotFoundError` on a clean install. Binding the name
  in the module is what let the loader stay byte-identical.
- The model is kept resident between jobs instead of rebuilt per run.

## Not copied here

- `weights/` — 1.69 GB, and `*.safetensors` is gitignored. Installed at
  `gpu-server/weights/sam3_drone_v4/`. **It is not in git: sync it to each
  serving node the way the other checkpoints are.**
- `sample_clips/`, `test_outputs/*.png`, `validation_results/*.png`,
  `*.gpkg` — 45 MB of Ongole drone imagery and galleries. This repository is
  public, so the imagery stays out of it. They are in the delivered zip.

## How it is reached

A drone run with `drone_detector: "v4"`. On the Mapping page that is the
method "Version 4 — trained on this city". The flag switches off both the
paired-segmenter path and the seamless HiSup path, because this model brings
its own tiling, regulariser and overlap resolution. `drone_detector` is
ignored on satellite imagery.

Its own thresholds are overridable per request for a comparison —
`v4_full_conf`, `v4_zoom_conf`, `v4_unmerge_conf`, `v4_min_px`, `v4_exg_max` —
and never changed silently.

## Training and scores, as delivered

Fine-tuned on 0.12 m/px Ongole drone imagery: **315 train clips (16,270
buildings, ~4.61 km²)**, 16 validation clips (1,071 buildings), augmented with
560 px multi-scale zoom crops, D4 rotations and brightness jitter. Six epochs,
AdamW, text encoder and early ViT blocks frozen. **Epoch 3** was best, val F1
0.8128, and is the exported checkpoint.

On **48 strictly unseen clips, 3,594 ground-truth buildings**:

| | F1@50 | Precision | Recall | Pixel IoU | Overlaps >1% |
|---|---:|---:|---:|---:|---:|
| **Version 4** | **0.7544** | 0.6972 | 0.8219 | 0.7527 | **0** |

The package's own shootout on its 16-clip dense subset (1,792 buildings), which
is the only like-for-like comparison against the paths already in the platform:

| | F1@50 | Precision | Recall |
|---|---:|---:|---:|
| Paired segmenter, detector only | 0.2696 | 0.4793 | 0.1875 |
| Paired segmenter + SAM 2.1 | 0.5601 | 0.4471 | 0.7494 |
| Detector without fine-tuning | 0.6775 | 0.7210 | 0.6390 |
| **Version 4** | **0.7707** | 0.7303 | 0.8158 |

Read these as the package's own measurements on its own held-out clips. They
are not the same test set as the 54- and 1,433-building AOIs this platform
scored v1, v2 and v3 on, so the numbers are not directly comparable with
`docs/Data_and_Models.md` §4.1 — scoring v4 on that AOI is still to do.

## One edit to the files in this folder

The delivered scripts hardcode the trainer's own Windows paths
(`C:\Users\<name>\anaconda3\envs\technomania\...`, `C:\Users\<name>\Desktop\...`).
This repository is public, so that username has been replaced with `TRAINER`
throughout this folder. Nothing else was changed, and nothing here is imported
at runtime. The untouched originals are in the delivered zip; the server module
was generated from those, before the scrub.
