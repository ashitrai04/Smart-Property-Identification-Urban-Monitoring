# Data and Models — Urbanly / Smart Property Identification

A register of every dataset and every model the platform runs: what each one is,
how much data it was trained on, what ground it covers, and what it scores.

Compiled 19 December 2026 against commit `123eaaf`. Every figure below was read
from the catalogue, the data files or the training records on the day — none are
estimates. Where a number was not recorded at training time this document says
so plainly instead of guessing; those gaps are listed together in §7.

---

## 1. Imagery — what the platform can read

Four rasters are registered and servable. Extent is the raster's own footprint
(width × height × GSD), not the built-up area inside it.

| Id | Name | Sensor | GSD | Pixels | Extent | On disk |
|---|---|---|---|---|---|---|
| `img_00a4297fbc` | Ongole drone survey | drone | 0.030 m | 508,441 × 514,146 | 235.3 km² | 45.9 GB |
| `img_499cb7ed73` | Ongole 2017 satellite | satellite | 0.2792 m | 74,094 × 72,195 | 417.0 km² | 0.9 GB |
| `img_c37ce2892f` | Ongole 2026 satellite | satellite | 0.3000 m | 50,754 × 51,310 | 234.4 km² | 0.9 GB |
| `img_8e76417cf3` | Guntur drone survey | drone | 0.040 m | 55,634 × 43,389 | 3.9 km² | 0.4 GB |

All four are EPSG:32644 (UTM 44N), stored as COGs.

**Epoch note.** The drone survey is **2022 imagery** despite "V3" in the source
filename; the 2026 satellite scene has **no ground-truth labels**. Both facts
matter when reading any two-date comparison, and neither is visible from the
file names.

Coverage of Ongole city: the 2017 satellite scene is the widest footprint at
417 km²; the drone survey and the 2026 scene cover the same ~235 km² municipal
extent. Inside that extent the city carries **806.3 km of labelled road
centreline** and 48,968 surveyed buildings (§2). Guntur is a 3.9 km² sample only, used to check that models transfer off
Ongole — it is not a second city deployment.

---

## 2. Ground-truth and reference layers

Counts and lengths are live readings taken from the layer store on the compile
date. Lengths are metric, measured in EPSG:32644; areas are the union where a
layer carries a merged geometry, otherwise the sum.

### 2.1 Surveyed and hand-digitised — the ground truth

| Layer | Features | Extent | What it is |
|---|---|---|---|
| `Ongole_survey_2017` · buildings_2017 | **48,968** | — | The ULB's own building survey: floors, land use, ward, locality. The authoritative record. |
| `_kb/training_labels_v2` · building | **30,517** | — | Hand-digitised footprints. Training and scoring set for delineation. |
| `_kb/training_labels_v2` · open_plot | **193** | — | Hand-digitised vacant plots. |
| `_kb/training_labels` · building | 27,227 | — | Previous label release, superseded by v2. |
| `ongole_osm_roads_aligned_v2` | **3,707** | **806.3 km** | Road centrelines, OSM aligned to the city imagery. **The road training labels.** |
| `ongole_road_surface_city` · road_surface | 1,683 | **4.405 km²** (3.578 km² merged) | Carriageway surface polygons for the city. |
| `ongole_roads_district` · road_lines | 3,701 | **804.5 km** | District road centrelines; surface 4.319 km² (3.935 km² merged). |
| `ongole_osm_roads_aligned` | 3,708 | 808.6 km | The pre-v2 alignment. |
| `ongole_osm_clip13_aligned` | 365 | 75.6 km | Clip 13 subset. |
| `ongole_roads_clip_04` · road_lines | 128 | 23.8 km | Clip 04 subset; surface 0.088 km². |
| `ongole_road_surface_clip_22` | 129 | 0.431 km² | Clip 22 surface subset. |
| `ongole_2017_buildings` | 4,772 | — | 2017 building extraction, reference. |
| `ongole_water_confirmed_2026` | 112 | — | NIR-confirmed water bodies, 2026. |
| `guntur_roads_kb` · road_kb | 640 | **63.1 km** | Guntur road knowledge base; 1,046 segments over the same 63.1 km. |
| `city_kb` · top_features | 75 | — | Named city landmarks. |

**Labelled road network: 806.3 km of centreline over 3,707 features**, with
4.405 km² of digitised carriageway surface. That is the full extent of what the
road models were trained and scored against — and the whole of it lies inside
the flown imagery.

### 2.2 Model outputs held as layers

These are products, not ground truth. They are listed because they are in the
same store and are easily mistaken for labels.

| Layer | Features | Extent | Produced by |
|---|---|---|---|
| `ongole_2026_segformer` · road_centerlines | 11,617 | **721.4 km** | Road extraction over the 2026 scene; 3.889 km² of surface. |
| `ongole_2026_segformer` · buildings | 11,112 | — | Building extraction, 2026 scene. |
| `ongole_2026_segformer` · water | 475 | — | Water, 2026 scene. |
| `Ongole_ORI_V3_waterlog` · waterlog_sections | **19,898** | — | Waterlogging risk by road section. |
| `Ongole_ORI_V3_waterlog` · waterlog_ponds | **11,127** | — | Ponding locations. |
| `Ongole_ORI_V3_road_damage` · road_damage | **9,309** | 0.040 km² | 8,475 potholes, 301 transverse cracks, 221 longitudinal, 118 repair patches, 34 alligator. |
| `Ongole_ORI_V3_pothole_depth` | 2,797 | — | Potholes with a measured depth. |
| `Ongole_ORI_V3_encroachment` | 4,716 | — | Encroachment findings. |
| `guntur_road_damage` | 2,168 | 0.009 km² | Road damage over the Guntur sample. |
| `guntur_roads_kb` · road_potholes | 1,123 | — | Potholes joined to Guntur roads. |
| `ai_segmentation` · land_cover_20261114 | 2,007 | — | Vectorised land cover, dated run. |
| `ai_segmentation` · building_2026* | 536 total | — | Five dated building runs: 17, 79, 267, 34, 139. |

**Label coverage is partial, and this matters for every score quoted below.**
The 30,517 digitised buildings cover roughly 42% of a typical drawn AOI, not the
whole city. Any precision figure computed over a whole AOI is therefore wrong —
detections in the unlabelled 58% count as false positives when they may be
correct. Every score in §4 is computed **inside the labelled region only**, which
is the only way the number means what it appears to mean.

Roads have no equivalent caveat for extent — the 806.3 km of centreline spans the
city — but they have a worse one for shape, in §3.2.

## 3. Training datasets, by model

### 3.1 Land-cover / semantic segmentation — SegFormer-B5

| | |
|---|---|
| Total | **18,240 chips**, 512 × 512 GeoTIFF |
| Split | 15,504 train (85%) / 2,736 validation (15%) |
| Coverage | **~4,779 km²** across 5 districts |
| Taxonomy | 8 classes remapped to 5 |

| District | Chips | Coverage |
|---|---|---|
| Nellore | 5,020 | ~1,315 km² |
| Guntur | 4,145 | ~1,086 km² |
| Anantapur | 4,027 | ~1,055 km² |
| Vijayawada | 2,977 | ~780 km² |
| Visakhapatnam | 2,071 | ~543 km² |

This is the only dataset in the platform that spans Andhra Pradesh rather than
one city.

### 3.2 Road extraction — DINOv3 + SharpDecoder

| | train | val | test | total |
|---|---|---|---|---|
| Chips | 7,389 | 1,086 | 783 | **9,258** |
| Road pixels | 8.15% | 7.02% | 5.31% | ~7.9% |
| All-zero masks | 14.5% | 23.3% | 31.0% | 16.9% |

512 px at 0.20 m = 102.4 m of ground per chip, 50% overlap, EPSG:32644.
9.21 GiB, 44,727 files.

The labels behind those chips are the **806.3 km** of aligned centreline in
`ongole_osm_roads_aligned_v2` (3,707 features), all of it inside the flown
imagery. At 20 cm the labelled network yields 2,557 chips that touch road, or
10,227 at 50% overlap; 9,258 survived the validity and split filters below.

**The split is spatial, not random** — 800 m blocks. Chips overlap and sit on one
continuous street network, so a random split would leak validation into training
and flatter every score. Nearest train chip to any val chip: 154 m, median 311 m.

Of the candidate grid, 24,396 positions were dropped: 19,232 with under 1% road
(except 10% of the fully road-free ones, 1,564 chips, kept as negatives so the
model learns what is *not* road), 2,256 under 95% valid imagery, 2,908 straddling
a split boundary.

**The test split is genuinely harder than val** — 5.31% road pixels against 8.15%,
a third of its masks empty against a seventh. The 800 m blocks that hashed to
test are more rural. Test scores are therefore not comparable to val scores;
val is the headline.

**A known limitation of the labels themselves:** they are OSM centrelines buffered
to a constant width, not digitised carriageway edges. A model learns the function
it is shown, so it reproduces constant-width ribbons. The project's own assessment
is that ~300 hand-traced chips would beat 2,557 buffered ones for shape quality.
This is the root cause of the `width_m` overestimate noted in §7.

### 3.3 Building delineation (drone) — HiSup

Trained on the Ongole drone ortho against the 30,517 hand-digitised footprints.

Validation set for the v2 retrain, at two resolutions:

| Set | Chips | GSD |
|---|---|---|
| OV1 | 393 | 0.12 m/px |
| OV2 | 180 | 0.24 m/px |

**The training chip count was not recorded** in the handover (`training_metrics.json`
holds the validation sets and the per-epoch history only).

### 3.4 Building delineation (satellite) — HiSup

Fine-tuned on Ongole 2017 and 2026 satellite at 30 cm. **Dataset size not
recorded** in this repository — the checkpoint arrived from the change-detection
suite with its metrics but not its chip manifest.

### 3.5 Open-plot detection — Mask2Former

193 hand-digitised open plots are the label set. **Chip count and split not
recorded**; the training script (`train_m2f_dinov3_final.py`) is not in this
repository, only the ported inference architecture.

### 3.6 Road damage / potholes — YOLOv8s

Trained at 1024 px. **Dataset size not recorded here.** The 9,309 damage findings
and 2,797 measured pothole depths in §2 are model *outputs* over Ongole, not the
training set.

---

## 4. Models in production

### 4.1 Building delineation — HiSup + SAM 3.1

| | |
|---|---|
| Task id | `hisup` |
| Architecture | HiSup, HRNetV2-W48 backbone (1,974 tensors) + SAM 3.1 Multiplex ViT-Large |
| Drone weights | `hisup_ongole.pth`, 1,191 MB (v1, default) |
| Alt drone weights | `hisup_drone_v2.pth`, 298 MB (via `HISUP_WEIGHTS`) |
| Satellite weights | `bldgchange/hisup_finetuned.pth`, 298 MB |
| Segmenter | `bldgchange/sam3.1_multiplex_fp16.safetensors`, 1,746 MB |
| Runs at | 0.125 m/px (drone), four resolutions, agreement vote |

**How the two models divide the work.** HiSup knows what a building is but paints
with a thick brush — a terrace comes back as one blob. SAM supplies crisp instance
boundaries but has no idea what a building is, so it outlines everything. SAM cuts,
HiSup decides: each SAM proposal is kept only where HiSup's building mask supports
it. The text prompt `"building"` is what stops SAM proposing roof *parts*.

Measured on a 9-window drone AOI against 54 surveyed buildings, instance-level at
IoU ≥ 0.5, inside the labelled region:

| Configuration | Detections | Precision | Recall | F1 |
|---|---|---|---|---|
| HiSup v2 alone | 36 | 0.833 | 0.556 | 0.667 |
| HiSup v2 + SAM 3.1, one resolution | 66 | 0.652 | 0.796 | 0.717 |
| **HiSup v1 + SAM 3.1 + 4-resolution vote (shipped)** | 61 | **0.770** | **0.870** | **0.817** |

On a larger AOI (111 windows, 1,433 buildings), HiSup v1 alone scored
P 0.848 / R 0.722 / F1 0.780, and HiSup v2 alone 0.802 / 0.527 / 0.636 — which is
why **v1 is the default** despite v2 being newer. v2 draws a cleaner boundary on the
roofs it finds and finds fewer of them: of 184 labels v1 found and v2 missed, the
median footprint is 69.7 m² against 144.3 m² for those both found, and 58% had
nothing drawn over them at all. That is a detection failure, not a boundary one.

v2's own training record: validation mean IoU 0.685 → **0.7612**, boundary F1
0.4833 → 0.6801 (OV1), best at epoch 5.

**SAM 2.1 was tried and rejected**, and is kept behind `suite_backend=sam2`. It takes
no prompt, so it proposes every object and a roof's facets, parapets and shadows all
pass HiSup's check — a fragment overlaps the mask as well as the whole roof does. It
split 1,433 buildings into 2,443 pieces (median footprint 50 m² against 127 m²),
precision 0.407, F1 0.484. Coarsening it made it worse (F1 0.314), because higher
thresholds keep the confident whole-terrace mask and discard the split.

### 4.2 Road extraction

| | |
|---|---|
| Task id | `roadnet` |
| Architecture | Frozen DINOv3 ViT-L/16 (SAT-493M pretraining) + SharpDecoder |
| Weights | `roadnet_dinov3_v3.pt`, 633 MB (`roadnet_dinov3_v2.pt` also present) |
| Outputs | Carriageway surface polygons + centrelines |

Normalisation is **not** ImageNet — the backbone is satellite-pretrained and has
its own statistics. Retrained on Ongole's 2017 and 2026 satellite as well as the
drone survey; it no longer mistakes railway track for road.

### 4.3 Land-use classification

| | |
|---|---|
| Task id | `landcover` |
| Architecture | Frozen DINOv3 ViT-L/16 (SAT-493M) + UPerNet, 9 classes |
| Weights | `landcover/best.pth`, 1,284 MB |
| Classes | unknown, bareland, rangeland, developed, road, tree, water, agriculture, building |
| Output | Class raster (GeoTIFF + colour table); vectors on request |

The building and road classes are supplied by the two dedicated detectors above;
the other six come from this model.

### 4.4 Semantic segmentation — SegFormer-B5

| | |
|---|---|
| Architecture | SegFormer-B5, ~84 M parameters, 5 classes |
| Weights | `best_model.pth`, 339 MB |
| Classes | Background, Buildings, Roads, Water Bodies, Open / Barren |
| Window | 1,536 px |

Validation on 2,736 held-out chips, mIoU **0.5474** (with 4-way TTA):

| Class | IoU |
|---|---|
| Background | 0.880 |
| Water | 0.635 |
| Road | 0.431 |
| Building | 0.430 |
| Open Land | 0.281 |

### 4.5 Open-plot detection

| | |
|---|---|
| Task id | `openplot` |
| Architecture | DINOv3 ViT-L/16 (SAT-493M) under Mask2Former |
| Weights | `openplot_m2f.pt`, 1,483 MB |

Score is the class probability multiplied by the mean mask probability inside the
mask, so a confident class with a smeared mask scores low.

### 4.6 Satellite building channel

| | |
|---|---|
| Architecture | DINOv3-based |
| Weights | `buildings_dino/sat_v2.pt`, 633 MB |

Supplies one channel to the fusion product; it does not own a map product.

### 4.7 Road damage / potholes

| | |
|---|---|
| Architecture | YOLOv8s, trained at 1024 px |
| Weights | `final_best.pt`, 22.6 MB |

Runs on CPU; detections are filtered to the road surface.

### 4.8 Two-epoch change models

| Task id | Label | Built on |
|---|---|---|
| `buildingchange` | Building change (2 epochs) | HiSup satellite + SAM 3.1, per-epoch delineation differenced |
| `waterchange` | Water change & encroachment | Land-cover classification on a shared grid |
| `vegchange` | Vegetation change | Land-cover classification on a shared grid |
| `floorchange` | Building floor change | Floor records — survey and elevation surveys; reads no imagery |

Building change draws footprints on each date and matches them as whole buildings
with a 2 m tolerance, so a roof leaning a different way on two passes is not read
as a demolition beside a new build.

---

## 5. Third-party pretrained models

Not trained by this project; used as supplied.

| Model | File | Size | Role |
|---|---|---|---|
| SAM 3.1 Multiplex ViT-Large | `bldgchange/sam3.1_multiplex_fp16.safetensors` | 1,746 MB | Prompted instance boundaries, both sensors |
| SAM 2.1 Hiera-Large | `sam2/sam2.1_hiera_large.pt` | 898 MB | Rejected alternative, kept behind a flag |
| DINOv3 ViT-L/16 SAT-493M | backbone | — | Frozen backbone for roads, land cover, open plots, satellite buildings |

---

## 6. Serving

Three nodes serve the same code from the same repository; the registry nominates
one and the webapp follows it.

| Node | GPU | Priority |
|---|---|---|
| `tbiaiserver` | A100-SXM4-40GB | 60 (serves by default) |
| `ashit_rai` | RTX 3050 6 GB | 94 |
| `trishul` | RTX 3050 4 GB | 96 |

Lower priority wins. `GET /api/version` reports the commit the running process
**loaded**, which is not the same question as what the checkout is on — a pulled
checkout whose server was never restarted serves old code and is indistinguishable
from outside. `urbanly-node/autoupdate.py` keeps a node current without
administrative rights on it.

---

## 7. Known gaps

Recorded here rather than left to be discovered.

**Not recorded at training time** — recoverable only from the original training
runs, if those are still held:

- HiSup drone training chip count (validation sets are recorded: 393 + 180).
- HiSup satellite dataset size and split.
- Open-plot training chip count and split.
- Pothole / road-damage training set size.

**Known measurement caveats:**

- Label coverage is ~42% of a typical AOI. Scores must be computed inside the
  labelled region or precision is meaningless.
- Road `width_m` is overestimated where the mask is wide — median 11.2 m and p90
  35 m against a true 3–6 m. The cause is in the labels, not the model: they are
  buffered OSM centrelines, so the model learned constant-width ribbons. Clipping
  recovered only 1.5%.
- The 2026 satellite scene has no labels, so nothing on it can be scored.
- TF32 and cuDNN autotuning are enabled on every node, so repeat runs differ by
  roughly 0.2% in area. Any smaller difference between two runs is noise.
- `hisup_drone_v2.pth` and `hisup_ongole.pth` need **different input statistics**
  (128/50 and ImageNet respectively). The pairing follows the loaded filename, so
  a node that falls back to the other checkpoint still normalises correctly.
