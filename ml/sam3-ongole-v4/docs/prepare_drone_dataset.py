"""
Curate Spatially Disjoint Ongole Drone Clips for SAM 3.1 Fine-Tuning
====================================================================
Extracts non-overlapping 1008x1008 (0.12 m/px) clips from Ongole_ORI_V3_jpeg92.tif (OV1)
aligned with drone_building data.shp, and splits them into strictly disjoint regions:
  - Train:       West urban half (c <= 59192), up to 80 tiles
  - Val:         North-East block (c >= 60200, r <= 58184), up to 16 tiles
  - Unseen Test: South-East block (c >= 60200, r >= 60200), up to 16 tiles
                 (includes the exact benchmark clip c=60200, r=60200)
"""

import os
import sys
import json

TECH_SP = r"C:\Users\TRAINER\anaconda3\envs\technomania\Lib\site-packages"
TECH_BIN = r"C:\Users\TRAINER\anaconda3\envs\technomania\Library\bin"
if TECH_SP not in sys.path:
    sys.path.append(TECH_SP)
if hasattr(os, "add_dll_directory"):
    if os.path.isdir(TECH_BIN):
        os.add_dll_directory(TECH_BIN)

import numpy as np
import cv2
from PIL import Image
import rasterio
import rasterio.windows
import geopandas as gpd
from shapely.geometry import Polygon, MultiPolygon, box

BASE = r"C:\Users\TRAINER\Desktop\50 lakh"
DRONE_TIF = os.path.join(BASE, "drone_data", "Ongole_ORI_V3_jpeg92.tif")
GT_SHP = os.path.join(BASE, "drone_building data", "drone_building data.shp")
OUT_DIR = os.path.join(BASE, "sam3_finetune", "dataset")

TILE_SIZE = 1008
MASK_SIZE = 288  # Native SAM 3 segmentation_head output spatial size (1008/14 * 4 = 288)
MIN_BLDGS = 18
MIN_POLY_PX = 350  # ~5.0 m^2 at 0.12 m/px


def extract_tile_targets(gdf, sindex, win, src_transform, tile_size=1008, mask_size=288):
    tf_w = rasterio.windows.transform(win, src_transform)
    inv_tf = ~tf_w
    bounds = rasterio.windows.bounds(win, src_transform)
    clip_box = box(*bounds)
    cand_idx = list(sindex.intersection(bounds))
    if not cand_idx:
        return [], [], []

    boxes_cxcywh = []
    masks_288 = []
    polys_wkt = []
    scale_m = mask_size / float(tile_size)

    for idx in cand_idx:
        geom = gdf.geometry.iloc[idx]
        inter = geom.intersection(clip_box)
        if inter.is_empty:
            continue
        geoms = inter.geoms if isinstance(inter, MultiPolygon) else [inter]
        for g in geoms:
            if g.geom_type != "Polygon" or g.area < 4.5:
                continue
            px_coords = np.array([inv_tf * (x, y) for x, y in g.exterior.coords], dtype=np.float32)
            p_px = Polygon(px_coords)
            if not p_px.is_valid:
                p_px = p_px.buffer(0)
            if isinstance(p_px, MultiPolygon):
                p_px = max(p_px.geoms, key=lambda q: q.area)
            if not p_px.is_valid or p_px.area < MIN_POLY_PX:
                continue

            minx, miny, maxx, maxy = p_px.bounds
            bw = maxx - minx
            bh = maxy - miny
            if bw < 6.0 or bh < 6.0:
                continue
            # Require clipped polygon to not be just a tiny 1-2px edge sliver
            cx = 0.5 * (minx + maxx) / tile_size
            cy = 0.5 * (miny + maxy) / tile_size
            wn = bw / tile_size
            hn = bh / tile_size

            m = np.zeros((mask_size, mask_size), dtype=np.uint8)
            pts_m = np.round(np.array(p_px.exterior.coords) * scale_m).astype(np.int32)
            cv2.fillPoly(m, [pts_m], 1)
            if m.sum() < 12:
                continue

            boxes_cxcywh.append([cx, cy, wn, hn])
            masks_288.append(m.astype(bool))
            polys_wkt.append(p_px.wkt)

    return boxes_cxcywh, masks_288, polys_wkt


def main():
    os.makedirs(os.path.join(OUT_DIR, "images"), exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, "annotations"), exist_ok=True)

    print("[*] Loading building shapefile...")
    gdf = gpd.read_file(GT_SHP)
    sindex = gdf.sindex

    train_cands, val_cands, test_cands = [], [], []

    with rasterio.open(DRONE_TIF, OVERVIEW_LEVEL=1) as src:
        crs_str = str(src.crs)
        # Grid aligned to (60200, 60200): 60200 - 34*1008 = 25928
        for r in range(25928, 110000, TILE_SIZE):
            for c in range(25928, 110000, TILE_SIZE):
                win = rasterio.windows.Window(c, r, TILE_SIZE, TILE_SIZE)
                bounds = rasterio.windows.bounds(win, src.transform)
                cand_idx = list(sindex.intersection(bounds))
                if len(cand_idx) < MIN_BLDGS:
                    continue

                # Strictly spatially disjoint blocks:
                # - test_unseen: 60200 <= c <= 74312 and 60200 <= r <= 74312
                # - val:         60200 <= c <= 74312 and 48104 <= r <= 58184
                # - train:       everywhere else outside a 1-tile buffer around val/test_unseen
                in_test = (60200 <= c <= 74312) and (60200 <= r <= 74312)
                in_val = (60200 <= c <= 74312) and (48104 <= r <= 58184)
                in_buffer = (59192 <= c <= 75320) and (47096 <= r <= 75320)
                if in_test:
                    test_cands.append((len(cand_idx), c, r))
                elif in_val:
                    val_cands.append((len(cand_idx), c, r))
                elif not in_buffer:
                    train_cands.append((len(cand_idx), c, r))

        # Sort by building density (highest first), but ensure (60200, 60200) is first in test_unseen
        train_cands.sort(reverse=True)
        val_cands.sort(reverse=True)
        test_cands.sort(key=lambda x: (x[1] == 60200 and x[2] == 60200, x[0]), reverse=True)

        targets_per_split = [
            ("train", train_cands, 360),
            ("val", val_cands, 16),
            ("test_unseen", test_cands, 16),
        ]

        manifest = {
            "crs": crs_str,
            "tile_size": TILE_SIZE,
            "mask_size": MASK_SIZE,
            "res_m_per_px": list(src.res),
            "splits": {"train": [], "val": [], "test_unseen": []},
        }

        for split, cands, limit in targets_per_split:
            kept = 0
            for _, c, r in cands:
                if kept >= limit:
                    break
                win = rasterio.windows.Window(c, r, TILE_SIZE, TILE_SIZE)
                tile_id = f"c{c}_r{r}"
                img_path = os.path.join(OUT_DIR, "images", f"{tile_id}.png")
                ann_path = os.path.join(OUT_DIR, "annotations", f"{tile_id}.npz")

                if os.path.exists(img_path) and os.path.exists(ann_path):
                    ann_old = np.load(ann_path, allow_pickle=True)
                    n_b = int(len(ann_old["boxes_cxcywh"]))
                    ann_old.close()
                    if n_b < MIN_BLDGS:
                        continue
                else:
                    arr = np.transpose(src.read([1, 2, 3], window=win), (1, 2, 0))
                    if arr.shape != (TILE_SIZE, TILE_SIZE, 3):
                        continue
                    if (arr.max(axis=2) > 8).mean() < 0.95:
                        continue

                    boxes, masks, wkts = extract_tile_targets(gdf, sindex, win, src.transform, TILE_SIZE, MASK_SIZE)
                    if len(boxes) < MIN_BLDGS:
                        continue

                    Image.fromarray(arr).save(img_path)
                    np.savez_compressed(
                        ann_path,
                        boxes_cxcywh=np.asarray(boxes, dtype=np.float32),
                        masks_288=np.asarray(masks, dtype=bool),
                        polys_wkt=np.asarray(wkts, dtype=object),
                    )
                    n_b = len(boxes)

                tf_w = rasterio.windows.transform(win, src.transform)
                manifest["splits"][split].append({
                    "tile_id": tile_id,
                    "col": c,
                    "row": r,
                    "n_buildings": n_b,
                    "transform": [tf_w.a, tf_w.b, tf_w.c, tf_w.d, tf_w.e, tf_w.f],
                    "bounds": list(rasterio.windows.bounds(win, src.transform)),
                })
                kept += 1
            print(f"[+] Split '{split}': {kept} tiles saved")

    manifest_path = os.path.join(OUT_DIR, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"[+] Saved dataset manifest: {manifest_path}")


if __name__ == "__main__":
    main()
