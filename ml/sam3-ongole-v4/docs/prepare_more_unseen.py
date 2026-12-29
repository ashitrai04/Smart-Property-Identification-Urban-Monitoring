"""
Extract 32 Additional Strictly Unseen Ongole Drone Clips (Diverse Zones)
========================================================================
Extracts 32 new 1008x1008 (0.12 m/px) clips from Ongole_ORI_V3_jpeg92.tif (OV1)
strictly disjoint from all 315 train, 16 val, and 16 test_unseen tiles in manifest.json.
Covers dense core, medium residential, and outer mixed/shed zones (>= 10 GT buildings).
"""

import os
import sys
import json
import random

TECH_SP = r"C:\Users\TRAINER\anaconda3\envs\technomania\Lib\site-packages"
TECH_BIN = r"C:\Users\TRAINER\anaconda3\envs\technomania\Library\bin"
if TECH_SP not in sys.path:
    sys.path.append(TECH_SP)
if hasattr(os, "add_dll_directory"):
    if os.path.isdir(TECH_BIN):
        os.add_dll_directory(TECH_BIN)

import numpy as np
from PIL import Image
import rasterio
import rasterio.windows
import geopandas as gpd

BASE = r"C:\Users\TRAINER\Desktop\50 lakh"
sys.path.insert(0, os.path.join(BASE, "sam3_finetune"))
from prepare_drone_dataset import extract_tile_targets, DRONE_TIF, GT_SHP, TILE_SIZE, MASK_SIZE

MANIFEST_OLD = os.path.join(BASE, "sam3_finetune", "dataset", "manifest.json")
OUT_DIR = os.path.join(BASE, "sam3_finetune", "dataset_more_unseen")


def main():
    random.seed(123)
    os.makedirs(os.path.join(OUT_DIR, "images"), exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, "annotations"), exist_ok=True)

    old_m = json.load(open(MANIFEST_OLD, "r", encoding="utf-8"))
    used_coords = set()
    for sp, items in old_m["splits"].items():
        for it in items:
            used_coords.add((it["col"], it["row"]))

    # Also enforce a 1-tile buffer around all 315 train tiles and 16 val tiles so no adjacency leakage
    blocked = set(used_coords)
    for sp in ("train", "val"):
        for it in old_m["splits"][sp]:
            for dc in (-TILE_SIZE, 0, TILE_SIZE):
                for dr in (-TILE_SIZE, 0, TILE_SIZE):
                    blocked.add((it["col"] + dc, it["row"] + dr))

    print("[*] Loading shapefile...")
    gdf = gpd.read_file(GT_SHP)
    sindex = gdf.sindex

    dense_cands = []
    medium_cands = []

    with rasterio.open(DRONE_TIF, OVERVIEW_LEVEL=1) as src:
        crs_str = str(src.crs)
        for r in range(25928, 112000, TILE_SIZE):
            for c in range(25928, 112000, TILE_SIZE):
                if (c, r) in blocked:
                    continue
                win = rasterio.windows.Window(c, r, TILE_SIZE, TILE_SIZE)
                bounds = rasterio.windows.bounds(win, src.transform)
                n_cand = len(list(sindex.intersection(bounds)))
                if n_cand >= 50:
                    dense_cands.append((n_cand, c, r))
                elif 12 <= n_cand < 50:
                    medium_cands.append((n_cand, c, r))

        print(f"[*] Found unseen candidates: dense(>=50)={len(dense_cands)} | medium(12..49)={len(medium_cands)}")
        random.shuffle(dense_cands)
        random.shuffle(medium_cands)
        # Pick 16 diverse dense + 16 diverse medium/suburban tiles = 32 new unseen clips
        chosen = []
        for pool, target_n in [(dense_cands, 16), (medium_cands, 16)]:
            kept = 0
            for _, c, r in pool:
                if kept >= target_n:
                    break
                win = rasterio.windows.Window(c, r, TILE_SIZE, TILE_SIZE)
                arr = np.transpose(src.read([1, 2, 3], window=win), (1, 2, 0))
                if arr.shape != (TILE_SIZE, TILE_SIZE, 3):
                    continue
                if (arr.max(axis=2) > 8).mean() < 0.95:
                    continue
                boxes, masks, wkts = extract_tile_targets(gdf, sindex, win, src.transform, TILE_SIZE, MASK_SIZE)
                if len(boxes) < 10:
                    continue
                tile_id = f"c{c}_r{r}"
                Image.fromarray(arr).save(os.path.join(OUT_DIR, "images", f"{tile_id}.png"))
                np.savez_compressed(
                    os.path.join(OUT_DIR, "annotations", f"{tile_id}.npz"),
                    boxes_cxcywh=np.asarray(boxes, dtype=np.float32),
                    masks_288=np.asarray(masks, dtype=bool),
                    polys_wkt=np.asarray(wkts, dtype=object),
                )
                tf_w = rasterio.windows.transform(win, src.transform)
                chosen.append({
                    "tile_id": tile_id,
                    "col": c,
                    "row": r,
                    "n_buildings": len(boxes),
                    "zone": "dense" if target_n == 16 and pool is dense_cands else "medium_suburban",
                    "transform": [tf_w.a, tf_w.b, tf_w.c, tf_w.d, tf_w.e, tf_w.f],
                    "bounds": list(rasterio.windows.bounds(win, src.transform)),
                })
                kept += 1

    manifest = {
        "crs": crs_str,
        "tile_size": TILE_SIZE,
        "mask_size": MASK_SIZE,
        "tiles": chosen,
        "total_buildings": sum(x["n_buildings"] for x in chosen),
    }
    mpath = os.path.join(OUT_DIR, "manifest.json")
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"[+] Saved {len(chosen)} new unseen clips ({manifest['total_buildings']} GT buildings) -> {mpath}")


if __name__ == "__main__":
    main()
