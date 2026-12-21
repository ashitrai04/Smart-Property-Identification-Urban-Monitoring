"""Parking lots, from the Ongole parking bundle (hybrid v4).

The detection is the bundle's own infer_parking_v4.py, unchanged in what it
does and in every threshold:

  1. a ResNet34-UNet (parking_v2_best.pth) marks parking surface at 0.20 m,
     on 320 px tiles with half-tile overlap, threshold 0.35, a 3x3 opening,
     and polygons of at least 50 m2;
  2. each candidate is dropped if more than 35 % of it lies on a street
     (OSM 2022 road lines buffered 10 m, 14 m on major roads, service roads
     ignored), which removes moving traffic;
  3. what is left must hold at least two vehicles seen by a pretrained aerial
     detector (yolov8m-obb, DOTA classes) at 0.06 m, off the street and
     within 4 m of the lot;
  4. verified lots closer than 10 m are merged and each is regularised to its
     minimum rotated rectangle when that covers at least half of it.

What is this platform's is only the input: instead of reading a whole GeoTIFF
it reads the drawn area out of the registered image, and the result is kept
to the lots whose centre is inside that area. It needs imagery fine enough to
see a vehicle at 6 cm, so it runs on the drone survey and not on satellite.
"""
import os
import threading

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHT_DIR = os.environ.get("PARKING_WEIGHTS_DIR") or os.path.join(HERE, "weights", "parking")
UNET_WEIGHTS = os.path.join(WEIGHT_DIR, "parking_v2_best.pth")
YOLO_WEIGHTS = os.path.join(WEIGHT_DIR, "yolov8m-obb.pt")
ROADS = os.path.join(WEIGHT_DIR, "ongole_osm_2022_road_lines.geojson")

# The bundle's constants, as shipped.
V2_RES, V2_TILE, V2_THRESH = 0.20, 320, 0.35
V3_RES, V3_CONF = 0.06, 0.18
MIN_VEHICLES_IN_LOT = 2
MAX_ROAD_OVERLAP = 0.35
MERGE_GAP_M = 10.0
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
# Coarser than this and a vehicle is a couple of pixels: the verifier cannot
# see it, so the run is refused rather than returning an empty map.
MAX_GSD = 0.15


class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1, bias=False), nn.BatchNorm2d(out_c), nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1, bias=False), nn.BatchNorm2d(out_c), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class ResNet34UNet(nn.Module):
    def __init__(self):
        super().__init__()
        import torchvision.models as models
        enc = models.resnet34(weights=None)
        self.stem = nn.Sequential(enc.conv1, enc.bn1, enc.relu)
        self.pool = enc.maxpool
        self.e1, self.e2, self.e3, self.e4 = enc.layer1, enc.layer2, enc.layer3, enc.layer4
        self.up4, self.up3 = ConvBlock(512 + 256, 256), ConvBlock(256 + 128, 128)
        self.up2, self.up1 = ConvBlock(128 + 64, 64), ConvBlock(64 + 64, 32)
        self.head = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        s0 = self.stem(x); s1 = self.e1(self.pool(s0)); s2 = self.e2(s1); s3 = self.e3(s2); s4 = self.e4(s3)
        d4 = self.up4(torch.cat([F.interpolate(s4, size=s3.shape[2:], mode="bilinear", align_corners=False), s3], 1))
        d3 = self.up3(torch.cat([F.interpolate(d4, size=s2.shape[2:], mode="bilinear", align_corners=False), s2], 1))
        d2 = self.up2(torch.cat([F.interpolate(d3, size=s1.shape[2:], mode="bilinear", align_corners=False), s1], 1))
        d1 = self.up1(torch.cat([F.interpolate(d2, size=s0.shape[2:], mode="bilinear", align_corners=False), s0], 1))
        return F.interpolate(self.head(d1), size=x.shape[2:], mode="bilinear", align_corners=False)


def morph_open(mask_np, k=3):
    t = torch.from_numpy(mask_np.astype(np.float32))[None, None]
    eroded = -F.max_pool2d(-t, kernel_size=k, stride=1, padding=k // 2)
    opened = F.max_pool2d(eroded, kernel_size=k, stride=1, padding=k // 2)
    return (opened[0, 0].numpy() > 0.5).astype(np.uint8)


def regularize_polygon(poly):
    if poly.area < 50.0:
        return None
    mrr = poly.minimum_rotated_rectangle
    return mrr if (mrr.area > 0 and poly.area / mrr.area >= 0.50) else poly.simplify(0.4, preserve_topology=True)


def load_roads(roads_path, crs):
    import geopandas as gpd
    from shapely.ops import unary_union
    if not roads_path or not os.path.exists(roads_path):
        return None
    rg = gpd.read_file(roads_path).to_crs(crs)
    if "highway" in rg.columns:
        rg = rg[rg["highway"] != "service"]
        wide = {"motorway", "trunk", "primary", "secondary"}
        return unary_union([g.buffer(14.0 if str(h) in wide else 10.0) for g, h in zip(rg.geometry, rg["highway"])])
    return unary_union(rg.geometry.buffer(12.0))


_lock = threading.Lock()
_models = {}
LOAD_INFO = {"loaded": False}


def available():
    return all(os.path.exists(p) for p in (UNET_WEIGHTS, YOLO_WEIGHTS))


def _load(device):
    with _lock:
        if "unet" not in _models:
            from ultralytics import YOLO
            unet = ResNet34UNet().to(device)
            # weights_only: the file is a plain state dict, and loading it this
            # way cannot run code from it.
            unet.load_state_dict(torch.load(UNET_WEIGHTS, map_location=device, weights_only=True))
            unet.eval()
            yolo = YOLO(YOLO_WEIGHTS)
            _models.update(unet=unet, yolo=yolo,
                           veh=({k for k, v in yolo.names.items() if "vehicle" in v.lower()}))
            LOAD_INFO.update(loaded=True)
        return _models["unet"], _models["yolo"], _models["veh"]


def detect(src, aoi, cancelled=lambda: False, progress=lambda f: None):
    """Parking lots inside `aoi` (a shapely geometry in src's CRS).

    Returns a list of (polygon, properties) in src's CRS.
    """
    import gc
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.features import shapes
    from rasterio.transform import from_bounds
    from rasterio.windows import Window, from_bounds as win_from_bounds
    from shapely.geometry import Point, shape
    from shapely.ops import unary_union

    gsd = abs(src.transform.a)
    if gsd > MAX_GSD:
        raise ValueError("parking detection needs imagery of %.2f m or finer to see the "
                         "vehicles that confirm a lot; this image is %.2f m - pick the drone survey"
                         % (MAX_GSD, gsd))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    unet, yolo, veh_classes = _load(device)
    road_mask = load_roads(ROADS, src.crs)

    # 1. The drawn area at 0.20 m, as the bundle reads the whole image.
    b = aoi.bounds
    win = win_from_bounds(*b, src.transform)
    H2 = max(1, int(round((b[3] - b[1]) / V2_RES)))
    W2 = max(1, int(round((b[2] - b[0]) / V2_RES)))
    rgb2 = np.transpose(src.read([1, 2, 3], window=win, out_shape=(3, H2, W2),
                                 resampling=Resampling.bilinear, boundless=True), (1, 2, 0)).astype(np.uint8)
    tr2 = from_bounds(*b, W2, H2)

    valid2 = (rgb2.sum(axis=-1) > 0)
    prob_sum, cnt = np.zeros((H2, W2), dtype=np.float16), np.zeros((H2, W2), dtype=np.uint8)
    rows_ = list(range(0, max(1, H2 - V2_TILE + 1), V2_TILE // 2))
    cols_ = list(range(0, max(1, W2 - V2_TILE + 1), V2_TILE // 2))
    total = max(1, len(rows_) * len(cols_))
    k = 0
    with torch.no_grad():
        for r in rows_:
            for c in cols_:
                k += 1
                if cancelled():
                    return None
                r1, c1 = min(r + V2_TILE, H2), min(c + V2_TILE, W2)
                r0, c0 = max(0, r1 - V2_TILE), max(0, c1 - V2_TILE)
                if valid2[r0:r1, c0:c1].mean() < 0.2:
                    continue
                tile = (rgb2[r0:r1, c0:c1].astype(np.float32) / 255.0 - MEAN) / STD
                pr = torch.sigmoid(unet(torch.from_numpy(np.transpose(tile, (2, 0, 1))).unsqueeze(0).to(device)))[0, 0].cpu().numpy()
                prob_sum[r0:r1, c0:c1] += pr.astype(np.float16); cnt[r0:r1, c0:c1] += 1
            progress(0.6 * k / total)
    prob = prob_sum.astype(np.float32) / np.maximum(cnt, 1)
    bin_mask = morph_open((prob >= V2_THRESH).astype(np.uint8), k=3)
    v2_polys = [shape(g) for g, _ in shapes(bin_mask, mask=(bin_mask == 1), transform=tr2) if shape(g).area >= 50.0]
    del rgb2, valid2, prob_sum, cnt, prob, bin_mask
    gc.collect()

    # 2-3. Street filter, then the vehicle check at 0.06 m.
    verified = []
    s3 = V3_RES / abs(src.transform.a)
    for i, poly in enumerate(v2_polys):
        if cancelled():
            return None
        progress(0.6 + 0.35 * (i + 1) / max(1, len(v2_polys)))
        if road_mask is not None and (poly.intersection(road_mask).area / max(poly.area, 1.0)) > MAX_ROAD_OVERLAP:
            continue
        minx, miny, maxx, maxy = poly.bounds
        c0, r1 = ~src.transform * (minx - 10.0, miny - 10.0); c1, r0 = ~src.transform * (maxx + 10.0, maxy + 10.0)
        x0, x1 = max(0, int(min(c0, c1))), min(src.width, int(max(c0, c1)))
        y0, y1 = max(0, int(min(r0, r1))), min(src.height, int(max(r0, r1)))
        if x1 - x0 < 32 or y1 - y0 < 32:
            continue
        w = Window(x0, y0, x1 - x0, y1 - y0)
        oh, ow = min(1280, max(128, int(round((y1 - y0) / s3)))), min(1280, max(128, int(round((x1 - x0) / s3))))
        tile = np.transpose(src.read([1, 2, 3], window=w, out_shape=(3, oh, ow), resampling=Resampling.bilinear), (1, 2, 0)).astype(np.uint8)
        wtr = src.window_transform(w) * rasterio.Affine.scale((x1 - x0) / ow, (y1 - y0) / oh)
        res = yolo.predict(tile, imgsz=max(oh, ow), conf=V3_CONF, verbose=False)[0]
        off_road = 0
        if res.obb is not None and len(res.obb) > 0:
            for (cx, cy, _, _, _), cl in zip(res.obb.xywhr.cpu().numpy(), res.obb.cls.cpu().numpy().astype(int)):
                if cl in veh_classes:
                    pt = Point(wtr * (float(cx), float(cy)))
                    if poly.buffer(4.0).contains(pt) and (road_mask is None or not road_mask.contains(pt)):
                        off_road += 1
        if off_road >= MIN_VEHICLES_IN_LOT:
            verified.append(poly)

    # 4. Merge close lots and regularise.
    clean_lots = []
    if verified:
        merged = unary_union([g.buffer(MERGE_GAP_M / 2.0) for g in verified])
        mlist = list(merged.geoms) if merged.geom_type == "MultiPolygon" else [merged]
        clean_lots = [rp for g in mlist if (rp := regularize_polygon(g.buffer(-MERGE_GAP_M / 2.0))) is not None]
    out = []
    for g in clean_lots:
        if aoi.contains(g.representative_point()):
            out.append((g, {"area_m2": round(g.area, 1)}))
    progress(1.0)
    return out
