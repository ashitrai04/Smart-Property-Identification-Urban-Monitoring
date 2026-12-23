"""
Building change detection over two epochs - the inference pass.

This is the Satellite_Change_Detection_Suite's run_unseen_change_detection.py
with its command line replaced by a function call. The sequence is unchanged:
read T2's grid, warp T1 onto it, estimate a bounded shift per macro-chunk,
extract buildings from each epoch, deduplicate across the seams, then classify
in world coordinates with a roof-lean tolerance.

Two details are worth knowing before changing anything here.

The shift estimate is bounded and then sanity-checked against the other
chunks. An unbounded correlation peak on a chunk that is mostly vegetation
snaps to whatever matches best, which is noise, and a bogus shift turns every
building in that chunk into a NEW + DEMOLISHED pair. A chunk whose peak is
weak or implausibly large inherits the median of the confident chunks instead.

Classification happens in metres, not pixels, and compares a polygon against
the other epoch's polygons buffered by the lean tolerance. These are 30 cm
satellite images taken years apart at different off-nadir angles, so the same
roof can sit two metres away in the two epochs; without the buffer that roof
is reported twice, once as new and once as demolished.

Everything except detect_change() is copied byte-for-byte from the suite.

Source of truth: ml/building-change-suite/run_unseen_change_detection.py
"""
import os
import time

# A server started from a Jupyter kernel inherits that kernel's
# MPLBACKEND=module://matplotlib_inline.backend_inline. That backend only
# resolves inside IPython, so anything that imports matplotlib dies at import
# with "Key backend: ... is not a valid value for backend" - and the one task
# that imports matplotlib is building change, which therefore failed
# instantly, before reading a single window, on the node that was started
# from a notebook. matplotlib.use("Agg") does not save it: the import itself
# is what raises. Nothing here draws to a screen, so clear the inherited
# value before matplotlib can be imported anywhere.
_mpl = os.environ.get("MPLBACKEND", "")
if not _mpl or _mpl.startswith("module://"):
    os.environ["MPLBACKEND"] = "Agg"

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")           # before pyplot: this runs in a worker thread
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import rasterio
import rasterio.features
import rasterio.windows
from rasterio.warp import Resampling, reproject, transform_bounds
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.strtree import STRtree

import bldgchange_arch as A

# The five classes the change raster carries, and the ids export_raster_mask
# burns into it. Kept here because the webapp's legend is built from them.
CLASSES = {
    0: ("background", "Not built either date", "no building on either date", "#000000", 0),
    1: ("persistent", "Built on both dates", "a building stood on both dates", "#2979FF", 160),
    2: ("expanded", "Footprint grew", "the building stood on both dates and grew by more than a third", "#FF9100", 210),
    3: ("demolished", "Demolished", "a building stood on the earlier date and has gone", "#FF1744", 220),
    4: ("new", "New building", "no building on the earlier date, a building now", "#00E676", 220),
    # The two classes the vector comparison can tell apart and a per-pixel
    # one cannot. A plot that was re-drawn between the dates - three roofs in
    # 2017 coming back as one in 2026 - is one finding about one plot, not a
    # demolition next to a new build.
    5: ("reduced", "Footprint shrank", "the building stood on both dates and lost more than a third", "#FFD600", 210),
    6: ("redeveloped", "Plot redeveloped", "buildings stood on both dates but the plot was re-divided", "#D500F9", 215),
    # Building change v3's honest answer when the evidence is between "there"
    # and "not there": shown, never counted as a change.
    7: ("not_assessed", "Check by eye", "the evidence does not decide - look at this one in the imagery", "#D2D2D2", 160),
}
# Alpha matches export_raster_mask's embedded table, so the map overlay and a
# QGIS open of the same file look the same.
COLORMAP = {0: (0, 0, 0, 0), 1: (41, 121, 255, 160), 2: (255, 145, 0, 210),
            3: (255, 23, 68, 220), 4: (0, 230, 118, 220),
            5: (255, 214, 0, 210), 6: (213, 0, 249, 215)}
TYPE_TO_ID = {"PERSISTENT": 1, "EXPANDED": 2, "DEMOLISHED": 3,
              "NEW_CONSTRUCTION": 4, "REDUCED": 5, "REDEVELOPED": 6,
              "NOT_ASSESSED": 7}
ID_TO_TYPE = {v: k for k, v in TYPE_TO_ID.items()}


def class_stats(gdf):
    """Per-class pixel and area totals, keyed by the legend's own class names.

    Shaped like the dict waterchange.compare() produces, because legend()
    below and the webapp's report builder both read it that way.
    """
    out = {}
    for i, (name, _label, _note, _colour, _alpha) in CLASSES.items():
        if i == 0:
            continue
        ctype = ID_TO_TYPE[i]
        sub = gdf[gdf["change_type"] == ctype] if len(gdf) else gdf
        area = float(sub.geometry.area.sum()) if len(sub) else 0.0
        out[name] = {"count": int(len(sub)), "area_m2": round(area, 2),
                     "area_ha": round(area / 1e4, 4)}
    return out


def legend(stats=None):
    """The key for the change raster, in the raster's own colours.

    Same shape and field names as waterchange.legend and classchange.legend,
    so the webapp, the report builder and the QGIS plugin need no special
    case for this product - only the words differ.
    """
    cls = (stats or {}).get("classes") or {}
    px_area = (stats or {}).get("px_area_m2")
    out = []
    for i in sorted(CLASSES):
        name, label, note, colour, alpha = CLASSES[i]
        row = {"id": i, "name": name, "label": label, "color": colour,
               "alpha": alpha, "note": note}
        if i != 0:
            s = cls.get(name)
            if s:
                row.update(count=s.get("count"), area_m2=s.get("area_m2"),
                           area_ha=s.get("area_ha"))
                # The report filters classes on pixels or area, so a product
                # measured in polygons still has to offer a pixel count.
                if px_area:
                    row["pixels"] = int(round((s.get("area_m2") or 0) / px_area))
        out.append(row)
    return out


def resolve_rgb_and_ndvi(arr, band_mode="auto"):
    """
    Normalizes any 3-band or 4+ band (uint8 or uint16) satellite raster window
    into a crisp uint8 RGB array plus optional float32 NDVI array.
    """
    n_bands = arr.shape[0]
    dtype = arr.dtype

    if band_mode == "auto":
        # Heuristic: 4+ band UInt16 imagery (e.g., WorldView/Pleiades BGR+NIR) has NIR in band 4
        # and noticeably higher Band 3 mean than Band 1 mean when ordered BGRN.
        if n_bands >= 4 and dtype != np.uint8:
            b1_mean = float(np.mean(arr[0][arr[0] > 0])) if np.any(arr[0] > 0) else 0.0
            b3_mean = float(np.mean(arr[2][arr[2] > 0])) if np.any(arr[2] > 0) else 0.0
            mode = "bgrn" if b3_mean >= b1_mean else "rgbn"
        elif n_bands >= 4:
            mode = "rgbn"
        else:
            mode = "rgb"
    else:
        mode = band_mode

    ndvi = None
    if mode == "bgrn" and n_bands >= 4:
        rgb_f = np.stack([arr[2], arr[1], arr[0]], axis=-1).astype(np.float32)
        nir_f = arr[3].astype(np.float32)
        red_f = arr[2].astype(np.float32)
        ndvi = (nir_f - red_f) / (nir_f + red_f + 1e-6)
    elif mode == "rgbn" and n_bands >= 4:
        rgb_f = np.stack([arr[0], arr[1], arr[2]], axis=-1).astype(np.float32)
        nir_f = arr[3].astype(np.float32)
        red_f = arr[0].astype(np.float32)
        ndvi = (nir_f - red_f) / (nir_f + red_f + 1e-6)
    elif mode == "bgr" and n_bands >= 3:
        rgb_f = np.stack([arr[2], arr[1], arr[0]], axis=-1).astype(np.float32)
    else:
        rgb_f = np.transpose(arr[:3], (1, 2, 0)).astype(np.float32)

    if dtype == np.uint8 and mode in ("rgb", "bgr"):
        return np.clip(rgb_f, 0, 255).astype(np.uint8), ndvi

    out = np.zeros_like(rgb_f, dtype=np.uint8)
    for c in range(3):
        vals = rgb_f[..., c]
        valid = vals[vals > 0]
        if len(valid) > 100:
            lo, hi = np.percentile(valid, [2.0, 98.5])
        else:
            lo, hi = 0.0, max(1.0, float(vals.max()))
        out[..., c] = np.clip((vals - lo) / (hi - lo + 1e-6) * 255.0, 0, 255).astype(np.uint8)
    return out, ndvi


def read_t1_matched_to_t2_grid(s17, dst_bounds, dst_h, dst_w, dst_tf, dst_crs):
    """Reads T1 RGB bands warped directly onto T2's exact pixel grid and CRS."""
    n_read = min(3, s17.count)
    if s17.crs == dst_crs:
        win17 = rasterio.windows.from_bounds(*dst_bounds, transform=s17.transform)
        arr17 = s17.read(
            list(range(1, n_read + 1)),
            window=win17,
            out_shape=(n_read, dst_h, dst_w),
            resampling=Resampling.bilinear,
            boundless=True,
            fill_value=0,
        )
        return arr17

    dst_arr = np.zeros((n_read, dst_h, dst_w), dtype=s17.dtypes[0])
    for b in range(n_read):
        reproject(
            source=rasterio.band(s17, b + 1),
            destination=dst_arr[b],
            src_transform=s17.transform,
            src_crs=s17.crs,
            dst_transform=dst_tf,
            dst_crs=dst_crs,
            resampling=Resampling.bilinear,
        )
    return dst_arr


def dedup_geo_polygons(recs, iou_min_thresh=0.35):
    """Spatial STRtree deduplication across macro-chunk overlaps (in world coordinates)."""
    if not recs:
        return []
    recs_sorted = sorted(recs, key=lambda r: -(r.get("score", 1.0) * 100.0 + r["geometry"].area))
    kept = []
    geoms = []
    tree = None
    for rec in recs_sorted:
        g = rec["geometry"]
        if g is None or g.is_empty or not g.is_valid:
            continue
        if not geoms:
            kept.append(rec)
            geoms.append(g)
            tree = STRtree(geoms)
            continue
        is_dup = False
        for idx in tree.query(g):
            other = geoms[int(idx)]
            inter = g.intersection(other).area
            min_a = min(g.area, other.area)
            if min_a > 0 and (inter / min_a) > iou_min_thresh:
                is_dup = True
                break
        if not is_dup:
            kept.append(rec)
            geoms.append(g)
            tree = STRtree(geoms)
    return kept


def export_raster_mask(classified_gdf, roi_win, s26, out_tif_path):
    """
    Writes a georeferenced classified GeoTIFF mask matching T2's exact window & CRS:
      0 = Unchanged Background
      1 = PERSISTENT
      2 = EXPANDED
      3 = DEMOLISHED
      4 = NEW_CONSTRUCTION
    """
    class_map = {"PERSISTENT": 1, "EXPANDED": 2, "DEMOLISHED": 3, "NEW_CONSTRUCTION": 4}
    out_tf = rasterio.windows.transform(roi_win, s26.transform)
    out_h, out_w = int(roi_win.height), int(roi_win.width)

    # Rasterize in priority order so NEW/DEMOLISHED paint cleanly on top
    shapes = []
    for cls_name in ["PERSISTENT", "EXPANDED", "DEMOLISHED", "NEW_CONSTRUCTION"]:
        val = class_map[cls_name]
        sub = classified_gdf[classified_gdf["change_type"] == cls_name]
        for geom in sub.geometry:
            if geom is not None and not geom.is_empty:
                shapes.append((geom, val))

    profile = {
        "driver": "GTiff",
        "height": out_h,
        "width": out_w,
        "count": 1,
        "dtype": "uint8",
        "crs": s26.crs,
        "transform": out_tf,
        "compress": "LZW",
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
        "nodata": 0,
    }
    if out_w * out_h > 50_000_000:
        profile["BIGTIFF"] = "YES"

    with rasterio.open(out_tif_path, "w", **profile) as dst:
        if shapes:
            mask_arr = rasterio.features.rasterize(shapes, out_shape=(out_h, out_w), transform=out_tf, fill=0, dtype=np.uint8)
        else:
            mask_arr = np.zeros((out_h, out_w), dtype=np.uint8)
        dst.write(mask_arr, 1)
        dst.write_colormap(
            1,
            {
                0: (0, 0, 0, 0),
                1: (41, 121, 255, 160),
                2: (255, 145, 0, 210),
                3: (255, 23, 68, 220),
                4: (0, 230, 118, 220),
            },
        )
    print(f"[+] Saved classified GeoTIFF mask: {out_tif_path} ({out_w}x{out_h} px)")


def render_preview(s17, s26, roi_win, t1_band_mode, t2_band_mode, gdf_changes, gdf_17, gdf_26, counts, out_png, elapsed_s):
    """Renders a 5-panel overview preview (auto-downsampled safely even for huge full TIFFs)."""
    roi_h, roi_w = int(roi_win.height), int(roi_win.width)
    max_vis = 1400
    scale = min(1.0, max_vis / max(roi_h, roi_w))
    vh, vw = max(64, int(round(roi_h * scale))), max(64, int(round(roi_w * scale)))
    roi_bounds = rasterio.windows.bounds(roi_win, s26.transform)
    roi_tf = rasterio.windows.transform(roi_win, s26.transform)

    arr26_v = s26.read(list(range(1, min(4, s26.count) + 1)), window=roi_win, out_shape=(min(4, s26.count), vh, vw), resampling=Resampling.bilinear)
    rgb26_v, _ = resolve_rgb_and_ndvi(arr26_v, band_mode=t2_band_mode)
    arr17_v = read_t1_matched_to_t2_grid(s17, roi_bounds, vh, vw, roi_tf, s26.crs)
    rgb17_v, _ = resolve_rgb_and_ndvi(arr17_v, band_mode=t1_band_mode)

    ext = [roi_bounds[0], roi_bounds[2], roi_bounds[1], roi_bounds[3]]
    fig, axes = plt.subplots(1, 5, figsize=(30, 6.5), facecolor="#0d1117", dpi=180)

    def draw_geoms(ax, geoms, color, lw=1.0, alpha=0.32):
        for g in geoms:
            if g is None or g.is_empty:
                continue
            sub_g = g.geoms if isinstance(g, MultiPolygon) else [g]
            for p in sub_g:
                c = np.array(p.exterior.coords)
                ax.fill(c[:, 0], c[:, 1], color=color, alpha=alpha)
                ax.plot(c[:, 0], c[:, 1], color=color, linewidth=lw)

    axes[0].imshow(rgb17_v, extent=ext)
    axes[0].set_title("1. Unseen T1 Imagery", color="white", fontsize=11, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(rgb26_v, extent=ext)
    axes[1].set_title("2. Unseen T2 Imagery", color="white", fontsize=11, fontweight="bold")
    axes[1].axis("off")

    axes[2].imshow(rgb17_v, extent=ext)
    draw_geoms(axes[2], list(gdf_17.geometry) if len(gdf_17) else [], "#FF9100", lw=1.0, alpha=0.30)
    axes[2].set_xlim(ext[0], ext[1]); axes[2].set_ylim(ext[2], ext[3])
    axes[2].set_title(f"3. T1 Crisp Buildings ({len(gdf_17):,})", color="#FFB300", fontsize=11, fontweight="bold")
    axes[2].axis("off")

    axes[3].imshow(rgb26_v, extent=ext)
    draw_geoms(axes[3], list(gdf_26.geometry) if len(gdf_26) else [], "#00E5FF", lw=1.0, alpha=0.30)
    axes[3].set_xlim(ext[0], ext[1]); axes[3].set_ylim(ext[2], ext[3])
    axes[3].set_title(f"4. T2 Crisp Buildings ({len(gdf_26):,})", color="#00E5FF", fontsize=11, fontweight="bold")
    axes[3].axis("off")

    axes[4].imshow(rgb26_v, extent=ext)
    for ctype, col, lw, alp in [
        ("PERSISTENT", "#2979FF", 0.8, 0.22),
        ("EXPANDED", "#FF9100", 1.2, 0.45),
        ("DEMOLISHED", "#FF1744", 1.3, 0.48),
        ("NEW_CONSTRUCTION", "#00E676", 1.3, 0.48),
    ]:
        sub = gdf_changes[gdf_changes["change_type"] == ctype] if len(gdf_changes) else []
        if len(sub):
            draw_geoms(axes[4], list(sub.geometry), col, lw=lw, alpha=alp)
    axes[4].set_xlim(ext[0], ext[1]); axes[4].set_ylim(ext[2], ext[3])
    axes[4].legend(
        handles=[
            patches.Patch(facecolor="#00E676", label=f"New (+{counts['NEW_CONSTRUCTION']:,})"),
            patches.Patch(facecolor="#FF1744", label=f"Demolished (-{counts['DEMOLISHED']:,})"),
            patches.Patch(facecolor="#FF9100", label=f"Expanded ({counts['EXPANDED']:,})"),
            patches.Patch(facecolor="#2979FF", label=f"Persistent ({counts['PERSISTENT']:,})"),
        ],
        loc="lower right", facecolor="#161b22", labelcolor="white", fontsize=9,
    )
    axes[4].set_title(f"5. Change Detection Masks ({elapsed_s:.1f}s)", color="#00E676", fontsize=11, fontweight="bold")
    axes[4].axis("off")

    plt.tight_layout()
    plt.savefig(out_png, dpi=180, bbox_inches="tight", facecolor="#0d1117")
    plt.close()
    print(f"[+] Saved visual preview: {out_png}")


def detect_change(t1_path, t2_path, out_dir, aoi_bounds=None, *,
                  device=None, backend="sam3", conf=None, lean_tol_m=None,
                  chunk_px=None, chunk_overlap=None, tile_size=None,
                  tile_overlap=None, t1_bands="auto", t2_bands="auto",
                  gpkg_t2=None, preview=True, progress=None, cancelled=None,
                  clip_geom=None, shift_m=None, post_filter=None):
    """Run the two-epoch change pass and write the suite's five deliverables.

    `aoi_bounds` is (minx, miny, maxx, maxy) in T2's CRS; without it the whole
    overlap of the two rasters is processed, which is the suite's --mode full.

    `clip_geom` trims the result to a polygon in that same CRS. Inference
    still runs on the bounding box - a building needs its whole roof in the
    tile to be found at all - but nothing outside the drawn shape is
    reported, so the counts match the area the operator actually asked about.

    `post_filter` is called once with the classified GeoDataFrame and must
    return one; whatever it returns is what gets counted, vectorised, burnt
    into the raster mask and drawn in the preview. It exists so a caller can
    reject detections using evidence this pass does not have - elevation,
    most usefully - WITHOUT editing the pass itself. Everything above this
    hook is the suite's own method, verified against it, and must stay that
    way; everything a caller wants to add goes through here, where it can be
    counted and reported separately. Exceptions from it are swallowed: a
    filter that fails leaves the unfiltered result, which is the old
    behaviour, rather than losing the run.

    Returns the GeoDataFrames and counts so the caller can also publish the
    result in whatever shape it needs, without re-reading what was just
    written.
    """
    conf = A.CONF if conf is None else conf
    lean_tol_m = A.LEAN_TOL_M if lean_tol_m is None else lean_tol_m
    chunk_px = A.CHUNK_PX if chunk_px is None else chunk_px
    chunk_overlap = A.CHUNK_OVERLAP if chunk_overlap is None else chunk_overlap
    tile_size = A.TILE_SIZE if tile_size is None else tile_size
    tile_overlap = A.TILE_OVERLAP if tile_overlap is None else tile_overlap
    device = device or A.DEVICE
    os.makedirs(str(out_dir), exist_ok=True)
    out_dir = str(out_dir)
    t_start = time.time()
    say = (lambda p: progress(p)) if progress else (lambda p: None)
    stop = cancelled or (lambda: False)

    with rasterio.open(t1_path) as s17, rasterio.open(t2_path) as s26:
        if s26.crs is None:
            raise ValueError("the later epoch must be a georeferenced GeoTIFF")
        crs = s26.crs
        px_m = float(abs(s26.transform.a))

        if s17.crs and s17.crs != crs:
            b17_in_26 = transform_bounds(s17.crs, crs, *s17.bounds)
        else:
            b17_in_26 = tuple(s17.bounds)
        inter_box = box(*b17_in_26).intersection(box(*s26.bounds))
        if inter_box.is_empty or inter_box.area <= 0:
            raise ValueError("the two epochs do not overlap")

        if aoi_bounds is not None:
            rb = box(*aoi_bounds).intersection(inter_box)
            if rb.is_empty:
                raise ValueError("the area drawn lies outside the overlap of the two epochs")
            roi_win = rasterio.windows.from_bounds(
                *rb.bounds, transform=s26.transform).round_offsets().round_lengths()
        else:
            roi_win = rasterio.windows.from_bounds(
                *inter_box.bounds, transform=s26.transform).round_offsets().round_lengths()

        roi_w, roi_h = int(roi_win.width), int(roi_win.height)
        if roi_w < 64 or roi_h < 64:
            raise ValueError("that area is smaller than one inference tile - draw a larger one")
        print(f"[bldgchange] ROI {roi_w}x{roi_h} px "
              f"({roi_w * px_m / 1000:.2f} x {roi_h * px_m / 1000:.2f} km @ {px_m:.2f} m/px)",
              flush=True)

        hisup_model, seg_engine = A.load_models(backend=backend, device=device)
        if backend == "sam3":
            seg_engine.confidence_threshold = conf

        step = max(128, chunk_px - chunk_overlap)
        r0_off, c0_off = int(roi_win.row_off), int(roi_win.col_off)
        c_starts = [0] if roi_w <= chunk_px else list(range(0, roi_w - chunk_px + 1, step))
        if roi_w > chunk_px and c_starts[-1] + chunk_px < roi_w:
            c_starts.append(roi_w - chunk_px)
        r_starts = [0] if roi_h <= chunk_px else list(range(0, roi_h - chunk_px + 1, step))
        if roi_h > chunk_px and r_starts[-1] + chunk_px < roi_h:
            r_starts.append(roi_h - chunk_px)
        chunks = [(rr, cc, min(chunk_px, roi_h - rr), min(chunk_px, roi_w - cc))
                  for rr in r_starts for cc in c_starts]
        print(f"[bldgchange] {len(chunks)} macro-chunk(s) on {device}", flush=True)

        all_17_geo, all_26_geo = [], []
        g26_gdf = gpd.read_file(gpkg_t2, layer="building") if gpkg_t2 and os.path.exists(gpkg_t2) else None
        g26_rev = gpd.read_file(gpkg_t2, layer="review_markers") if gpkg_t2 and os.path.exists(gpkg_t2) else None
        shift_dx_list, shift_dy_list = [], []

        for idx, (rr, cc, ch, cw) in enumerate(chunks, 1):
            if stop():
                return None
            # Progress inside the chunk, not only at the end of it. There was
            # one say() at the bottom of this loop, which is fine for a wide
            # AOI and useless for a narrow one: anything under chunk_px is a
            # single macro-chunk, so progress sat at the opening 0.04 marker
            # for the whole run and then jumped to 0.88. The map's estimate is
            # elapsed/progress, so a job that really took 135 s advertised
            # "~41m left" from start to finish. The two extract_epoch_buildings
            # passes are nearly all of the cost, so report between them.
            p_base = 0.08 + 0.80 * (idx - 1) / len(chunks)
            p_slice = 0.80 / len(chunks)
            c_win = rasterio.windows.Window(c0_off + cc, r0_off + rr, cw, ch)
            c_tf = rasterio.windows.transform(c_win, s26.transform)
            c_bounds = rasterio.windows.bounds(c_win, s26.transform)

            arr26 = s26.read(list(range(1, min(4, s26.count) + 1)), window=c_win)
            if (arr26[0] > 0).mean() < 0.03:
                continue
            rgb26, _ = resolve_rgb_and_ndvi(arr26, band_mode=t2_bands)
            arr17 = read_t1_matched_to_t2_grid(s17, c_bounds, ch, cw, c_tf, crs)
            if (arr17[0] > 0).mean() < 0.03:
                continue
            rgb17_nat, _ = resolve_rgb_and_ndvi(arr17, band_mode=t1_bands)
            rgb17_cl = A.preprocess_2017_rgb(np.transpose(rgb17_nat, (2, 0, 1)), apply_clahe=True)

            max_shift_px = int(round(15.0 / px_m))
            if shift_m is not None:
                # An explicit co-registration, in metres, instead of a measured
                # one. Off by default - this does not change how a run behaves
                # unless it is asked for.
                #
                # It is here because the measured one is not determined to
                # better than about two pixels. On the suite's own sample chip
                # the correlation along dx is flat across the top: 0.20753 at
                # the 5 px the suite's verified run picked, 0.20960 at the 7 px
                # picked here - a 0.26 % difference over a 4 px plateau, so
                # which pixel wins is decided by library versions, not by the
                # imagery. 2 px is 0.6 m, and at 30 cm in hazy 2017 imagery
                # that moves about 4 % of the roofs in or out of detection.
                # Given a published run to reproduce, pinning its shift is the
                # only way to reproduce it exactly.
                dx_px = float(shift_m[0]) / px_m
                dy_px = float(shift_m[1]) / px_m
                shift_dx_list.append(dx_px * px_m)
                shift_dy_list.append(dy_px * px_m)
                print("[bldgchange] shift pinned to (%+.2fm, %+.2fm)"
                      % (dx_px * px_m, dy_px * px_m), flush=True)
            else:
                dy_px, dx_px, ncc = A.estimate_bounded_shift(
                    rgb17_cl, rgb26, max_shift_px=max_shift_px, px_size_m=px_m)
                if ncc < 0.16 or np.hypot(dx_px * px_m, dy_px * px_m) > 6.0:
                    if shift_dx_list:
                        dx_px = float(np.median(shift_dx_list) / px_m)
                        dy_px = float(np.median(shift_dy_list) / px_m)
                    else:
                        dx_px, dy_px = 0.0, 0.0
                else:
                    shift_dx_list.append(dx_px * px_m)
                    shift_dy_list.append(dy_px * px_m)
            rgb17_al = A.align_image_by_shift(rgb17_nat, dy_px, dx_px)

            p17_px = A.extract_epoch_buildings(
                rgb17_al, hisup_model, seg_engine, backend=backend, device=device,
                tile_size=tile_size, overlap=tile_overlap, min_area_px=A.MIN_AREA_PX,
                on_tile=lambda d, n: say(p_base + 0.5 * p_slice * d / max(1, n)),
                px_size_m=px_m, post_filter=True)
            for p in p17_px:
                # Pixel centres, as the V3 package writes map coordinates.
                gp = Polygon([c_tf * (pt[0] + 0.5, pt[1] + 0.5) for pt in p.exterior.coords])
                if gp.is_valid and gp.area >= 4.0:
                    all_17_geo.append({"geometry": gp, "score": 1.0, "source": f"ai_{backend}_t1"})

            # Half the chunk's budget: T2 is the same model over the same
            # pixel count, so from here the estimate has real data behind it.
            say(p_base + 0.5 * p_slice)
            chunk_box = box(*c_bounds)
            recs26_chunk = []
            need_ai26 = True
            if g26_gdf is not None:
                sub_g = g26_gdf[g26_gdf.intersects(chunk_box)]
                for _, row in sub_g.iterrows():
                    gm = row.geometry
                    if gm is not None and not gm.is_empty:
                        org = row["origin"] if "origin" in row and isinstance(row["origin"], str) else "gpkg"
                        recs26_chunk.append({"geometry": gm, "score": 2.0, "source": f"gpkg:{org}"})
                has_rev = len(g26_rev[g26_rev.intersects(chunk_box)]) > 0 if g26_rev is not None else False
                if len(recs26_chunk) > 0 and not has_rev:
                    need_ai26 = False
            if need_ai26:
                p26_px = A.extract_epoch_buildings(
                    rgb26, hisup_model, seg_engine, backend=backend, device=device,
                    tile_size=tile_size, overlap=tile_overlap, min_area_px=A.MIN_AREA_PX,
                    on_tile=lambda d, n: say(p_base + p_slice * (0.5 + 0.5 * d / max(1, n))),
                    px_size_m=px_m, post_filter=True)
                for p in p26_px:
                    gp = Polygon([c_tf * (pt[0] + 0.5, pt[1] + 0.5) for pt in p.exterior.coords])
                    if gp.is_valid and gp.area >= 4.0:
                        recs26_chunk.append({"geometry": gp, "score": 1.0, "source": f"ai_{backend}_t2"})

            all_26_geo.extend(recs26_chunk)
            print(f"[bldgchange]   chunk {idx}/{len(chunks)}: T1={len(p17_px)} "
                  f"T2={len(recs26_chunk)} shift=({dx_px * px_m:+.2f}m, {dy_px * px_m:+.2f}m)",
                  flush=True)
            say(0.08 + 0.80 * idx / max(1, len(chunks)))

        dedup_17 = dedup_geo_polygons(all_17_geo, iou_min_thresh=0.35)
        dedup_26 = dedup_geo_polygons(all_26_geo, iou_min_thresh=0.35)
        print(f"[bldgchange] seam-merged -> T1 {len(dedup_17):,} | T2 {len(dedup_26):,}", flush=True)

        geoms_17 = [r["geometry"] for r in dedup_17]
        geoms_26 = [r["geometry"] for r in dedup_26]
        bufs_17 = [g.buffer(lean_tol_m) for g in geoms_17]
        bufs_26 = [g.buffer(lean_tol_m) for g in geoms_26]
        tree_17 = STRtree(bufs_17) if bufs_17 else None
        tree_26 = STRtree(bufs_26) if bufs_26 else None

        mean_dx = float(np.mean(shift_dx_list)) if shift_dx_list else 0.0
        mean_dy = float(np.mean(shift_dy_list)) if shift_dy_list else 0.0

        has_nir_26 = s26.count >= 4 and t2_bands in ("auto", "bgrn", "rgbn")

        def sample_ndvi_world(geom):
            if not has_nir_26:
                return None
            try:
                w = rasterio.windows.from_bounds(
                    *geom.bounds, transform=s26.transform).round_offsets().round_lengths()
                if w.width < 1 or w.height < 1:
                    return None
                a = s26.read([1, 2, 3, 4], window=w)
                _, ndvi = resolve_rgb_and_ndvi(a, band_mode=t2_bands)
                if ndvi is None:
                    return None
                sub_tf = rasterio.windows.transform(w, s26.transform)
                m = rasterio.features.rasterize([(geom, 1)], out_shape=(int(w.height), int(w.width)),
                                                transform=sub_tf, fill=0, dtype=np.uint8)
                vals = ndvi[m == 1]
                return round(float(np.mean(vals)), 3) if len(vals) else None
            except Exception:
                return None

        change_rows = []
        for rec in dedup_26:
            g26 = rec["geometry"]
            best_ov, m17_area = 0.0, 0.0
            if tree_17 is not None:
                for i in tree_17.query(g26):
                    i = int(i)
                    ov_raw = g26.intersection(geoms_17[i]).area / (g26.area + 1e-6)
                    ov_buf = g26.intersection(bufs_17[i]).area / (g26.area + 1e-6)
                    sc = max(ov_raw, 0.75 * ov_buf)
                    if sc > best_ov:
                        best_ov = sc
                        m17_area = geoms_17[i].area
            if best_ov < 0.18:
                ctype = "NEW_CONSTRUCTION"
            elif g26.area > 1.35 * max(m17_area, 1.0) and (g26.area - m17_area) > 15.0:
                ctype = "EXPANDED"
            else:
                ctype = "PERSISTENT"
            change_rows.append({
                "change_type": ctype, "epoch": "T2", "source": rec["source"],
                "area_sqm": round(g26.area, 2), "match_score": round(best_ov, 3),
                "ndvi_t2": sample_ndvi_world(g26),
                "shift_dx_m": round(mean_dx, 2), "shift_dy_m": round(mean_dy, 2),
                "geometry": g26,
            })

        for g17 in geoms_17:
            if g17.area < 20.0:
                continue
            best_ov = 0.0
            if tree_26 is not None:
                for i in tree_26.query(g17):
                    i = int(i)
                    ov_raw = g17.intersection(geoms_26[i]).area / (g17.area + 1e-6)
                    ov_buf = g17.intersection(bufs_26[i]).area / (g17.area + 1e-6)
                    best_ov = max(best_ov, ov_raw, 0.75 * ov_buf)
            if best_ov < 0.18:
                change_rows.append({
                    "change_type": "DEMOLISHED", "epoch": "T1", "source": f"ai_{backend}_t1",
                    "area_sqm": round(g17.area, 2), "match_score": round(best_ov, 3),
                    "ndvi_t2": sample_ndvi_world(g17),
                    "shift_dx_m": round(mean_dx, 2), "shift_dy_m": round(mean_dy, 2),
                    "geometry": g17,
                })

        gdf_changes = gpd.GeoDataFrame(change_rows, crs=crs)
        gdf_17 = gpd.GeoDataFrame(dedup_17, crs=crs) if dedup_17 else gpd.GeoDataFrame(columns=["geometry"], crs=crs)
        gdf_26 = gpd.GeoDataFrame(dedup_26, crs=crs) if dedup_26 else gpd.GeoDataFrame(columns=["geometry"], crs=crs)

        if clip_geom is not None:
            def _clip(g):
                if not len(g):
                    return g
                out = g.copy()
                out["geometry"] = out.geometry.intersection(clip_geom)
                out = out[~out.geometry.is_empty & out.geometry.notna()]
                # An intersection can split one roof into two slivers at the
                # boundary; keep them as parts of one row rather than
                # exploding, so a count stays a count of buildings.
                out = out.reset_index(drop=True)
                # The stored area has to be the area being reported. Left as
                # the pre-clip figure, a roof half outside the boundary would
                # contribute its whole footprint to the totals.
                if "area_sqm" in out.columns and len(out):
                    out["area_sqm"] = out.geometry.area.round(2)
                return out
            gdf_changes, gdf_17, gdf_26 = _clip(gdf_changes), _clip(gdf_17), _clip(gdf_26)

        # Everything below - counts, GeoPackage, GeoJSON, raster mask and
        # preview - is produced from gdf_changes, so a caller's filter has to
        # run here to reach all five. Filtering only the vector output would
        # leave the map overlay showing the rejected polygons, which is where
        # most people look first.
        n_before = len(gdf_changes)
        if post_filter is not None and n_before:
            try:
                filtered = post_filter(gdf_changes)
                if filtered is not None:
                    gdf_changes = filtered.reset_index(drop=True)
                    print("[bldgchange] post-filter kept %d of %d change polygons"
                          % (len(gdf_changes), n_before), flush=True)
            except Exception as e:
                print("[bldgchange] post-filter failed, keeping everything: "
                      "%s: %s" % (type(e).__name__, e), flush=True)
        say(0.90)

        gpkg_out = os.path.join(out_dir, "change_detection_masks.gpkg")
        geojson_out = os.path.join(out_dir, "change_detection_masks.geojson")
        tif_mask_out = os.path.join(out_dir, "change_mask_raster.tif")
        t1_out = os.path.join(out_dir, "t1_buildings.gpkg")
        t2_out = os.path.join(out_dir, "t2_buildings.gpkg")
        png_out = os.path.join(out_dir, "change_detection_preview.png")

        if len(gdf_changes):
            gdf_changes.to_file(gpkg_out, driver="GPKG")
            gdf_changes.to_crs(4326).to_file(geojson_out, driver="GeoJSON")
        if len(gdf_17):
            gdf_17.to_file(t1_out, driver="GPKG")
        if len(gdf_26):
            gdf_26.to_file(t2_out, driver="GPKG")

        export_raster_mask(gdf_changes, roi_win, s26, tif_mask_out)
        # The same raster under the name every other task uses, so the tile
        # server, the legend and the QGIS download need no special case.
        export_raster_mask(gdf_changes, roi_win, s26, os.path.join(out_dir, "classes.tif"))

        counts = {k: int((gdf_changes["change_type"] == k).sum()) if len(gdf_changes) else 0
                  for k in ("NEW_CONSTRUCTION", "DEMOLISHED", "EXPANDED", "PERSISTENT")}
        elapsed_s = time.time() - t_start
        if preview:
            try:
                render_preview(s17, s26, roi_win, t1_bands, t2_bands, gdf_changes,
                               gdf_17, gdf_26, counts, png_out, elapsed_s)
            except Exception as e:
                # A missing contact sheet is not a reason to lose the run.
                print(f"[bldgchange] preview skipped: {type(e).__name__}: {e}", flush=True)

        print(f"[bldgchange] done in {elapsed_s:.1f}s - NEW={counts['NEW_CONSTRUCTION']} "
              f"DEMOLISHED={counts['DEMOLISHED']} EXPANDED={counts['EXPANDED']} "
              f"PERSISTENT={counts['PERSISTENT']}", flush=True)

        return {
            "changes": gdf_changes, "t1": gdf_17, "t2": gdf_26, "counts": counts,
            "crs": crs, "px_m": px_m, "roi_px": [roi_w, roi_h], "chunks": len(chunks),
            "shift_dx_m": round(mean_dx, 2), "shift_dy_m": round(mean_dy, 2),
            "elapsed_s": round(elapsed_s, 1), "has_nir_t2": bool(has_nir_26),
            "files": {"gpkg": gpkg_out, "geojson": geojson_out, "raster": tif_mask_out,
                      "t1": t1_out, "t2": t2_out, "preview": png_out},
        }
