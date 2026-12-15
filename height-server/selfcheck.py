"""Verify the elevation data before the server is trusted with it.

A height server that starts cleanly and then returns None for every building
is worse than one that refuses to start, because the failure reaches the other
machine as missing data rather than as an error. So the checks that can only
be done against the real rasters are done here, once, at startup:

  - every configured epoch's rasters exist and are readable
  - every clip is georeferenced, and in a projected CRS where metres are metres
  - for a DSM/DTM epoch, the two actually overlap and agree on elevation
  - for an nDSM epoch, the surface is plausibly normalised - heights above
    ground, not metres above sea level, which is the mistake that turns every
    building in Ongole into a 20-storey tower
  - a real polygon over a real clip produces a plausible height

Run:  python selfcheck.py            (start.bat runs it for you)

An epoch that fails is reported and does not stop the others: the server can
usefully serve two surveys while the third is being fixed. Only a run where
NOTHING is measurable is a failure.
"""
import sys
import traceback
from pathlib import Path

# So `python selfcheck.py` works from any directory, and under `python -I`,
# which drops the script's own folder from the import path.
sys.path.insert(0, str(Path(__file__).resolve().parent))

FAIL = []
WARN = []


def ok(msg):
    print(f"  [ok]   {msg}")


def bad(msg):
    print(f"  [FAIL] {msg}")
    FAIL.append(msg)


def warn(msg):
    print(f"  [warn] {msg}")
    WARN.append(msg)


def check_paths(config):
    """Every path every epoch names. -> number of epochs with all paths present."""
    good = 0
    for key, e in sorted(config.EPOCHS.items()):
        missing = []
        for slot in ("dsm", "dtm"):
            p = e.get(slot)
            if p is None:
                continue
            if not Path(p).exists():
                missing.append(f"{slot}={p}")
        if missing:
            bad(f"{key}: not found - " + "; ".join(missing))
        else:
            label = "nDSM" if e["kind"] == "ndsm" else "DSM+DTM"
            ok(f"{key}: {label} present ({e.get('label') or key})")
            good += 1
    return good


def check_projection(key, ix):
    import pyproj
    for kind, tiles in (("DSM", ix.dsm), ("DTM", ix.dtm)):
        for t in tiles[:50]:
            crs = pyproj.CRS.from_user_input(t["crs"])
            if crs.is_geographic:
                bad(f"{key}: {kind} {t['name']} is in degrees ({t['crs']}); "
                    "heights and areas need a projected CRS such as EPSG:32644")
                return
    if ix.dsm:
        ok(f"{key}: projected - {', '.join(sorted({x['crs'] for x in ix.dsm})[:3])}")


# Storey steps to test a surface against when asking whether part of it was
# synthesised rather than measured. 3.4 m is what the Ongole layers used; the
# others are the usual floor heights, so a layer built elsewhere is caught too.
STOREY_STEPS = (3.4, 3.0, 2.8)

# Share of non-zero pixels landing exactly on a storey grid that marks a layer
# as blended. A genuinely measured surface hits a grid only by coincidence and
# scores low single digits; the 2026 Ongole nDSM scores 20.8%.
MIXED_QUANT_SHARE = 0.10


def check_ndsm_normalised(key, ix, np):
    """An nDSM holds height above ground. Catch one that holds elevation.

    This is the single most damaging way to misconfigure an epoch, and it is
    silent: an absolute DSM fed in as an nDSM makes every building as tall as
    the town's elevation above sea level - 25 m in Ongole - so the server
    answers every query with a confident, plausible-looking, wrong number.
    The signature is unmistakable though: a normalised surface is mostly zero,
    because most ground is ground.
    """
    import rasterio

    t = ix.dsm[0]
    ds = ix.open(t["path"])
    # A scattered grid of windows, not one patch and not the whole raster.
    #
    # One patch is wrong: a 600 m square over the middle of Ongole is more
    # than half roof, so its median is 5 m on a perfectly good nDSM, and
    # sampling the centre reported a correct surface as broken. The whole
    # raster is right but slow - these are 2.6 gigapixel surfaces with no
    # overviews, so a decimated read still decompresses every pixel and the
    # check alone took minutes. Twenty-five windows spread over the scene
    # read 1.6 megapixels, touch every part of the city, and finish at once.
    n, side = 7, 256
    blocks = []
    for i in range(n):
        for j in range(n):
            col = int((i + 0.5) * ds.width / n) - side // 2
            row = int((j + 0.5) * ds.height / n) - side // 2
            col = max(0, min(ds.width - side, col))
            row = max(0, min(ds.height - side, row))
            try:
                blocks.append(ds.read(
                    1, window=rasterio.windows.Window(col, row, side, side)))
            except Exception:
                continue
    if not blocks:
        warn(f"{key}: could not read the surface to check normalisation")
        return
    a = np.concatenate([b.ravel() for b in blocks]).astype("float32")
    if ds.nodata is not None:
        a[np.isclose(a, float(ds.nodata))] = np.nan
    a[a < -1000] = np.nan
    f = a[np.isfinite(a)]
    if f.size < 1000:
        warn(f"{key}: too little valid data to check normalisation")
        return
    p10, p50, p98 = np.percentile(f, [10, 50, 98])
    print(f"         {key}: {len(blocks)} windows across the scene - p10={p10:.2f} "
          f"median={p50:.2f} p98={p98:.2f} m")
    if p10 < -2.0:
        bad(f"{key}: the surface reads {p10:.1f} m at the 10th percentile. An "
            "nDSM cannot be meaningfully below ground - this looks like a "
            "difference taken the wrong way round.")
    elif p10 > 3.0:
        bad(f"{key}: even the 10th percentile stands {p10:.1f} m up. A "
            "normalised surface is mostly zero because most ground is "
            "ground - this looks like absolute elevation entered as an "
            "nDSM. Set kind to dsm_dtm and give it a DTM, or normalise it "
            "first.")
    elif p98 < 1.0:
        warn(f"{key}: nothing stands above 1 m anywhere; either this is open "
             "ground, or the surface is flat everywhere")
    else:
        ok(f"{key}: normalised - ground at {p50:.2f} m, roofs to {p98:.1f} m")

    # Is it a MEASURED surface, or a floor count multiplied out? The 2017
    # Ongole layer holds twelve distinct values across 2.6 gigapixels - 0 and
    # multiples of 3.4 m - because it was synthesised from storey counts, not
    # derived from stereo. Heights from it are real information, but they are
    # a floor count in metres' clothing, and a delta against a measured
    # surface is then partly a difference of construction. Nobody can know
    # that from the file name, so it is said here, every start-up.
    # Judge by the STEP, not by how many values turn up. A count is a
    # property of the sample - 25 windows over a city that is mostly empty
    # ground hold few non-zero values whatever the surface is like, and
    # counting them called a perfectly continuous 9,000-value surface
    # quantised. The step between adjacent values is a property of the data:
    # a measured surface steps by millimetres, a synthesised one by a storey.
    nz = np.unique(f[f > 0.01])
    if nz.size >= 4:
        gap = float(np.median(np.diff(nz)))
        if gap >= 0.4:
            warn(f"{key}: the surface only ever takes values about {gap:.2f} m "
                 f"apart ({nz.size} distinct non-zero values sampled). This is "
                 "a quantised layer - most likely a storey count multiplied "
                 "out - not a measured surface. Heights from it are as precise "
                 "as that step and no more, and a change measured against a "
                 "continuous surface partly reflects the difference between "
                 "the two constructions.")
        else:
            # Continuous BY THE GAP is not the same as continuous throughout.
            #
            # The gap test asks how finely the distinct values are spaced, and
            # a layer that is mostly real stereo passes it easily - the 2026
            # Ongole nDSM steps by 3 cm and reports 9,000 distinct values. It
            # still turned out to carry the 2017 layer's synthesised storey
            # heights across about a fifth of its built-up pixels, and the gap
            # test cannot see that: a few thousand continuous values sit
            # between the quantised ones and keep the median gap tiny.
            #
            # That blind spot had a real cost. A roof whose pixels are mostly
            # on the storey grid reports the identical multiple on both dates,
            # so differencing the two surfaces tied 73 of 131 unchanged
            # buildings at exactly 0.00 m - which collapsed the calibration's
            # noise floor to zero and made a degenerate pair look immaculate.
            #
            # So ask the other question too: what SHARE OF PIXELS lands
            # exactly on a storey grid. A measured surface scores a few
            # percent by chance; a blended one scores far more.
            share = None
            for step in (STOREY_STEPS or ()):
                k = np.abs(f / step - np.round(f / step)) < 1e-4
                hit = float(np.count_nonzero(k & (f > 0.01))
                            / max(int(np.count_nonzero(f > 0.01)), 1))
                if share is None or hit > share[1]:
                    share = (step, hit)
            if share and share[1] >= MIXED_QUANT_SHARE:
                warn(f"{key}: continuous by step ({gap * 100:.1f} cm), but "
                     f"{share[1] * 100:.0f}% of its non-zero pixels sit exactly "
                     f"on a {share[0]:.1f} m grid. This layer is a BLEND of "
                     "measured stereo and synthesised storey heights. Where the "
                     "synthesised part covers a roof, that roof reports the same "
                     "value on every date built the same way, so a height change "
                     "against another such layer ties at exactly zero and the "
                     "unchanged population can no longer measure the noise.")
            else:
                ok(f"{key}: continuous - values step by about {gap * 100:.1f} cm"
                   + (f", {share[1] * 100:.0f}% on the {share[0]:.1f} m grid"
                      if share else ""))
    else:
        warn(f"{key}: too few non-zero readings in the sample to say whether "
             "the surface is measured or quantised")


def check_agreement(key, ix, np):
    """DSM must not sit below DTM. Catches the two folders being swapped."""
    from shapely.geometry import box

    from app.heights import _read_aligned, _read_window, _to_crs
    t = ix.dsm[0]
    ds = ix.open(t["path"])
    cx = (ds.bounds.left + ds.bounds.right) / 2
    cy = (ds.bounds.bottom + ds.bounds.top) / 2
    side = 60.0
    b = (cx - side, cy - side, cx + side, cy + side)
    dsm, tr = _read_window(ds, b)
    if dsm is None or not np.any(np.isfinite(dsm)):
        warn(f"{key}: centre of the first DSM clip is empty; cannot compare")
        return
    wgs = _to_crs(box(*b), "EPSG:4326", src_crs=ds.crs)
    dts = ix.covering(wgs, "DTM")
    if not dts:
        warn(f"{key}: no DTM clip over the centre of the first DSM clip")
        return
    dtm = _read_aligned(ix.open(dts[0]["path"]), dsm.shape, tr, ds.crs, b)
    if dtm is None:
        warn(f"{key}: DTM read returned nothing over that patch")
        return
    d = dsm - dtm
    d = d[np.isfinite(d)]
    lo, med, hi = np.nanpercentile(d, [2, 50, 98])
    print(f"         {key}: DSM-DTM over a 120 m patch: "
          f"p2={lo:.2f} median={med:.2f} p98={hi:.2f} m")
    # The low tail, not the median: over mostly-bare ground the median is 0
    # whichever way round the folders are, but a surface model can never sit
    # below the terrain model, so a negative p2 is decisive.
    if lo < -1.5:
        bad(f"{key}: the DSM reads {lo:.1f} m BELOW the DTM at the 2nd "
            "percentile, which is impossible. The two folders are almost "
            "certainly swapped - pass them the other way round.")
    elif hi < 1.0:
        warn(f"{key}: no relief anywhere in the patch; either it is bare "
             "ground, or DSM and DTM are the same data")
    else:
        ok(f"{key}: DSM stands {hi:.1f} m above DTM at the 98th percentile - "
           "consistent with buildings")


def check_measurement(key, ix, config):
    """A grid of squares over real ground, measured the way a request is."""
    from shapely.geometry import box

    from app.heights import _to_crs, measure_one
    t = ix.dsm[0]
    ds = ix.open(t["path"])
    cx = (ds.bounds.left + ds.bounds.right) / 2
    cy = (ds.bounds.bottom + ds.bounds.top) / 2
    hits = 0
    for dx in range(-150, 151, 50):
        for dy in range(-150, 151, 50):
            sq = box(cx + dx - 6, cy + dy - 6, cx + dx + 6, cy + dy + 6)
            r = measure_one(_to_crs(sq, "EPSG:4326", src_crs=ds.crs), epoch=key)
            if r["height_m"] is not None and r["height_m"] >= config.MIN_HEIGHT:
                hits += 1
                if hits == 1:
                    print(f"         {key} sample: height={r['height_m']} m, "
                          f"{r['floor_label']}, ground={r['ground_elev_m']}, "
                          f"source={r['height_source']}, px={r['n_pixels']}")
    if hits:
        ok(f"{key}: {hits} of 49 test squares returned a building-like height")
    else:
        warn(f"{key}: no test square came back above the minimum height. That "
             "is normal over open ground, but if the clip is built-up, check "
             "HS_MIN_HEIGHT and that the surface is in metres")
    return hits


def main():
    print("\n=== Building Height Server self-check ===\n")

    print("dependencies")
    try:
        import numpy, rasterio, shapely, pyproj, scipy, skimage, fastapi  # noqa: F401
        ok(f"rasterio {rasterio.__version__}, shapely {shapely.__version__}, "
           f"numpy {numpy.__version__}")
    except Exception as e:
        bad(f"a dependency is missing: {e}")
        print("\n  Install them with:  .venv\\Scripts\\python -m pip install -r requirements.txt")
        return 1

    import numpy as np

    from app import config
    from app.tiles import INDEXES, build_all

    print("\nepochs")
    if config.EPOCH_PROBLEMS:
        for p in config.EPOCH_PROBLEMS:
            warn(p)
    ok(f"{len(config.EPOCHS)} configured: {', '.join(sorted(config.EPOCHS))}"
       f"   (default: {config.DEFAULT_EPOCH})")
    if config.EPOCHS_PATH.exists():
        ok(f"read from {config.EPOCHS_PATH}")
    else:
        print(f"         no {config.EPOCHS_PATH.name}; using the single "
              "HS_DSM_DIR/HS_DTM_DIR epoch")

    print("\ndata on disk")
    if not check_paths(config):
        print("\n  Every epoch is missing its data. Fix the paths in "
              f"{config.EPOCHS_PATH.name},")
        print("  or for a single-epoch run pass the folders directly:")
        print('      start.bat "C:\\path\\to\\DSM Data" "C:\\path\\to\\DTM Data"')
        return 1

    print("\nindexing clips")
    all_s = build_all(force=True)
    usable = []
    for key, s in sorted(all_s.items()):
        for e in s["errors"]:
            warn(f"{key}: {e}")
        n = s["dsm"].get("count", 0)
        if not n:
            bad(f"{key}: no readable rasters - nothing can be measured against it")
            continue
        g = s["dsm"]["gsd_m"]
        extra = ""
        if s["kind"] == "dsm_dtm":
            nd = s["dtm"].get("count", 0)
            extra = f", {nd} DTM clips" if nd else ", NO DTM (ground from a ring)"
            if not nd:
                warn(f"{key}: no DTM clips; ground will be estimated from the "
                     "DSM around each building, which is less accurate in "
                     "dense low-rise")
        ok(f"{key}: {n} raster(s), {s['dsm']['megapixels']} MP, "
           f"GSD {g['min']}-{g['max']} m{extra}")
        usable.append(key)
    if not usable:
        return 1

    print("\nprojections")
    for key in usable:
        check_projection(key, INDEXES[key])

    print("\ncoverage")
    for key in usable:
        s = all_s[key]
        if s["kind"] == "dsm_dtm" and s["dtm"].get("count"):
            cov = s["dtm_covers_pct_of_dsm"]
            if cov is None:
                pass
            elif cov >= 80:
                ok(f"{key}: DTM covers {cov}% of the DSM area")
            elif cov > 0:
                warn(f"{key}: DTM covers only {cov}% of the DSM area; buildings "
                     "outside it fall back to the ring estimate")
            else:
                bad(f"{key}: DSM and DTM do not overlap at all - check that "
                    "both hold the same survey area, and that neither is "
                    "mis-georeferenced")
        if s["bounds_wgs84"]:
            w, so, e, n = s["bounds_wgs84"]
            ok(f"{key}: covers {w:.5f},{so:.5f} to {e:.5f},{n:.5f} (lon/lat)")

    print("\nsurface sanity")
    for key in usable:
        ix = INDEXES[key]
        try:
            if ix.kind == "ndsm":
                check_ndsm_normalised(key, ix, np)
            elif ix.dtm:
                check_agreement(key, ix, np)
            else:
                print(f"         {key}: no DTM to compare against; skipped")
        except Exception as e:
            warn(f"{key}: sanity check could not run: {e}")

    print("\nend-to-end measurement")
    measurable = 0
    for key in usable:
        try:
            if check_measurement(key, INDEXES[key], config):
                measurable += 1
        except Exception:
            warn(f"{key}: measurement test raised:\n" + traceback.format_exc())
    if usable and not measurable:
        warn("no epoch produced a building-like height from its own centre. "
             "The server will still start, but check the data before trusting "
             "anything it returns.")

    print("")
    if FAIL:
        print(f"=== {len(FAIL)} problem(s) must be fixed ===\n")
        return 1
    if WARN:
        print(f"=== ready, with {len(WARN)} warning(s) ===\n")
    else:
        print("=== all checks passed ===\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
