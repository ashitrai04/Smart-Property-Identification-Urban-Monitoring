"""Building change v3 - runs the rectangle-lookup package in its own process.

    python -I bldgchange_v3_runner.py HOME IMG_2017 IMG_2026 AOI_JSON OUT_GPKG OUT_STATS

Started by bldgchange_v3.py, never imported by this server: the package ships
its own `hisup` module, which would collide with the one already loaded here.
`-I` keeps this server's own directory off the path for the same reason.
Prints "PROGRESS <0..1>" lines for the job's bar.
"""
import json
import os
import sys

HOME, IMG17, IMG26, AOI, OUT, STATS = sys.argv[1:7]
for p in (os.path.join(HOME, "core"), HOME):
    if p not in sys.path:
        sys.path.insert(0, p)
import run_change as RC                                     # noqa: E402

aoi = json.load(open(AOI)) if AOI and os.path.exists(AOI) else None
gdf, st = RC.detect_change(IMG17, IMG26, aoi=aoi,
                           progress=lambda f: print("PROGRESS %.4f" % f, flush=True))
if len(gdf):
    gdf.to_file(OUT, layer="changes", driver="GPKG")
json.dump(st, open(STATS, "w"), default=str)
print("V3_DONE %d" % len(gdf), flush=True)
