"""Copy a district change result into files the map files correctly.

    python publish_district_change.py KIND RAW.gpkg PREFIX OUTDIR

The data server names a layer from its FILE name first, so a file called
..._waterchange.gpkg is served as ordinary water bodies and ..._buildingchange
as ordinary buildings, whatever is inside. Change runs therefore work in a
folder the data server skips (any folder starting with "_") and this copies
each verdict into its own file, named so that:

  * verdicts the map has a style for land on that style: water gained, water
    lost, encroachment, new and removed buildings, the four road verdicts;
  * everything else is published under a name no serving rule matches, so it
    is listed as unmapped and kept for QGIS rather than drawn as the wrong thing;
  * PREFIX picks the image it is shown under - the later image of the pair.

Re-running it replaces the published files; they are always derived from RAW.
"""
import os
import re
import sys
import warnings
from pathlib import Path

# Verdict -> published suffix. None means "publish, but under a name the map
# does not style", built from SAFE below.
MAPPED = {
    "waterchange": {"encroached": "water_encroachment", "gained": "water_gained",
                    "receded": "water_lost_receded",
                    "lost_unclear": "water_lost_unclear"},
    "buildingchange": {"new": "new_buildings", "demolished": "removed_buildings"},
    "roadchange": "keep",           # the server's names already match the rules
}
SAFE = {"buildingchange": "bchg", "vegchange": "vegchg", "floorchange": "floorchg",
        "waterquality": "wq", "waterchange": "wchg", "roadchange": "rchg"}
# Words a serving rule reacts to. An unstyled verdict must contain none of
# them, in its file name or its layer name.
RULE_WORDS = r"build|bldg|footprint|structure|road|street|centre?line|carriageway|" \
             r"lane|water|lake|tank|pond|canal|river|open|vacant|plot|barren|empty|" \
             r"tree|canopy|vegetation|agricultur|crop|farm|bare|range|grass|scrub|" \
             r"developed|built[_\- ]*up|impervious|damage|pothole|crack|depth|" \
             r"encroach|waterlog|ponding|flood"


def safe_name(kind, layer):
    s = re.sub(RULE_WORDS, "x", layer.lower())
    return "%s_%s" % (SAFE[kind], re.sub(r"[^a-z0-9]+", "_", s).strip("_") or "result")


def main():
    kind, raw, prefix, outdir = sys.argv[1:5]
    import geopandas as gpd
    import pyogrio
    raw = Path(raw)
    if not raw.exists():
        print("[publish] %s does not exist yet; nothing to publish" % raw.name)
        return 0
    table = MAPPED.get(kind, {})
    for layer in pyogrio.list_layers(raw)[:, 0]:
        g = gpd.read_file(raw, layer=layer)
        if not len(g):
            continue
        if table == "keep":
            suffix = layer
        else:
            suffix = table.get(layer) or safe_name(kind, layer)
        out = Path(outdir) / ("%s_%s.gpkg" % (prefix, suffix))
        tmp = Path(str(out) + ".writing")
        tmp.unlink(missing_ok=True)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*extension.*")
            g.to_file(tmp, layer=suffix, driver="GPKG")
        os.replace(tmp, out)
        print("[publish] %-28s %6d -> %s" % (layer, len(g), out.name))
    return 0


if __name__ == "__main__":
    sys.exit(main())
