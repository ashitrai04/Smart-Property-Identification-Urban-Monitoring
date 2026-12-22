"""Ongole figures for the webapp's home page, from the runs copied to this laptop.

    python dashboard_stats.py                      # reads D:\\GEO_SERVE\\_runs_a100
    python dashboard_stats.py --runs <dir> --out <file>

Reads what mirror_runs.py saved (one folder per run, with run.json and the
run's results.gpkg / legend.json) and writes one small JSON the home page
shows by default. For every model it takes the latest finished run over the
largest area that model was run on, so a test run on a small patch never
replaces the 5 km figures. Only totals go into the file - no addresses, no
record ids, no server names.

Building figures: the count and footprint area are read from the geometry.
The survey match and storey counts are taken only from rows whose values are
well formed, because one older run wrote some of its survey columns into the
wrong fields (see jobs.py _Sink); rerun it and run this again.
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import warnings
warnings.filterwarnings("ignore")


def _km2(aoi):
    from shapely.geometry import shape
    from shapely.ops import transform
    import pyproj
    feats = aoi.get("features") if aoi.get("type") == "FeatureCollection" else [aoi]
    g = shape((feats[0].get("geometry") or feats[0]))
    c = g.centroid
    epsg = 32600 + int((c.x + 180) // 6) + 1
    to = pyproj.Transformer.from_crs(4326, epsg, always_xy=True).transform
    return transform(to, g).area / 1e6, g


def _metric(gdf):
    w, s, e, n = gdf.total_bounds
    return gdf.to_crs((32600 if (s + n) >= 0 else 32700) + int(((w + e) / 2 + 180) // 6) + 1)


def _layers(p):
    import pyogrio
    return [str(n) for n, _ in pyogrio.list_layers(p)] if p.exists() else []


def _read(p, layer):
    import geopandas as gpd
    return gpd.read_file(p, layer=layer)


SINGLE_IMAGE = {"hisup", "roadnet", "openplot", "water", "landcover", "parking"}


def pick_runs(root):
    """Latest done run per task, over the largest area that task was run on."""
    best = {}
    for d in sorted(root.iterdir()):
        rj = d / "run.json"
        if not rj.exists():
            continue
        r = json.loads(rj.read_text(encoding="utf-8"))
        if r.get("status") not in ("done", None) or not r.get("aoi"):
            continue
        try:
            km2, geom = _km2(r["aoi"] if isinstance(r["aoi"], dict) else json.loads(r["aoi"]))
        except Exception:                                     # noqa: BLE001
            continue
        if not any((d / f).exists() for f in ("results.gpkg", "legend.json")):
            continue
        # The at-a-glance figures are the drone survey's - the finest picture
        # of the city - so a single-image model's drone run wins over a later
        # satellite one; change figures come from the change models.
        drone = (t_ := r.get("task")) in SINGLE_IMAGE and "drone" in str(r.get("imageryName") or "").lower()
        key = (drone, round(km2, 1), r.get("when") or 0)
        t = r.get("task")
        if t not in best or key > best[t][0]:
            best[t] = (key, d, r, km2, geom)
    return {t: {"dir": v[1], "run": v[2], "km2": v[3], "geom": v[4]} for t, v in best.items()}


def r1(x, n=1):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(os.environ.get("GEO_DATA_DIR", r"D:\GEO_SERVE"), "_runs_a100"))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "src" / "data" / "ongoleDashboard.json"))
    a = ap.parse_args()
    import pandas as pd
    runs = pick_runs(Path(a.runs))
    out = {"district": "Ongole", "generated": time.strftime("%Y-%m-%d"), "runs": {}}

    def note(task):
        v = runs[task]
        out["runs"][task] = {"label": v["run"].get("taskLabel"), "km2": r1(v["km2"], 2),
                             "finished": time.strftime("%Y-%m-%d", time.localtime((v["run"].get("when") or 0) / 1000))}
        return v["dir"]

    # The area everything was measured over: the buildings run's, else the largest.
    main_task = "hisup" if "hisup" in runs else max(runs, key=lambda t: runs[t]["km2"])
    g = runs[main_task]["geom"]
    out["area"] = {"km2": r1(runs[main_task]["km2"], 2), "bounds": [round(v, 5) for v in g.bounds],
                   "center": [round(g.centroid.x, 5), round(g.centroid.y, 5)]}

    if "hisup" in runs:
        d = note("hisup")
        b = _read(d / "results.gpkg", "buildings")
        m = _metric(b)
        st = pd.to_numeric(b.get("storeys"), errors="coerce")
        h = pd.to_numeric(b.get("height_m"), errors="coerce")
        q = b.get("measurement_quality").astype(str) if "measurement_quality" in b else None
        good = st.between(1, 40) & h.between(1, 150) & (q.isin(["good", "rough"]) if q is not None else True)
        rm = b.get("record_match").astype(str) if "record_match" in b else pd.Series([], dtype=str)
        out["buildings"] = {
            "count": int(len(b)),
            "footprint_km2": r1(m.area.sum() / 1e6, 2),
            "mean_footprint_m2": r1(m.area.mean(), 1),
            "matched_survey": int(rm.str.startswith("matched").sum()),
            "not_in_survey": int(rm.str.startswith("no surveyed").sum()),
            "storeys_measured": int(good.sum()),
            "storeys": {str(int(k)): int(v) for k, v in st[good].round().clip(upper=6).value_counts().sort_index().items()},
            "height_epoch": str(b["height_epoch"].iloc[0]) if "height_epoch" in b and len(b) else None,
        }

    if "openplot" in runs:
        d = note("openplot")
        frames = [_read(d / "results.gpkg", l) for l in _layers(d / "results.gpkg")]
        n = sum(len(f) for f in frames)
        area = sum(_metric(f).area.sum() for f in frames if len(f))
        out["open_plots"] = {"count": int(n), "area_ha": r1(area / 1e4, 1)}

    if "parking" in runs:
        d = note("parking")
        f = _read(d / "results.gpkg", _layers(d / "results.gpkg")[0])
        out["parking"] = {"count": int(len(f)), "area_ha": r1(_metric(f).area.sum() / 1e4, 2) if len(f) else 0}

    if "roadnet" in runs:
        d = note("roadnet")
        ls = _layers(d / "results.gpkg")
        cl = [l for l in ls if "centre" in l]
        km = sum(_metric(_read(d / "results.gpkg", l)).length.sum() for l in cl) / 1000
        surf = [l for l in ls if l not in cl]
        ha = sum(_metric(_read(d / "results.gpkg", l)).area.sum() for l in surf) / 1e4
        out["roads"] = {"centreline_km": r1(km, 1), "surface_ha": r1(ha, 1)}

    if "water" in runs:
        d = note("water")
        lg = json.loads((d / "legend.json").read_text())
        ha = sum(c.get("area_ha") or 0 for c in lg.get("classes", []) if c.get("name") == "water")
        n = sum(len(_read(d / "results.gpkg", l)) for l in _layers(d / "results.gpkg"))
        out["water"] = {"patches": int(n), "area_ha": r1(ha, 1)}

    if "landcover" in runs:
        d = note("landcover")
        lg = json.loads((d / "legend.json").read_text())
        cls = [c for c in lg.get("classes", []) if c.get("name") not in ("unknown", "background") and (c.get("area_ha") or 0) > 0]
        tot = sum(c["area_ha"] for c in cls)
        unk = sum(c.get("area_ha") or 0 for c in lg.get("classes", []) if c.get("name") in ("unknown", "background"))
        out["land_use"] = {
            "classes": [{"name": c["name"], "area_ha": r1(c["area_ha"], 1), "percent": r1(100 * c["area_ha"] / tot, 1),
                         "color": c.get("color")} for c in sorted(cls, key=lambda c: -c["area_ha"])],
            "unclassified_percent": r1(100 * unk / (tot + unk), 1) if tot + unk else None,
        }

    def legend_rows(task, drop=("background", "no green", "no water")):
        d = note(task)
        lg = json.loads((d / "legend.json").read_text())
        return {c["name"]: r1(c.get("area_ha"), 1) for c in lg.get("classes", []) if c["name"] not in drop}, d

    if "buildingchange" in runs:
        ha, d = legend_rows("buildingchange")
        counts = {l: len(_read(d / "results.gpkg", l)) for l in _layers(d / "results.gpkg")}
        ep = None
        try:
            f = _read(d / "results.gpkg", _layers(d / "results.gpkg")[0])
            ep = str(f["epoch"].iloc[0]).replace("\u2192", "to")
        except Exception:                                     # noqa: BLE001
            pass
        out["building_change"] = {"epochs": ep, "count": counts, "area_ha": ha}

    if "floorchange" in runs:
        d = note("floorchange")
        counts = {l: len(_read(d / "results.gpkg", l)) for l in _layers(d / "results.gpkg")}
        out["floor_change"] = {"assessed": int(sum(counts.values())), "count": counts, "epochs": "2017 survey to 2026"}

    if "roadchange" in runs:
        d = note("roadchange")
        km = {}
        for l in _layers(d / "results.gpkg"):
            if l.endswith("_centrelines"):
                km[l.replace("_roads_centrelines", "")] = r1(_metric(_read(d / "results.gpkg", l)).length.sum() / 1000, 1)
        out["road_change"] = {"km": km}

    if "waterchange" in runs:
        ha, _ = legend_rows("waterchange")
        out["water_change"] = {"area_ha": ha}

    if "vegchange" in runs:
        ha, _ = legend_rows("vegchange")
        out["green_change"] = {"area_ha": ha}

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    print("->", a.out)


if __name__ == "__main__":
    main()
