"""Answer any question about the surveyed area, from every finished model run.

"How many new residential buildings are there in ward 27?", "total area of
open plots", "which ward has the most buildings with floors added", "how much
water was encroached between 2017 and 2026", "how many buildings in 2017 and
2026" - each is answered by:

  1. choosing the dataset the question is about - buildings, building change,
     floor change, roads, road change, water, water change, water quality,
     green cover change, land use, open plots or parking - and the date(s);
  2. turning the rest of the question into conditions on that dataset's own
     fields (land use, change class, survey match, ward, locality, sizes,
     floors ...) - the same step the query panel uses, ask_filter;
  3. choosing what to report: a count, a total area or length, an average, the
     largest, a list, or a breakdown by ward, locality, land use or class;
  4. computing it from the run's own features.

Nothing is estimated or written by a language model: every figure is counted
from the data, and the answer names the run it came from and the conditions
it applied, so it can be checked. The matching features go back as GeoJSON for
the map, which shows only them. A question this cannot place (road damage,
potholes, a road by name) returns None and the older road engine answers.
"""
import json
import math
import re
import threading
import time

import ask_filter as AF

AREA_MIN_KM2 = 15.0            # the 5 km runs; smaller test runs are not "the area"
MAX_GEO = 4000                 # features sent to the map
_CACHE = {}                    # jobId -> (when, dataset dict)
_LOCK = threading.Lock()

# task -> (what the answer calls one feature, plural, label for the dataset)
TASK = {
    "hisup": ("building", "buildings", "Building delineation"),
    "buildingchange": ("building", "buildings", "Building change"),
    "floorchange": ("surveyed building", "surveyed buildings", "Building floor change"),
    "roadnet": ("road segment", "road segments", "Road extraction"),
    "roadchange": ("road segment", "road segments", "Road change"),
    "water": ("water body", "water bodies", "Water detection"),
    "waterchange": ("patch", "patches", "Water change"),
    "waterquality": ("water patch", "water patches", "Water quality"),
    "vegchange": ("patch", "patches", "Green cover change"),
    "landcover": ("class", "classes", "Land use"),
    "openplot": ("open plot", "open plots", "Open plot detection"),
    "parking": ("parking lot", "parking lots", "Parking lot detection"),
}
SINGLE_IMAGE = {"hisup", "roadnet", "water", "openplot", "parking", "landcover"}

NON_RES = ["commercial", "industrial", "government", "educational", "health", "religious",
           "recreational", "banking", "transport", "utility", "public", "institutional", "other"]


# ── which dataset ─────────────────────────────────────────────────────────
def route(q):
    """-> task, or None when the question belongs to the road-condition engine."""
    t = q.lower()
    if re.search(r"pothole|crack|damag|worst road|road condition|severity|repair", t):
        return None
    building = re.search(r"\bbuilding|\bhouse|\bhome|\bstructure|\bshop|residential|commercial|apartment|mixed", t)
    changeish = re.search(r"\bnew\b|newly|construct|demolish|extend|expand|redevelop|rebuilt|reduc|shr[ai]nk|"
                          r"unchanged|\bchange|since 2017|between 2017|2017 to 2026|2017 ?(?:-|→) ?2026|grew|growth", t)
    if re.search(r"water quality|turbid|pollut|chlorophyll|clean water|dirty water|grade", t) or (
            re.search(r"\bwater|\btank|\bpond|\blake", t) and re.search(r"quality|clean|dirty|pollut|algae|green water", t)):
        return "waterquality"
    if re.search(r"encroach|receded|water (?:change|gained|lost)|lake.*(?:shrank|lost)|tank.*built", t):
        return "waterchange"
    if re.search(r"\bgreen|\btree|vegetation|canopy", t) and re.search(r"change|lost|loss|built over|gained|bare|cut", t):
        return "vegchange"
    if re.search(r"\bfloor|storey|story|stories|vertical|g\+\d", t) and re.search(
            r"added|grown|grew|increase|extra|vertical|removed|lowered|consistent|unassessed|not assessed|change", t):
        return "floorchange"
    if re.search(r"\broad|street|highway|lane", t):
        if re.search(r"\bnew\b|widen|extend|gone|removed|demolish|change|since 2017|lost", t):
            return "roadchange"
        return "roadnet"
    if re.search(r"parking", t):
        return "parking"
    if re.search(r"\bplot|vacant|open land|empty land|open space", t):
        return "openplot"
    if re.search(r"land ?use|land ?cover|agricultur|rangeland|bare ?land|scrub|crop|built-?up area|share of", t):
        return "landcover"
    if re.search(r"\bwater|\btank|\bpond|\blake|reservoir|canal", t):
        return "water"
    if building:
        return "buildingchange" if changeish else "hisup"
    if re.search(r"\bfloor|storey|tall|height", t):
        return "hisup"
    return None


def years_in(q):
    t = re.sub(r"2017 (?:municipal )?survey|survey (?:of|from) 2017|surveyed in 2017", "the survey", q.lower())
    ys = [int(y) for y in re.findall(r"\b(2017|2022|2026)\b", t)]
    if "drone" in t and 2022 not in ys:
        ys.append(2022)
    return sorted(set(ys))


def run_year(r):
    name = str(r.get("imageryName") or "").lower()
    m = re.search(r"(2017|2022|2026)", name)
    if m:
        return int(m.group(1))
    return 2022 if "drone" in name else None


def _km2(r):
    try:
        aoi = r.get("aoi")
        aoi = json.loads(aoi) if isinstance(aoi, str) else aoi
        feats = aoi.get("features") if aoi.get("type") == "FeatureCollection" else [aoi]
        g = feats[0].get("geometry", feats[0])
        xs = [p[0] for p in g["coordinates"][0]]; ys = [p[1] for p in g["coordinates"][0]]
        lat = math.radians(sum(ys) / len(ys))
        return (max(xs) - min(xs)) * 111.32 * math.cos(lat) * (max(ys) - min(ys)) * 110.57
    except Exception:                                          # noqa: BLE001
        return 0.0


def pick_run(runs, task, year=None):
    rows = [r for r in runs if r.get("task") == task and r.get("jobId")
            and (r.get("status") == "done" or (r.get("status") is None and r.get("count") is not None))
            and _km2(r) >= AREA_MIN_KM2]
    if year and task in SINGLE_IMAGE:
        rows = [r for r in rows if run_year(r) == year]
    elif task in SINGLE_IMAGE:
        # Unnamed date: the drone survey, the finest picture; else the newest.
        drone = [r for r in rows if run_year(r) == 2022]
        rows = drone or rows
    return max(rows, key=lambda r: r.get("when") or 0) if rows else None


# ── loading a run as a table ──────────────────────────────────────────────
def _dataset(run, features_fn, legend_fn):
    jid = run["jobId"]
    with _LOCK:
        hit = _CACHE.get(jid)
        if hit and hit[0] == run.get("when"):
            return hit[1]
    import geopandas as gpd
    legend = None
    try:
        legend = (legend_fn(run) or {}).get("classes")
    except Exception:                                          # noqa: BLE001
        pass
    gdf = None
    if run.get("task") != "landcover":
        fc = features_fn(run) or {}
        feats = [f for f in fc.get("features") or [] if f.get("geometry")]
        if feats:
            gdf = gpd.GeoDataFrame.from_features(feats, crs=4326)
            m = gdf.to_crs(32644)
            kinds = set(gdf.geom_type)
            if "area_m2" not in gdf or gdf["area_m2"].isna().all():
                gdf["area_m2"] = m.area.where(~gdf.geom_type.str.contains("Line"), None).round(1)
            if any("Line" in k for k in kinds):
                gdf["_len_m"] = m.length.where(gdf.geom_type.str.contains("Line"), 0.0)
            for c in ("WARD_NO",):
                if c in gdf:
                    gdf[c] = gdf[c].apply(lambda v: int(float(v)) if _isnum(v) else None)
    ds = {"run": run, "gdf": gdf, "legend": legend}
    with _LOCK:
        _CACHE[jid] = (run.get("when"), ds)
    return ds


def _isnum(v):
    try:
        return v is not None and not (isinstance(v, float) and math.isnan(v)) and math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def schema_of(gdf):
    out = []
    for c in gdf.columns:
        if c in ("geometry", "_len_m") or c.startswith("_"):
            continue
        s = gdf[c].dropna()
        if s.empty:
            continue
        nums = s.apply(_isnum)
        if nums.mean() >= 0.95 and s.dtype != bool:
            v = s[nums].astype(float)
            out.append({"name": c, "numeric": True, "min": float(v.min()), "max": float(v.max()), "values": []})
        else:
            out.append({"name": c, "numeric": False,
                        "values": [str(x) for x in s.astype(str).value_counts().index[:60]]})
    return out


# ── the conditions this question sets ─────────────────────────────────────
CLASS_WORDS = {
    "buildingchange": ("change", [
        (r"\bnew\b|newly|constructed|built since|came up|added buildings", "new"),
        (r"demolish|removed|pulled down|gone", "demolished"),
        (r"extend|expand|enlarg|grew bigger|grown in footprint", "expanded"),
        (r"redevelop|rebuilt|reconstruct", "redeveloped"),
        (r"reduc|shr[ai]nk|smaller", "reduced"),
        (r"unchanged|same as|persist|stood on both", "persistent"),
        (r"not assessed|unassessed", "not_assessed")]),
    "floorchange": ("verdict", [
        (r"added|grown|grew|increase|extra floor|vertical", "vertical-growth"),
        (r"removed|lowered|decrease|demolish", "possible-removal"),
        (r"consistent|same|unchanged", "consistent"),
        (r"not assessed|unassessed|could not", "unassessed")]),
    "roadchange": ("layer", [
        (r"\bnew\b", "new_roads"), (r"widen", "widened_roads"), (r"extend", "extended_roads"),
        (r"gone|removed|demolish|lost", "demolished_roads")]),
    "waterchange": ("layer", [
        (r"encroach|built over", "encroached"), (r"reced|shrank|dried", "receded"), (r"gain|new water", "gained")]),
    "vegchange": ("layer", [
        (r"built over|built on|encroach", "built_over"), (r"bare", "bare"), (r"gain|new green|planted", "gained"),
        (r"lost|cut|unclear", "lost_unclear")]),
    "waterquality": ("layer", [
        (r"very poor", "very_poor"), (r"\bpoor\b", "poor"), (r"moderate", "moderate"), (r"slight", "slight"),
        (r"\bclear\b|clean", "clear")]),
}


def special_conditions(task, q, fields):
    t = q.lower()
    conds = []
    if task in CLASS_WORDS:
        f, table = CLASS_WORDS[task]
        if f in fields:
            vals = [str(v) for v in fields[f].get("values") or []]
            for pat, v in table:
                if re.search(pat, t):
                    hit = next((x for x in vals if x == v or x.startswith(v)), None)
                    if hit:
                        conds.append({"field": f, "op": "=", "value": hit})
                        break
    if "lu_class" in fields:
        if re.search(r"non[- ]?residential|not residential", t):
            conds.append({"field": "lu_class", "op": "in", "value": ",".join(NON_RES)})
        elif re.search(r"\bmixed", t):
            conds.append({"field": "lu_class", "op": "=", "value": "mixed"})
        elif re.search(r"public|institution", t):
            conds.append({"field": "lu_class", "op": "in", "value": "government,educational,health,religious"})
        else:
            for word in ("residential", "commercial", "industrial", "educational", "health", "religious",
                         "government", "recreational", "banking"):
                if re.search(r"\b" + word, t):
                    conds.append({"field": "lu_class", "op": "=", "value": word})
                    break
    if "record_match" in fields:
        if re.search(r"not in (?:the )?(?:2017 )?(?:municipal )?survey|unrecorded|not recorded|unauthori[sz]|illegal|no record|missing from the survey", t):
            conds.append({"field": "record_match", "op": "=", "value": "no surveyed building at this footprint"})
        elif re.search(r"matched|in the (?:2017 )?survey|recorded buildings", t):
            conds.append({"field": "record_match", "op": "=", "value": "matched to the 2017 survey record"})
    m = re.search(r"\b(?:locality|colony|nagar|area)\s+(?:of\s+|called\s+|named\s+)?([a-z][a-z .]{2,40})", t)
    if "LOCALITY" in fields and m:
        want = m.group(1).strip()
        for v in fields["LOCALITY"].get("values") or []:
            if want in str(v).lower() or str(v).lower() in t:
                conds.append({"field": "LOCALITY", "op": "=", "value": v})
                break
    elif "LOCALITY" in fields:
        for v in fields["LOCALITY"].get("values") or []:
            s = str(v).lower()
            if len(s) >= 5 and s in t:
                conds.append({"field": "LOCALITY", "op": "=", "value": v})
                break
    return conds


def _test(row, c, numeric):
    v = row.get(c["field"])
    blank = v is None or (isinstance(v, float) and math.isnan(v)) or v == ""
    op = c["op"]
    if op == "empty":
        return blank
    if op == "notempty":
        return not blank
    if blank:
        return op == "!="
    if numeric and op not in ("contains", "in"):
        try:
            x, y = float(v), float(c["value"])
        except (TypeError, ValueError):
            return False
        return {"=": x == y, "!=": x != y, ">": x > y, ">=": x >= y, "<": x < y, "<=": x <= y}.get(op, False)
    a, b = str(v).lower(), str(c.get("value", "")).lower()
    if op == "contains":
        return b in a
    if op == "in":
        return a in [x.strip() for x in b.split(",") if x.strip()]
    if op == "!=":
        return a != b
    return a == b


# ── what to report ────────────────────────────────────────────────────────
def aggregate_of(q):
    t = q.lower()
    if re.search(r"which ward|by ward|per ward|ward[- ]?wise|each ward|wards? (?:with|has) the most", t):
        return "by:WARD_NO"
    if re.search(r"which locality|by locality|per locality|locality[- ]?wise|which colony|which area has", t):
        return "by:LOCALITY"
    if re.search(r"by land ?use|type of building|what kind|which use|land ?use[- ]?wise|breakdown", t):
        return "by:lu_class"
    if re.search(r"average|mean|typical", t):
        return "mean"
    if re.search(r"total (?:area|length)|how much (?:area|land|road|water)|\bhectares?\b|\bkm of|area of|length of", t):
        return "sum"
    if re.search(r"how many|number of|count|total number", t):
        return "count"
    if re.search(r"largest|biggest|tallest|highest|longest|widest|smallest|top \d|list|show me|which are", t):
        return "list"
    return "count"


def _fmt(v, d=0):
    return f"{v:,.{d}f}"


def _place(run):
    when = time.strftime("%d %b %Y", time.localtime((run.get("when") or 0) / 1000)) if run.get("when") else ""
    img = run.get("imageryName") or ""
    return f"{TASK.get(run.get('task'), ('', '', run.get('taskLabel') or run.get('task')))[2]}" + \
           (f" · {img}" if img else "") + (f" · run {when}" if when else "")


def _geo(sub):
    keep = [c for c in ("layer", "change", "verdict", "lu_class", "WARD_NO", "LOCALITY", "BLD_ID",
                        "area_m2", "TFLOR", "height_m") if c in sub]
    if len(sub) > MAX_GEO:
        order = sub["area_m2"].fillna(0) if "area_m2" in sub else sub.index.to_series()
        sub = sub.loc[order.sort_values(ascending=False).index[:MAX_GEO]]
    out = sub[keep + ["geometry"]].copy()
    for c in keep:
        out[c] = out[c].astype(object).where(out[c].notna(), None)
    return json.loads(out.to_json())


# ── one dataset, one answer ───────────────────────────────────────────────
def answer_one(q, task, run, ds):
    noun1, noun, _label = TASK[task]
    gdf = ds["gdf"]
    # Water quality's polygons are the water; the grades are in its class key.
    if gdf is None or task == "waterquality":
        return legend_answer(q, task, run, ds)
    schema = schema_of(gdf)
    fields = {f["name"]: f for f in schema}
    conds = special_conditions(task, q, fields)
    plan = AF.run(q, schema)
    set_fields = {c["field"] for c in conds}
    for c in plan.get("conditions") or []:
        # The dataset's own class words decide the class; the generic filter
        # only adds what they did not (ward, sizes, floors, ...).
        if c["field"] in set_fields or c["field"] in ("layer", "change", "verdict", "lu_class", "record_match",
                                                     "LUSE_DET", "LU_CODE", "lu_source", "epoch", "source", "class"):
            continue
        conds.append(c)
    numeric = {f["name"]: f["numeric"] for f in schema}
    rows = gdf.drop(columns="geometry").to_dict("records")
    keep = [all(_test(r, c, numeric.get(c["field"])) for c in conds) for r in rows]
    sub = gdf[keep]
    n = len(sub)
    agg = aggregate_of(q)
    is_line = "_len_m" in gdf and sub.get("_len_m", 0).sum() > 0
    measure = ("_len_m", "km", 1000.0) if is_line else ("area_m2", "ha", 10000.0)
    total = float(sub[measure[0]].fillna(0).sum()) / measure[2] if measure[0] in sub else None
    pre, post = describe(conds)
    head = f"{_fmt(n)} " + (f"{pre} " if pre else "") + (noun1 if n == 1 else noun) + (f" {post}" if post else "")
    table, text = [], ""

    if agg.startswith("by:"):
        key = agg[3:]
        if key not in sub:
            key = "layer" if "layer" in sub else None
        if key:
            col = sub[key].dropna()
            if key == "WARD_NO":
                col = col.apply(lambda v: int(float(v)) if _isnum(v) else None).dropna().astype(int)
            col = col[col.astype(str).str.lower().isin(["nan", "none", ""]) == False]   # noqa: E712
            cnt = col.astype(str).value_counts()
            top = cnt.head(10)
            table = [[(f"Ward {k}" if key == "WARD_NO" else str(k)), _fmt(v)] for k, v in top.items()]
            lead = top.index[0] if len(top) else None
            text = (f"{head}. By {('ward' if key == 'WARD_NO' else key.replace('_', ' '))}, the most are in "
                    f"{('ward ' + str(lead)) if key == 'WARD_NO' else lead} ({_fmt(top.iloc[0])})." if lead else f"{head}.")
    elif agg == "mean":
        f = AF._field_for(q, {k: v for k, v in fields.items()}, numeric=True) or measure[0]
        vals = sub[f].apply(lambda v: float(v) if _isnum(v) else None).dropna() if f in sub else []
        text = (f"{head}. Average {f.replace('_', ' ')}: {_fmt(sum(vals) / len(vals), 1)} across "
                f"{_fmt(len(vals))} with a value." if len(vals) else f"{head}; none has a {f} value.")
    elif agg == "list":
        sf = plan.get("sort", {}).get("field") or measure[0]
        lim = plan.get("limit") or 10
        if sf in sub:
            order = sub[sf].apply(lambda v: float(v) if _isnum(v) else float("-inf"))
            sub = sub.loc[order.sort_values(ascending=plan.get("sort", {}).get("order") == "asc").index[:lim]]
        for _, r in sub.iterrows():
            ident = r.get("BLD_ID") or r.get("RD_NAME") or r.get("ROAD_NAME") or r.get("LOCALITY") or r.get("layer") or ""
            val = r.get(sf)
            table.append([str(ident) if ident else f"#{len(table) + 1}",
                          f"{_fmt(float(val), 1)} {'m²' if sf == 'area_m2' else 'm' if sf.endswith('_m') else sf.replace('_', ' ')}" if _isnum(val) else "—"])
        word = {"height_m": "tallest", "area_m2": "largest", "length_m": "longest", "width_m": "widest"}.get(sf, "largest")
        if plan.get("sort", {}).get("order") == "asc":
            word = {"tallest": "lowest", "largest": "smallest", "longest": "shortest", "widest": "narrowest"}[word]
        text = f"{head}; the {len(sub)} {word} are listed."
    else:
        extra = f", {_fmt(total, 2)} {measure[1]} in total" if total is not None and total > 0 else ""
        text = f"{head}{extra}."
        if "WARD_NO" in sub and n and not any(c["field"] == "WARD_NO" for c in conds):
            top = sub["WARD_NO"].dropna().astype(int).value_counts().head(3)
            if len(top):
                text += " Most in ward " + ", ".join(f"{k} ({_fmt(v)})" for k, v in top.items()) + "."

    caveat = CAVEATS.get((task, run_year(run)), CAVEATS.get(task, ""))
    return {
        "ok": True, "kind": "area", "answer": text + (" " + caveat if caveat else ""),
        "source": _place(run), "conditions": conds, "aggregate": agg, "count": n,
        "total": round(total, 3) if total is not None else None, "unit": measure[1],
        "table": table, "run": run, "geojson": _geo(sub) if n else None,
        "plan": {"dataset": task, "conditions": conds, "aggregate": agg, "source": plan.get("source")},
    }


def legend_answer(q, task, run, ds):
    rows = [c for c in (ds["legend"] or []) if (c.get("area_ha") or 0) > 0 and c.get("name") not in ("unknown", "background")]
    if not rows:
        return {"ok": True, "kind": "area", "answer": f"{_place(run)} has no classes to report.", "run": run}
    t = q.lower()
    named = sorted([c for c in rows if re.search(r"\b" + re.escape(str(c.get("name", "")).replace("_", " ")) + r"\b", t)
                    or (c.get("label") and re.search(r"\b" + re.escape(str(c["label"]).lower()) + r"\b", t))],
                   key=lambda c: -len(str(c.get("name", ""))))
    tot = sum(c["area_ha"] for c in rows)
    if named:
        c = named[0]
        text = (f"{c.get('label') or c['name']}: {_fmt(c['area_ha'], 1)} ha, "
                f"{_fmt(100 * c['area_ha'] / tot, 1)}% of the "
                + ("graded water" if task == "waterquality" else "classified ground") + ".")
    else:
        top = sorted(rows, key=lambda c: -c["area_ha"])[:4]
        text = "Largest classes: " + ", ".join(f"{c.get('label') or c['name']} {_fmt(100 * c['area_ha'] / tot, 1)}%"
                                              for c in top) + "."
    table = [[c.get("label") or c["name"], f"{_fmt(c['area_ha'], 1)} ha"] for c in sorted(rows, key=lambda c: -c["area_ha"])]
    return {"ok": True, "kind": "area", "answer": text, "source": _place(run), "table": table, "run": run,
            "plan": {"dataset": task, "aggregate": "classes"}}


def describe(conds):
    """-> (words before the noun, words after it): "newly built commercial", "in ward 27"."""
    words = {"vertical-growth": "with floors added", "possible-removal": "possibly removed or lowered",
             "consistent": "consistent with 2017", "unassessed": "not assessed", "new": "newly built",
             "demolished": "demolished", "expanded": "extended", "redeveloped": "rebuilt",
             "reduced": "reduced", "persistent": "unchanged", "not_assessed": "not assessed"}
    pre, post = [], []
    for c in conds:
        f, op, v = c["field"], c["op"], c.get("value")
        if f in ("change", "verdict", "layer"):
            vv = re.sub(r"_centrelines$", "", str(v))
            w = words.get(vv) or LAYER_WORDS.get(vv) or vv.replace("_", " ")
            (post if w.startswith(("with", "possibly", "consistent", "not")) else pre).append(w)
        elif f == "lu_class":
            pre.append("non-residential" if op == "in" and str(v) == ",".join(NON_RES)
                       else "public & institutional" if op == "in" else f"{v}")
        elif f == "record_match":
            post.append("not in the 2017 survey" if "no surveyed" in str(v) else "matched to the 2017 survey")
        elif f == "WARD_NO":
            post.append(f"in ward {int(float(v)) if _isnum(v) else v}")
        elif f == "LOCALITY":
            post.append(f"in {v}")
        else:
            post.append(_cond_words(f, op, v))
    return " ".join(pre), " ".join(post)


def _cond_words(f, op, v):
    """'area_m2 > 10000' -> 'over 1 ha'; 'TFLOR >= 3' -> 'with 3 or more floors'."""
    word = {">": "over", ">=": "at least", "<": "under", "<=": "at most", "=": "of", "!=": "other than"}.get(op, op)
    try:
        x = float(v)
    except (TypeError, ValueError):
        return f"with {f.replace('_', ' ')} {op} {v}"
    if f == "area_m2":
        return f"{word} {x / 1e4:g} ha" if x >= 10000 else f"{word} {x:g} m²"
    if f in ("area_ha",):
        return f"{word} {x:g} ha"
    if f in ("length_m", "_len_m"):
        return f"{word} {x / 1000:g} km" if x >= 1000 else f"{word} {x:g} m long"
    if f in ("height_m", "mean_height_m"):
        return f"{word} {x:g} m tall"
    if f in ("width_m", "width_measured_m"):
        return f"{word} {x:g} m wide"
    if f in ("TFLOR", "storeys", "floors", "floors_b_est"):
        n = int(x)
        return {">=": f"with {n} or more floors", ">": f"with more than {n} floors", "<": f"with fewer than {n} floors",
                "<=": f"with {n} or fewer floors", "=": f"with {n} floor{'s' if n != 1 else ''}"}.get(op, f"with floors {op} {n}")
    return f"with {f.replace('_', ' ')} {word} {x:g}"


LAYER_WORDS = {"new_roads": "new", "extended_roads": "extended", "widened_roads": "widened",
               "demolished_roads": "no longer found", "encroached": "encroached water", "receded": "receded water",
               "gained": "gained", "built_over": "built-over green", "bare": "now-bare green",
               "lost_unclear": "lost green (cause unclear)", "open_plots": "", "parking": "", "water": ""}

CAVEATS = {
    ("hisup", 2017): "At 30 cm a satellite image misses small sheds and merges some adjoining houses, so the "
                     "count runs lower than the drone survey's.",
    ("hisup", 2026): "At 30 cm a satellite image misses small sheds and merges some adjoining houses, so the "
                     "count runs lower than the drone survey's.",
    "floorchange": "Buildings standing where the 2026 surface was copied from the 2017 layer are not "
                   "assessed, so they are in no other class.",
}


# ── entry point ───────────────────────────────────────────────────────────
def answer(q, runs, features_fn, legend_fn):
    """The answer, or None when this is not a question about the area's runs."""
    task = route(q)
    if not task:
        if re.search(r"pothole|crack|damag|worst road|road condition|severity|repair", q.lower()):
            return None                   # the road-condition engine holds these
        return out_of_scope(q)
    ys = years_in(q)
    if task in SINGLE_IMAGE and len(ys) > 1:
        parts, out = [], None
        for y in ys:
            run = pick_run(runs, task, y)
            if not run:
                parts.append(f"{y}: no {TASK[task][2].lower()} run for that date.")
                continue
            r = answer_one(q, task, run, _dataset(run, features_fn, legend_fn))
            parts.append(f"{y}: {r['answer']}")
            out = out or r
        if not out:
            return {"ok": False, "answer": " ".join(parts)}
        out = dict(out, answer=" ".join(parts), geojson=None)
        return out
    run = pick_run(runs, task, ys[0] if ys else None)
    if not run:
        return {"ok": True, "kind": "area",
                "answer": f"There is no finished {TASK[task][2].lower()} run over the area"
                          + (f" for {ys[0]}" if ys else "") + " yet."}
    return answer_one(q, task, run, _dataset(run, features_fn, legend_fn))


SCOPE = ("buildings (2017, 2022 drone, 2026) with their land use, floors, heights and survey match; "
         "building change and floor change 2017 → 2026; roads and road change; water bodies, water change "
         "and water quality; green cover change; land use; open plots; and parking")

SUGGESTIONS = [
    "How many new residential buildings are there?",
    "Which ward has the most new buildings?",
    "How many buildings are not in the 2017 survey?",
    "How many mixed use buildings are there?",
    "How many buildings have floors added in ward 36?",
    "Total length of new roads",
    "How much water was encroached?",
    "How much green cover was built over?",
    "How many open plots larger than 1000 m2?",
    "How many buildings in 2017 and 2026?",
    "Tallest 10 buildings",
    "How much agriculture land is there?",
]


def out_of_scope(q):
    return {"ok": True, "kind": "scope", "count": 0, "geojson": None, "table": [],
            "answer": ("I can only answer from the model runs over the Ongole survey area, and that question is "
                       "outside what they measured, so I won't guess. I can tell you about " + SCOPE + ". "
                       "Try one of the suggestions below."),
            "suggestions": SUGGESTIONS[:6]}
