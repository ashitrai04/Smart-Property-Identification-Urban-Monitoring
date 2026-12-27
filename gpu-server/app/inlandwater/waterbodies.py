"""The water-body inventory: real polygons, from open data.

Why polygons and not bounding boxes
-----------------------------------
The first version of this platform used hand-written bounding boxes. The box
for Kankaria - Ahmedabad's best-known lake - was off by about 900 m, and it
returned 2 water pixels instead of 2391. Every number computed from it was
wrong, and nothing in the output said so, because 2 pixels is a plausible
reading for a small pond. A box typed by a person is a silent error waiting
to happen; a polygon from a maintained dataset is checkable.

Sources, in the order they are tried
------------------------------------
1. OpenStreetMap via Overpass. Free, global, maintained, and it carries the
   local name of each tank - which matters enormously here, because a
   fisheries officer searches for "Chandola", not for a feature id. OSM
   water polygons in Gujarat are good for named lakes and patchy for small
   irrigation tanks.
2. A local GeoJSON override, so a user can drop in a better layer - the
   Bhuvan WBIS extract, the SAC National Wetland Atlas if its vectors are
   ever released, or a state irrigation-department inventory - without
   touching this code.

Neither is authoritative for *every* tank in Gujarat, and the platform says
so. The problem statement asks for the spatial limitations to be identified;
inventory completeness is the first of them and no amount of image
processing fixes it.
"""
import json
import math
import time
import urllib.parse
import urllib.request

from . import paths

# Overpass mirrors, tried in order. The main instance rate-limits hard.
OVERPASS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.osm.ch/api/interpreter",
]

# Districts this platform ships with. Bounds are generous - the clip is done
# on the geometry, not on the box.
DISTRICTS = {
    "ahmedabad": {
        "label": "Ahmedabad district, Gujarat",
        "bbox": [71.95, 22.35, 72.85, 23.45],
    },
    "gandhinagar": {
        "label": "Gandhinagar district, Gujarat",
        "bbox": [72.40, 23.05, 72.95, 23.65],
    },
    "vadodara": {
        "label": "Vadodara district, Gujarat",
        "bbox": [72.90, 21.85, 73.75, 22.65],
    },
    # This platform's own district. The retrieval is sensor-bound, not
    # place-bound, so the same chain runs here; the one thing that does not
    # travel is the edaphic yield regression, which was fitted on Indian
    # reservoirs and is checked against its own credible range per water body
    # rather than assumed to hold.
    "prakasam": {
        "label": "Prakasam district (Ongole), Andhra Pradesh",
        "bbox": [79.30, 15.20, 80.40, 16.10],
    },
}

# What counts as an inland water body worth assessing. Deliberately broad on
# intake and strict on output: `reservoir` and `basin` catch irrigation tanks
# that are not tagged `natural=water`, and the area filter does the real work.
OVERPASS_QUERY = """[out:json][timeout:300];
(
  way["natural"="water"]({s},{w},{n},{e});
  relation["natural"="water"]({s},{w},{n},{e});
  way["landuse"="reservoir"]({s},{w},{n},{e});
  relation["landuse"="reservoir"]({s},{w},{n},{e});
  way["landuse"="basin"]({s},{w},{n},{e});
  way["water"="pond"]({s},{w},{n},{e});
  way["water"="lake"]({s},{w},{n},{e});
  way["water"="reservoir"]({s},{w},{n},{e});
);
out geom;
"""

# Settlements, fetched once per district so that the ~96% of water bodies
# OpenStreetMap has no name for can still be told apart.
#
# "unnamed water body / 219.2 ha / unnamed water body / 194.1 ha" is a list
# nobody can use: every row looks like every other row, and a planner cannot
# say which tank they meant. These places turn that into "Tank near Sanand",
# which is how the tank is actually referred to locally. The derived label is
# marked as derived wherever it is shown - it is our construction, not a name
# OpenStreetMap holds.
PLACES_QUERY = """[out:json][timeout:180];
(
  node["place"~"^(city|town|village|suburb|hamlet|neighbourhood)$"]({s},{w},{n},{e});
);
out;
"""

# Beyond this, "near X" stops being true and the coordinates are honest.
MAX_LOCALITY_KM = 12.0

# How to say each OSM tag in a label.
KIND_LABEL = {
    "pond": "Pond",
    "lake": "Lake",
    "reservoir": "Reservoir",
    "basin": "Basin",
    "wastewater": "Wastewater pond",
    "lagoon": "Lagoon",
    "oxbow": "Oxbow lake",
    "river": "River",
    "stream": "Stream",
    "canal": "Canal",
    "water": "Water body",
}

# OSM tags worth keeping for the attributes panel. Everything else is
# dropped: this is an inventory, not a mirror of OpenStreetMap.
KEEP_TAGS = ("water", "natural", "landuse", "intermittent", "seasonal",
             "salt", "name:gu", "name:te", "name:hi", "alt_name", "old_name",
             "operator", "owner", "usage", "wikidata", "wikipedia",
             "description", "ele", "source")

# Below this, Sentinel-2 cannot say anything useful: a 0.2 ha pond is 20
# pixels and all of them are bank. Kept in the inventory but marked
# unassessable, because "we know it is there and we cannot read it" is a more
# useful answer than leaving it out.
MIN_AREA_M2 = 2000.0            # 0.2 ha - matches the Bhuvan WBIS floor
ASSESSABLE_AREA_M2 = 10000.0    # 1 ha - below this, readings are indicative

# Water tagged as these is not an inland fishery and is excluded outright.
EXCLUDE_WATER = {"wastewater", "sewage", "salt_pond", "fountain",
                 "swimming_pool", "reflecting_pool"}

# Flowing water. Kept in the inventory but classified apart from standing
# water, because the two are different management objects: a tank is stocked
# and harvested, a river reach is not, and the MEI yield model and the whole
# aquaculture-suitability idea apply only to standing water.
#
# This mattered immediately. Without the split, the Ahmedabad inventory's ten
# largest "lakes" came back as six unnamed river polygons of 450-715 ha -
# stretches of the Sabarmati and Watrak - which would have put river reaches
# at the top of a fisheries siting list.
FLOWING_WATER = {"river", "stream", "canal", "ditch", "drain", "riverbank",
                 "tidal_channel", "moat"}


def categorise(tags):
    """'standing' or 'flowing', from the OSM tags.

    Standing water is the subject of this platform. Flowing water is kept
    and labelled so that a river is never silently counted as a tank.
    """
    t = tags or {}
    for key in ("water", "waterway", "natural", "landuse"):
        v = t.get(key)
        if v and str(v).lower() in FLOWING_WATER:
            return "flowing"
    if t.get("waterway"):
        return "flowing"
    return "standing"


def _overpass(query, timeout=320):
    """Ask Overpass, trying each mirror. Raises if all of them fail."""
    last = None
    for url in OVERPASS:
        try:
            req = urllib.request.Request(
                url, data=urllib.parse.urlencode({"data": query}).encode(),
                headers={"User-Agent": "matsya-drishti/1.0 (inland fisheries "
                                       "water-quality research)",
                         "Content-Type": "application/x-www-form-urlencoded"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except Exception as e:
            last = e
            print("[waterbodies] %s failed: %s" % (url.split("/")[2], e),
                  flush=True)
            time.sleep(2)
    raise RuntimeError("every Overpass mirror failed; last error: %s" % last)


def _fetch_places(bbox):
    """Settlement nodes in the district, for naming unnamed water bodies.

    A failure here is not fatal. Losing the derived labels costs legibility;
    losing the inventory costs the feature, and the inventory is already in
    hand by the time this runs.
    """
    w, s, e, n = bbox
    try:
        js = _overpass(PLACES_QUERY.format(w=w, s=s, e=e, n=n), timeout=180)
    except Exception as exc:                                  # pragma: no cover
        print("[waterbodies] places lookup failed, labels will fall back to "
              "coordinates: %s" % exc, flush=True)
        return []
    out = []
    for el in js.get("elements") or []:
        tags = el.get("tags") or {}
        nm = tags.get("name:en") or tags.get("name")
        if nm and el.get("lon") is not None:
            out.append((float(el["lon"]), float(el["lat"]), nm,
                        tags.get("place")))
    return out


def _nearest_place(lon, lat, places):
    """(name, km) of the closest settlement, or (None, None)."""
    if not places:
        return None, None
    k = math.cos(math.radians(lat))
    best, best_d2 = None, None
    for plon, plat, nm, _kind in places:
        dx = (plon - lon) * k
        dy = plat - lat
        d2 = dx * dx + dy * dy
        if best_d2 is None or d2 < best_d2:
            best, best_d2 = nm, d2
    km = math.sqrt(best_d2) * 111.32
    return (best, round(km, 2)) if km <= MAX_LOCALITY_KM else (None, None)


def _centroid(ring):
    """Mean vertex position. Good enough to pick the nearest village."""
    n = max(len(ring) - 1, 1)          # the ring repeats its first point
    return (sum(p[0] for p in ring[:n]) / n,
            sum(p[1] for p in ring[:n]) / n)


def _display_label(name, named, kind, locality, lon, lat):
    """What to call this water body in a list a human has to scan."""
    if named:
        return name
    what = KIND_LABEL.get(kind, "Water body")
    if locality:
        return "%s near %s" % (what, locality)
    return "%s at %.3f\u00b0N, %.3f\u00b0E" % (what, lat, lon)


def _ring_area_m2(ring):
    """Spherical polygon area, m2. Good to a fraction of a percent at this size.

    Uses the shoelace formula on a local equirectangular projection about the
    ring's own centroid, which avoids pulling in pyproj for what is a few
    lines of arithmetic.
    """
    import math
    if len(ring) < 4:
        return 0.0
    lat0 = sum(p[1] for p in ring) / len(ring)
    k = math.cos(math.radians(lat0))
    xs = [p[0] * 111320.0 * k for p in ring]
    ys = [p[1] * 110540.0 for p in ring]
    a = 0.0
    for i in range(len(ring) - 1):
        a += xs[i] * ys[i + 1] - xs[i + 1] * ys[i]
    return abs(a) / 2.0


def _bbox_of(ring):
    xs = [p[0] for p in ring]
    ys = [p[1] for p in ring]
    return [min(xs), min(ys), max(xs), max(ys)]


def _name_of(tags):
    """A human name, preferring Gujarati-aware tags, else a descriptive one."""
    for key in ("name:en", "name", "name:gu", "alt_name", "official_name"):
        v = (tags or {}).get(key)
        if v:
            return v.strip()
    kind = (tags or {}).get("water") or (tags or {}).get("landuse") or "water body"
    return "unnamed %s" % kind.replace("_", " ")


def fetch_district(key, force=False):
    """All water bodies in a district, as a GeoJSON FeatureCollection.

    Cached to data/<key>_waterbodies.geojson. Overpass is slow and
    rate-limited and the inventory changes on the scale of months, so a cache
    is correct here rather than merely convenient.
    """
    d = DISTRICTS.get(key)
    if not d:
        raise KeyError("unknown district %r; have %s"
                       % (key, ", ".join(sorted(DISTRICTS))))
    path = paths.ensure("%s_waterbodies.geojson" % key)
    if path.exists() and not force:
        return json.loads(path.read_text(encoding="utf-8"))

    w, s, e, n = d["bbox"]
    js = _overpass(OVERPASS_QUERY.format(w=w, s=s, e=e, n=n))
    places = _fetch_places(d["bbox"])

    feats = []
    seen = set()
    for el in js.get("elements") or []:
        tags = el.get("tags") or {}
        if tags.get("water") in EXCLUDE_WATER:
            continue

        rings = []
        if el.get("type") == "way":
            g = el.get("geometry") or []
            if len(g) >= 4:
                ring = [(p["lon"], p["lat"]) for p in g
                        if p.get("lon") is not None]
                if len(ring) >= 4 and ring[0] == ring[-1]:
                    rings = [ring]
        elif el.get("type") == "relation":
            # Outer members only. Inner rings (islands such as Kankaria's
            # Nagina Wadi) are dropped here, which slightly overstates area;
            # the water mask excludes the island anyway because it is land,
            # so the reported water area stays right.
            for m in el.get("members") or []:
                if m.get("role") != "outer":
                    continue
                g = m.get("geometry") or []
                ring = [(p["lon"], p["lat"]) for p in g
                        if p.get("lon") is not None]
                if len(ring) >= 4 and ring[0] == ring[-1]:
                    rings.append(ring)
        if not rings:
            continue

        for i, ring in enumerate(rings):
            area = _ring_area_m2(ring)
            if area < MIN_AREA_M2:
                continue
            fid = "osm_%s_%s_%d" % (el.get("type"), el.get("id"), i)
            if fid in seen:
                continue
            seen.add(fid)
            clon, clat = _centroid(ring)
            locality, locality_km = _nearest_place(clon, clat, places)
            nm = _name_of(tags)
            is_named = bool((tags or {}).get("name")
                            or (tags or {}).get("name:en"))
            kind = (tags.get("water") or tags.get("landuse")
                    or tags.get("natural") or "water")
            feats.append({
                "type": "Feature",
                "id": fid,
                "geometry": {"type": "Polygon",
                             "coordinates": [[list(p) for p in ring]]},
                "properties": {
                    "id": fid,
                    "name": nm,
                    "named": is_named,
                    # What to show a human. For a named lake this is the
                    # name; for the ~96% OSM has no name for it is derived
                    # from the nearest settlement, and `label_derived` says
                    # so, so nobody mistakes it for an official name.
                    "label": _display_label(nm, is_named, kind, locality,
                                            clon, clat),
                    "label_derived": not is_named,
                    "locality": locality,
                    "locality_km": locality_km,
                    "centroid": [round(clon, 6), round(clat, 6)],
                    "district": key,
                    "osm_type": el.get("type"),
                    "osm_id": el.get("id"),
                    "osm_url": "https://www.openstreetmap.org/%s/%s"
                               % (el.get("type"), el.get("id")),
                    "kind": kind,
                    "kind_label": KIND_LABEL.get(kind, "Water body"),
                    "tags": {k: v for k, v in (tags or {}).items()
                             if k in KEEP_TAGS},
                    "category": categorise(tags),
                    "area_m2": round(area, 1),
                    "area_ha": round(area / 10000.0, 3),
                    "bbox": _bbox_of(ring),
                    # Can Sentinel-2 say anything about it at all?
                    "assessable": area >= ASSESSABLE_AREA_M2,
                    "assessment_note": (
                        "at least 1 ha - interior pixels outnumber mixed edge "
                        "pixels, readings are reportable"
                        if area >= ASSESSABLE_AREA_M2 else
                        "under 1 ha - at 10 m resolution the mixed "
                        "water-and-bank edge dominates; readings are "
                        "indicative only and biased high"),
                    "source": "OpenStreetMap via Overpass",
                },
            })

    feats.sort(key=lambda f: -f["properties"]["area_m2"])
    fc = {
        "type": "FeatureCollection",
        "metadata": {
            "district": key,
            "label": d["label"],
            "fetched": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "source": "OpenStreetMap contributors, via Overpass API (ODbL)",
            "count": len(feats),
            "min_area_m2": MIN_AREA_M2,
            "completeness_caveat": (
                "OpenStreetMap coverage of named lakes in Gujarat is good and "
                "its coverage of small irrigation tanks is incomplete. This "
                "inventory is therefore a lower bound on the number of water "
                "bodies present. Supplementing it with the Bhuvan WBIS "
                "reference layer or a state irrigation inventory is the "
                "single highest-value data addition to this platform."),
        },
        "features": feats,
    }
    path.write_text(json.dumps(fc), encoding="utf-8")
    return fc


def load(key):
    """The cached inventory, fetching it if this is the first ask."""
    return fetch_district(key)


def standing(fc):
    """Just the standing water - the subject of this platform."""
    return [f for f in (fc.get("features") or [])
            if f["properties"].get("category") == "standing"]


def summary(fc):
    """Counts for the inventory screen.

    Reported for standing water, with flowing water counted separately rather
    than mixed in - see FLOWING_WATER for why that distinction is load-bearing.
    """
    feats = fc.get("features") or []
    still = standing(fc)
    flowing = [f for f in feats if f["properties"].get("category") == "flowing"]
    assessable = [f for f in still if f["properties"]["assessable"]]
    named = [f for f in still if f["properties"]["named"]]
    return {
        "standing_count": len(still),
        "flowing_count": len(flowing),
        "named": len(named),
        "assessable": len(assessable),
        "indicative_only": len(still) - len(assessable),
        "total_standing_area_ha": round(
            sum(f["properties"]["area_ha"] for f in still), 1),
        "largest_standing": [
            {"name": f["properties"]["name"],
             "area_ha": f["properties"]["area_ha"],
             "id": f["properties"]["id"],
             "named": f["properties"]["named"]}
            for f in still[:12]
        ],
    }
