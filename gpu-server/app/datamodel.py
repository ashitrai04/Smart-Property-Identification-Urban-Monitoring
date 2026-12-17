"""The department's GIS data model, and how our outputs are made to fit it.

Source: GIS-DATAMODEL/DATAMODEL.xlsx as issued with the SOP, two sheets -
`DATAMODEL` (two feature classes and their fields) and `LUCODE` (37 land-use
codes). This module is the single place that knows those names, types and
sizes, so that a change in the issued model is one edit here and not a hunt
through every task runner.

WHY A SEPARATE MODULE AND NOT JUST MORE COLUMNS
-----------------------------------------------
A result has two kinds of attribute on it and they answer to different
authorities:

  the department's fields   ZONE_ID, BLD_ID, PCL_ID, WARD_NO, TFLOR, ...
      Named, sized and typed by the issued model. An evaluator checks these
      against the spreadsheet, so they are spelled exactly as issued -
      uppercase, same order, truncated to the stated widths.

  our analytic fields       verdict, confidence, height_2022_m, lu_source, ...
      Things the SOP asks for that the data model has no column for. They
      travel alongside, in our own lowercase naming, and are never confused
      with the issued set.

`conform()` produces the first set alone, for handover. The task runners emit
both, so the map and the panels keep working.

WHAT THE DELIVERED DATA ACTUALLY LOOKS LIKE
-------------------------------------------
Measured on Buildings.shp (48,968 features) and BUILDINGS_FIELD_DATA.xls
(64,723 rows), because the issued model and the issued data do not fully
agree and the code has to handle the data, not the spec:

  * BLD_ID is 6 or 7 digits in the delivered data, not the 8 digits beginning
    with 2 that the model specifies. We do not rewrite theirs; we mint ours to
    the spec, from a reserved block (see `mint_bld_id`).
  * ZONE_ID and SUB_ZON_ID are the literal string "NA" in all 48,968 rows -
    the department has not zoned the city. Carried through as issued.
  * TIME_ST is empty in all 48,968 rows. The survey date is only recoverable
    from the field database's InsertDate (2017), so a survey-derived feature
    gets that, and a feature we detect gets the date of the imagery it came
    from, which is what the field means for us.
  * LU_CODE 12 is labelled "Recreational" in the issued table; 27 is "Forest".
    One delivered row carries code 27 with luse_det "Any Other", which is a
    keying slip for 37 - we map by the issued table and keep their LUSE_DET
    string verbatim, so the slip stays visible instead of being laundered.
"""
import datetime as _dt
import os

# ── the issued feature classes ───────────────────────────────────
# (name, type, size, description). `size` for Number is "precision,scale".
BUILDINGS = "Buildings"
MUNICIPAL_BOUNDARY = "Municipal_Boundary"
ROADS = "Road_Network"

#: How a road segment's own field names map onto the names the buildings
#: layer uses for the same thing. The two layers disagree - RD_ID against
#: ROAD_ID, RD_NAME against ROAD_NAME, WRD_ID against WARD_ID - and the
#: buildings model is the one being populated, so it wins.
ROAD_TO_BUILDING = {
    "RD_ID": "ROAD_ID", "ROAD_CODE": "ROAD_CODE", "RD_NAME": "ROAD_NAME",
    "WRD_ID": "WARD_ID", "LOCALITY": "LOCALITY", "LOC_CODE": "LOC_CODE",
}

SCHEMA = {
    BUILDINGS: {
        "feature_name": "BUILDING FOOTPRINT",
        "source": "Imagery/Field Survey",
        "geometry": "Polygon",
        "fields": [
            ("ZONE_ID", "String", "3", "As per Zone table"),
            ("SUB_ZON_ID", "String", "6", "Unique ID for Zone like SB01 for sub zone 1"),
            ("BLD_ID", "String", "8", "8 digit, first digit 2 and next seven for Building"),
            ("PCL_ID", "String", "15", "As per parcel Table"),
            ("LU_CODE", "String", "2", "As per PARCEL table"),
            ("LUSE_DET", "String", "254", "As per PARCEL table"),
            ("WARD_ID", "String", "4", "As per Ward table (Revenue Ward No)"),
            ("WARD_NO", "Number", "3,0", "Revenue Ward No"),
            ("ROAD_ID", "String", "10", "As per Road thematic layer"),
            ("ROAD_CODE", "String", "6", "Road code"),
            ("ROAD_NAME", "String", "60", "Road name as per Road thematic layer"),
            ("LOCALITY", "String", "60", ""),
            ("LOC_CODE", "String", "6", "Locality Code"),
            ("BUILD_NAME", "String", "254", "Building Name"),
            ("OLD_H_NO", "String", "100", "Existing House Number"),
            ("TFLOR", "Number", "2,0",
             "Total floors; ground and/or basement only is 1, Grd+1 is 2, "
             "max 99. Vacant plot is 0"),
            ("REMARKS", "String", "254", ""),
            ("ULB_CODE", "String", "4", "City Code from local ULB"),
            ("TIME_ST", "Date", "", "Date of survey (DD-Month-YYYY)"),
        ],
    },
    MUNICIPAL_BOUNDARY: {
        "feature_name": "MUNICIPAL BOUNDARY",
        "source": "ULB",
        "geometry": "Polygon",
        "fields": [
            ("MUN_ID", "String", "5", "Unique ID like MUN01"),
            ("ULB_CODE", "String", "4", "City Code from local ULB"),
            ("TN_NAME", "String", "25", "City/Town Name"),
            ("DIS_NAME", "String", "25", "District name"),
            ("MUN_AREA", "Number", "8,2", "Boundary area in sq km, GIS calculated"),
            ("TIME_ST", "Date", "", "Date of final delineation (DD-Month-YYYY)"),
        ],
    },
    # Not in DATAMODEL.xlsx, which issues two feature classes. This one is
    # read off Road_Network.shp as delivered - 14,284 segments - because the
    # buildings model points at it ("ROAD_ID: as per Road thematic layer") and
    # every one of the 10,063 ROAD_IDs on the buildings layer resolves in it.
    # Sizes follow the delivered .dbf, so a road we write back is the same
    # shape as a road they sent. If a road sheet is issued later, replace this
    # with it rather than reconciling the two by hand.
    ROADS: {
        "feature_name": "ROAD NETWORK",
        "source": "ULB (as delivered; not in DATAMODEL.xlsx)",
        "geometry": "Polyline",
        "fields": [
            ("RD_ID", "String", "10", "Unique road segment id"),
            ("ROAD_CODE", "String", "6", "Road code"),
            ("WRD_ID", "String", "4", "Revenue ward the segment lies in"),
            ("RD_NAME", "String", "60", "Road name"),
            ("RD_TYPE", "String", "2", "Road class, 01-05"),
            ("RD_LEN", "Number", "10,2", "Segment length in metres"),
            ("MTD_BY", "String", "10", "Maintained by: NHAI, R&B, Other"),
            ("CON_MAT", "String", "10", "Surface: Asphalt, Concrete, WBM, Any Other"),
            ("REMARKS", "String", "254", ""),
            ("LOCALITY", "String", "60", ""),
            ("LOC_CODE", "String", "6", "Locality Code"),
            ("CW_WD", "Number", "6,2", "Carriageway width in metres"),
            ("ROW_WD", "Number", "6,2", "Right-of-way width in metres"),
            ("FPAT_STAT", "String", "3", "Footpath present: YES/NO"),
            ("MDN_STAT", "String", "3", "Median present: YES/NO"),
            ("ULB_CODE", "String", "4", "City Code from local ULB"),
            ("TIME_ST", "Date", "", "Date of survey (DD-Month-YYYY)"),
        ],
    },
}

FIELDS = {k: [f[0] for f in v["fields"]] for k, v in SCHEMA.items()}
_SPEC = {k: {f[0]: f for f in v["fields"]} for k, v in SCHEMA.items()}


# ── the issued land-use table ────────────────────────────────────
LU_NAME = {
    "01": "Residential", "02": "Commercial", "03": "Industrial",
    "04": "Private Vacant Plot", "05": "Open Land", "06": "Agriculture Land",
    "07": "Mix (Resd + Com)", "08": "Mix (Resd + Ind)", "09": "Mix (Com + Ind)",
    "10": "Educational", "11": "Religious", "12": "Recreational",
    "13": "Riparian", "14": "Garden/Park", "15": "Historical Monuments",
    "16": "Parking Space", "17": "Bus Stand/Taxi Stand/Auto Stand/Airport",
    "18": "Dense Tree Area", "19": "Health Services", "20": "Community Toilet",
    "21": "Public Toilet", "22": "Cremation Ground", "23": "Graveyard",
    "24": "Electric Sub Station", "25": "Market", "26": "Hawkers Zone",
    "27": "Forest", "28": "State Govt. Properties(Building/Plot)",
    "29": "Central Govt. Properties (Building/Vacant Land)",
    "30": "Water Bodies (Ponds/Lake/River/Reservoir etc.)", "31": "Green Belt",
    "32": "Municipal Asset (Building/Vacant Land)", "33": "Landfill site",
    "34": "Railway Properties (Buildings/Land)",
    "35": "Financial Services (ATMs/Banks)",
    "36": "Emergency Services (Fire Stations)", "37": "Any other",
}

# Reportable grouping. The issued table has 37 codes and a ward report with 37
# rows tells nobody anything, so these collapse to classes an officer acts on.
# Every code is present: a code with no entry here would silently become
# "other", and silence is how a mis-keyed code survives a review.
LU_CLASS = {
    "01": "residential",
    "02": "commercial",
    "03": "industrial",
    "04": "vacant", "05": "vacant", "06": "agriculture",
    "07": "mixed", "08": "mixed", "09": "mixed",
    "10": "educational",
    "11": "religious",
    "12": "recreational",
    "13": "water", "30": "water",
    "14": "open_space", "18": "open_space", "27": "open_space", "31": "open_space",
    "15": "heritage",
    "16": "parking",
    "17": "transport", "34": "transport",
    "19": "health",
    "20": "civic_amenity", "21": "civic_amenity", "22": "civic_amenity",
    "23": "civic_amenity", "24": "civic_amenity", "25": "civic_amenity",
    "26": "civic_amenity", "33": "civic_amenity", "36": "civic_amenity",
    "28": "government", "29": "government", "32": "government",
    "35": "banking",
    "37": "other",
}

#: Land-use codes whose features are not buildings. A detector that has just
#: found a roof should never inherit one of these from a neighbour.
LU_NON_BUILDING = {"04", "05", "06", "13", "14", "16", "18", "27", "30", "31"}


def lu_class(code, default="unknown"):
    """Reportable class for an issued land-use code."""
    if code is None:
        return default
    return LU_CLASS.get(str(code).strip().zfill(2), "other")


def lu_name(code, default=""):
    if code is None:
        return default
    return LU_NAME.get(str(code).strip().zfill(2), default)


# ── pilot constants, from the issued Municipal_Boundary ──────────
ULB_CODE = os.environ.get("DM_ULB_CODE", "1035")
TOWN_NAME = os.environ.get("DM_TOWN_NAME", "ONGOLE")
DISTRICT_NAME = os.environ.get("DM_DISTRICT_NAME", "PRAKASAM")
MUN_ID = os.environ.get("DM_MUN_ID", "MUN35")

#: Where minted building ids start. The delivered survey ids run to seven
#: digits and never reach 9,000,000, so prefixing 2 to this block gives the
#: 8-digit, leading-2 id the model asks for with no chance of colliding with
#: an id the department has already issued.
MINT_BASE = 9000000


def mint_bld_id(n):
    """The nth AI-detected building, as a model-conformant BLD_ID."""
    v = MINT_BASE + int(n)
    if v > 9999999:
        raise ValueError("minted building ids exhausted for this run")
    return "2%07d" % v


def is_minted(bld_id):
    s = str(bld_id or "")
    return len(s) == 8 and s[0] == "2" and s[1:].isdigit() and int(s[1:]) >= MINT_BASE


# ── coercion to the issued types ─────────────────────────────────
_MONTHS = ("January", "February", "March", "April", "May", "June", "July",
           "August", "September", "October", "November", "December")


def fmt_date(d):
    """DD-Month-YYYY, the format the model names for TIME_ST."""
    if d is None or d == "":
        return None
    # A missing value arrives as NaN from pandas as often as it arrives as
    # None. Without this the fall-through at the bottom returned the string
    # "nan", which an evaluator reads as a date we invented.
    if isinstance(d, float) and d != d:
        return None
    if str(d).strip().lower() in ("nan", "nat", "none"):
        return None
    if isinstance(d, str):
        s = d.strip()
        if not s:
            return None
        for fmt in ("%Y-%m-%d", "%Y-%m-%d %H:%M:%S", "%d-%m-%Y", "%d/%m/%Y"):
            try:
                d = _dt.datetime.strptime(s[:len(fmt) + 2].strip(), fmt)
                break
            except ValueError:
                continue
        else:
            return s          # already formatted, or something we should not mangle
    if isinstance(d, _dt.datetime):
        d = d.date()
    if isinstance(d, _dt.date):
        return "%02d-%s-%04d" % (d.day, _MONTHS[d.month - 1], d.year)
    return str(d)


def _coerce(value, spec):
    """One value, to the issued type and width. Over-long strings are cut."""
    _, kind, size, _ = spec
    if value is None:
        return None
    if kind == "Date":
        return fmt_date(value)
    if kind == "Number":
        try:
            f = float(value)
        except (TypeError, ValueError):
            return None
        if f != f:                      # NaN
            return None
        scale = int(size.split(",")[1]) if "," in size else 0
        return int(round(f)) if scale == 0 else round(f, scale)
    s = str(value)
    if s.strip() == "" or s.lower() == "nan":
        return None
    width = int(size) if size else 0
    return s[:width] if width and len(s) > width else s


def coerce_record(rec, layer=BUILDINGS):
    """A dict of issued fields only, each coerced, in the issued order."""
    spec = _SPEC[layer]
    return {name: _coerce(rec.get(name), spec[name]) for name in FIELDS[layer]}


def conform(gdf, layer=BUILDINGS, keep=()):
    """Return `gdf` carrying exactly the issued fields, in the issued order.

    Columns are matched case-insensitively, so a frame that happens to use the
    survey's lowercase spelling needs no renaming first. `keep` names extra
    columns to retain after the issued ones - use it for a working copy, never
    for the handover file.
    """
    import pandas as pd

    lower = {str(c).lower(): c for c in gdf.columns}
    out = gdf[[gdf.geometry.name]].copy()
    spec = _SPEC[layer]
    for name in FIELDS[layer]:
        src = lower.get(name.lower())
        col = gdf[src] if src is not None else pd.Series([None] * len(gdf), index=gdf.index)
        out[name] = [_coerce(v, spec[name]) for v in col]
        # An issued integer field must not become 36.0 because twelve of the
        # 133 rows have no ward. A plain numpy int column cannot hold a gap,
        # so pandas promotes it to float; the nullable Int64 type holds both,
        # and pyogrio writes it to the .dbf and to GeoPackage as an integer.
        _, kind, size, _ = spec[name]
        if kind == "Number" and ("," not in size or size.endswith(",0")):
            # A gap arrives as None from _coerce, but pandas has already
            # turned the column to float64 by the time it is read back, so
            # the gap is NaN by now. Missing that was enough to send the
            # whole column down the except branch and out to the .dbf as a
            # Real field - the bug this comment exists to stop coming back.
            try:
                out[name] = pd.array(
                    [None if v is None or v != v else int(v)
                     for v in out[name]],
                    dtype="Int64")
            except (TypeError, ValueError):
                pass
    for extra in keep:
        src = lower.get(str(extra).lower())
        if src is not None:
            out[extra] = gdf[src]
    cols = FIELDS[layer] + [c for c in keep if c in out.columns]
    return out[cols + [gdf.geometry.name]]


#: Values the delivered data uses where an identifier does not exist.
#: Measured on Buildings.shp before this was written: 889 of the 48,968
#: surveyed rows carry bld_id "0", and 879 of those carry pcl_id "0" as well -
#: the same block whose build_name is one restaurant's name repeated. So "0"
#: in an id field is a blank, not an id, and inheriting it would hand the
#: department 889 footprints that all claim to be building number zero.
#:
#: Applied only to BLD_ID and PCL_ID. ZONE_ID and SUB_ZON_ID are "NA" in all
#: 48,968 rows, and that is echoed back as delivered: "NA" reads as not
#: available and asserts nothing false, while "0" reads as an identifier.
PLACEHOLDER_ID = {"", "0", "0.0", "NA", "N/A", "NONE", "NULL", "-", "--", "NIL"}


def is_placeholder_id(v):
    """True when an identifier field is really empty."""
    if v is None:
        return True
    if isinstance(v, float) and v != v:
        return True
    return str(v).strip().upper() in PLACEHOLDER_ID


def validate(gdf, layer=BUILDINGS):
    """Describe where a frame departs from the issued model. Never raises.

    Returns a list of plain sentences. An empty list means conformant. This is
    reported with the result rather than enforced, because a missing WARD_NO on
    a building we found outside every surveyed block is a fact about the data,
    not a bug to be papered over with a zero.
    """
    import pandas as pd

    notes = []
    lower = {str(c).lower(): c for c in gdf.columns}
    for name, kind, size, _ in SCHEMA[layer]["fields"]:
        src = lower.get(name.lower())
        if src is None:
            notes.append("%s: absent" % name)
            continue
        s = gdf[src]
        missing = int(s.isna().sum()) + int((s.astype(str).str.strip() == "").sum())
        if missing:
            notes.append("%s: %d of %d features have no value"
                         % (name, missing, len(gdf)))
        if kind == "String" and size:
            over = int((s.dropna().astype(str).str.len() > int(size)).sum())
            if over:
                notes.append("%s: %d values longer than %s characters"
                             % (name, over, size))
        if kind == "Number":
            bad = int(pd.to_numeric(s, errors="coerce").isna().sum() - s.isna().sum())
            if bad > 0:
                notes.append("%s: %d values are not numeric" % (name, bad))
    # An identifier that repeats is worth saying out loud, because the
    # delivered survey does repeat: 449 bld_id values cover 1,265 of its rows,
    # one of them 24 times. A handover that inherits those inherits the
    # repetition, and a reader should hear it from us first.
    key = {BUILDINGS: "BLD_ID", ROADS: "RD_ID"}.get(layer)
    if key and key.lower() in lower:
        k = gdf[lower[key.lower()]].dropna().astype(str)
        k = k[k.str.strip() != ""]
        dup = len(k) - k.nunique()
        if dup and layer == BUILDINGS:
            notes.append("%s: %d features share an identifier with another"
                         % (key, dup))
        elif dup:
            # On a road layer RD_ID is a reference to a recorded segment, not
            # this feature's own identity, and an extracted corridor is cut
            # at its own junctions rather than at the ULB's - so several of
            # our lines legitimately point at one record. Saying "features
            # share an identifier" here would read as a defect.
            notes.append("RD_ID: %d features reference a recorded segment "
                         "that another feature also references - an extracted "
                         "corridor is split at its own junctions, so more than "
                         "one line can lie on one recorded segment" % dup)
    if layer == BUILDINGS and "LU_CODE" in gdf.columns:
        unknown = sorted(set(str(v).zfill(2) for v in gdf["LU_CODE"].dropna().unique())
                         - set(LU_NAME))
        if unknown:
            notes.append("LU_CODE: %s not in the issued land-use table"
                         % ", ".join(unknown))
    return notes


# ── attributing a building the detector found ────────────────────
#: Fields that belong to *where a building is* rather than to the building
#: itself, so the surveyed buildings around it can speak for them. Used only
#: when the footprint matches no surveyed record.
NEIGHBOURHOOD = ("ZONE_ID", "SUB_ZON_ID", "WARD_ID", "WARD_NO", "ROAD_ID",
                 "ROAD_CODE", "ROAD_NAME", "LOCALITY", "LOC_CODE")

#: Fields that belong to one building and to no other. Taken only from a
#: surveyed record the footprint actually matches, never from a neighbour.
IDENTITY = ("BLD_ID", "PCL_ID", "LU_CODE", "LUSE_DET", "BUILD_NAME",
            "OLD_H_NO", "TFLOR", "REMARKS")

#: Share of the smaller of the two footprints that must be common before a
#: detection and a surveyed record are called the same building.
MATCH_OVERLAP = float(os.environ.get("DM_MATCH_OVERLAP", "0.5"))

#: Below the bar above but above this one, the two overlap too much to call
#: them different buildings and too little to call them the same.
#:
#: The three-way split exists because the two errors here are not equal. The
#: unrecorded list is the one an officer may act on, so a surveyed building
#: that the detector drew slightly differently must not land in it: the 2017
#: footprints were drawn by hand against older imagery, and a small house
#: redrawn two metres off can share well under half its area with its own
#: record. Saying "overlaps a record, not conclusively the same building" is
#: the true statement, and it keeps the actionable list clean.
PARTIAL_OVERLAP = float(os.environ.get("DM_PARTIAL_OVERLAP", "0.25"))

MATCHED = "matched to the 2017 survey record"
PARTIAL = "overlaps a survey record but not closely enough to be sure"
UNRECORDED = "no surveyed building at this footprint"


#: How far a building may be from a road segment and still be said to be on
#: it. Ongole's blocks are deep, so this is generous; beyond it the road
#: fields are left empty rather than filled from a road nobody would say the
#: building fronts onto.
ROAD_SNAP_M = float(os.environ.get("DM_ROAD_SNAP_M", "80"))


def assign_roads(gdf, roads, snap_m=None):
    """ROAD_ID, ROAD_CODE, ROAD_NAME (and locality) from the nearest segment.

    The issued buildings model says ROAD_ID is "as per Road thematic layer",
    and every one of the 10,063 road ids on the delivered buildings layer
    resolves in the delivered road network - so the road layer is the
    authority here, and the nearest segment is a far better answer than a
    vote among neighbouring buildings. Returns a DataFrame of the building
    model's field names, indexed like `gdf`.
    """
    import pandas as pd

    cols = list(ROAD_TO_BUILDING.values()) + ["road_distance_m"]
    out = pd.DataFrame(index=gdf.index, columns=cols, dtype=object)
    if roads is None or not len(roads) or not len(gdf):
        return out
    snap = ROAD_SNAP_M if snap_m is None else float(snap_m)
    if roads.crs is not None and gdf.crs is not None and roads.crs != gdf.crs:
        roads = roads.to_crs(gdf.crs)
    rlower = {str(c).lower(): c for c in roads.columns}
    have = {src: dst for src, dst in ROAD_TO_BUILDING.items()
            if src.lower() in rlower}
    if not have:
        return out

    pts = gdf.geometry.representative_point()
    try:
        idx, dist = roads.sindex.nearest(pts, return_all=False,
                                         return_distance=True, max_distance=snap)
    except TypeError:
        # Older geopandas: no max_distance. Take the nearest and filter after.
        idx, dist = roads.sindex.nearest(pts, return_all=False, return_distance=True)
    for pos, row_i in enumerate(idx[0]):
        d = float(dist[pos])
        if d > snap:
            continue
        seg = roads.iloc[int(idx[1][pos])]
        tgt = gdf.index[int(row_i)]
        for src, dst in have.items():
            v = seg[rlower[src.lower()]]
            if v is not None and str(v).strip() and str(v) != "nan":
                out.at[tgt, dst] = v
        out.at[tgt, "road_distance_m"] = round(d, 2)
    return out


def attributes_for_detected(new_gdf, survey, radius_m=60.0, estates=None,
                            source_date=None, mint_from=0, roads=None):
    """Issued attributes for footprints a detector produced.

    Two cases, and keeping them apart is the whole point of this function.

    A footprint that overlaps a surveyed building *is* that building seen
    again, so it inherits that record whole - BLD_ID, PCL_ID, the house
    number, the recorded use and the recorded floor count - and the pair can
    then be compared, which is what the SOP's existing-versus-AI table asks
    for. `area_delta_m2` is that comparison for footprint size.

    A footprint that matches nothing is a building the record does not have.
    It gets a minted BLD_ID, administrative fields voted from the surveyed
    buildings within `radius_m`, and an empty PCL_ID - because a parcel id
    copied from a neighbour would assert that two buildings share a parcel,
    which is exactly the sort of claim this project exists to test rather
    than to manufacture.

    Returns a DataFrame indexed like `new_gdf`, carrying the issued fields
    plus `record_match`, `matched_bld_id`, `area_m2_recorded`,
    `area_delta_m2`, `lu_class`, `lu_source` and `attr_source`.
    """
    from collections import Counter

    import pandas as pd

    cols = (list(FIELDS[BUILDINGS]) +
            ["record_match", "match_overlap", "matched_bld_id",
             "area_m2_recorded", "area_delta_m2", "lu_class", "lu_source",
             "attr_source", "road_distance_m", "ulb_name", "source_date"])
    out = pd.DataFrame(index=new_gdf.index, columns=cols, dtype=object)
    out["ULB_CODE"] = ULB_CODE
    out["ulb_name"] = TOWN_NAME
    out["record_match"] = UNRECORDED
    out["lu_class"] = "unknown"
    out["lu_source"] = "none"
    out["attr_source"] = "none"
    if source_date is not None:
        out["TIME_ST"] = fmt_date(source_date)
        # The date of the imagery this footprint was found on, kept apart
        # from TIME_ST on purpose. TIME_ST is the issued field "date of
        # survey", and for a footprint that matches a surveyed record it is
        # overwritten below with that record's survey date - which is correct
        # for the issued field and wrong for the SOP's "Source Date / imagery
        # metadata" row. Read as the source date, TIME_ST said a change seen
        # between 2017 and 2026 was sourced from February 2018.
        out["source_date"] = fmt_date(source_date)
    if not len(new_gdf):
        return out

    minted = mint_from
    for n, i in enumerate(new_gdf.index):
        out.at[i, "BLD_ID"] = mint_bld_id(minted + n)
    minted += len(new_gdf)

    if survey is None or not len(survey):
        _apply_roads(out, new_gdf, roads)
        _estate_use(out, new_gdf, estates)
        return out

    if survey.crs is not None and new_gdf.crs is not None and survey.crs != new_gdf.crs:
        survey = survey.to_crs(new_gdf.crs)
    lower = {str(c).lower(): c for c in survey.columns}
    tree = survey.sindex
    pts = new_gdf.geometry.representative_point()

    def sval(row, field):
        src = lower.get(field.lower())
        if src is None:
            return None
        v = row[src]
        return None if v is None or (isinstance(v, float) and v != v) else v

    for i, geom in zip(new_gdf.index, new_gdf.geometry):
        hits = list(tree.query(geom, predicate="intersects"))
        best, best_share = None, 0.0
        for h in hits:
            s = survey.iloc[h]
            try:
                inter = geom.intersection(s.geometry).area
            except Exception:
                continue
            smaller = min(geom.area, s.geometry.area) or 1.0
            share = inter / smaller
            if share > best_share:
                best, best_share = s, share

        if best is not None:
            out.at[i, "match_overlap"] = round(best_share, 3)

        if best is not None and best_share >= MATCH_OVERLAP:
            blank_id = False
            for f in IDENTITY + NEIGHBOURHOOD:
                v = sval(best, f)
                if v is None:
                    continue
                if f in ("BLD_ID", "PCL_ID") and is_placeholder_id(v):
                    # The surveyed record has no identifier here. Keep the
                    # minted BLD_ID and leave PCL_ID empty rather than copy a
                    # "0" that would collide with 888 others.
                    blank_id = True
                    continue
                out.at[i, f] = v
            rec_area = sval(best, "area_m2_2017")
            if rec_area is None:
                try:
                    rec_area = float(best.geometry.area)
                except Exception:
                    rec_area = None
            if rec_area is not None:
                out.at[i, "area_m2_recorded"] = round(float(rec_area), 2)
                out.at[i, "area_delta_m2"] = round(geom.area - float(rec_area), 2)
            out.at[i, "record_match"] = MATCHED
            mb = sval(best, "bld_id")
            out.at[i, "matched_bld_id"] = None if is_placeholder_id(mb) else mb
            out.at[i, "attr_source"] = (
                "from the surveyed record, %.0f%% of the footprint in common"
                % (100 * best_share))
            if blank_id:
                out.at[i, "attr_source"] += (
                    "; that record carries no building or parcel number, so "
                    "BLD_ID here is one the platform minted")
            code = sval(best, "lu_code")
            if code is not None:
                out.at[i, "lu_class"] = lu_class(code)
                out.at[i, "lu_source"] = "recorded in the 2017 survey"
            if sval(best, "time_st") is not None:
                out.at[i, "TIME_ST"] = fmt_date(sval(best, "time_st"))
            continue

        # Not conclusively the same building. Where it still overlaps a record
        # appreciably, say so and name the record, so a reviewer can open the
        # pair - but claim none of that record's identity fields, and keep it
        # out of the unrecorded list an officer may act on.
        if best is not None and best_share >= PARTIAL_OVERLAP:
            out.at[i, "record_match"] = PARTIAL
            mb = sval(best, "bld_id")
            out.at[i, "matched_bld_id"] = None if is_placeholder_id(mb) else mb

        # Vote the administrative fields from the neighbours, and take nothing
        # that would name this particular building.
        near = list(tree.query(pts.loc[i].buffer(radius_m), predicate="intersects"))
        if not near:
            continue
        rows = survey.iloc[near]
        for f in NEIGHBOURHOOD:
            src = lower.get(f.lower())
            if src is None:
                continue
            vals = [v for v in rows[src].tolist()
                    if v is not None and str(v).strip() and str(v) != "nan"]
            if vals:
                out.at[i, f] = Counter(vals).most_common(1)[0][0]
        out.at[i, "attr_source"] = (
            "ward, locality and road voted from %d surveyed building(s) "
            "within %.0f m" % (len(near), radius_m))

        # Use is inferred the same way, but only from codes that can describe
        # a building: a roof sitting next to three vacant plots is not vacant.
        csrc = lower.get("lu_code")
        if csrc is not None:
            codes = [str(v).zfill(2) for v in rows[csrc].tolist()
                     if v is not None and str(v).strip()]
            codes = [c for c in codes if c not in LU_NON_BUILDING]
            if codes:
                code, n = Counter(codes).most_common(1)[0]
                out.at[i, "LU_CODE"] = code
                out.at[i, "LUSE_DET"] = LU_NAME.get(code, "")
                out.at[i, "lu_class"] = lu_class(code)
                out.at[i, "lu_source"] = (
                    "commonest use among %d surveyed building(s) within %.0f m"
                    % (n, radius_m))

    _apply_roads(out, new_gdf, roads)
    _estate_use(out, new_gdf, estates)
    return out


def _apply_roads(out, new_gdf, roads):
    """Fill the road fields from the road layer, where nothing fills them yet.

    A footprint that matched a surveyed record already carries the road id the
    ULB recorded for it, and that is a better answer than geometry: the
    surveyor stood there. So this only speaks where the record is silent.
    """
    if roads is None or not len(roads):
        return
    r = assign_roads(new_gdf, roads)
    for i in new_gdf.index:
        for dst in ROAD_TO_BUILDING.values():
            if out.at[i, dst] in (None, "") and r.at[i, dst] is not None:
                out.at[i, dst] = r.at[i, dst]
        if r.at[i, "road_distance_m"] is not None:
            out.at[i, "road_distance_m"] = r.at[i, "road_distance_m"]


def _estate_use(out, new_gdf, estates):
    """A notified industrial estate outranks a vote among neighbours.

    The estate is a statement about the land, recorded by the ULB; the vote is
    a guess. Only applied where the row is not already speaking for a surveyed
    record, because the survey's own code for a building inside an estate is
    still the better authority on that building.
    """
    if estates is None or not len(estates) or not len(new_gdf):
        return
    try:
        if estates.crs is not None and new_gdf.crs is not None and estates.crs != new_gdf.crs:
            estates = estates.to_crs(new_gdf.crs)
        shape = (estates.geometry.union_all() if hasattr(estates.geometry, "union_all")
                 else estates.geometry.unary_union)
        inside = new_gdf.geometry.representative_point().within(shape)
    except Exception:
        return
    for i in new_gdf.index[inside.values]:
        if out.at[i, "record_match"] == MATCHED:
            continue
        out.at[i, "LU_CODE"] = "03"
        out.at[i, "LUSE_DET"] = LU_NAME["03"]
        out.at[i, "lu_class"] = "industrial"
        out.at[i, "lu_source"] = "inside a notified industrial estate"


# ── attributing anything else the models find ─────────────────────
#
# The SOP's attribute table (section 6, "Automated Geometry Attribute
# Assignment") is written for a building, but five of its sixteen rows are
# true of *any* feature at a location: ULB, Ward, Locality, Source Date and
# the Parcel the feature sits on. A land-cover patch, a water body, an open
# plot and a stretch of road damage each sit in a ward and a locality, and
# the platform knew all four and said none of them, because the only
# attributor here was the building one - and a building attributor cannot be
# pointed at a pond: it would mint it a BLD_ID.
#
# So this is the building attributor with the identity half removed. It fills
# where-it-is and nothing else. Nothing here invents an id.

#: The "where is this" fields: true of any feature at this location, whatever
#: the feature is. Deliberately NEIGHBOURHOOD, the same set the building
#: attributor is willing to vote from neighbours - these are exactly the
#: fields that describe a place rather than a building.
PLACE_FIELDS = NEIGHBOURHOOD


def attributes_for_place(gdf, survey, radius_m=60.0, roads=None,
                         source_date=None):
    """Where each feature is, in the department's field names.

    Returns a DataFrame indexed like `gdf` carrying ULB_CODE, the ward,
    locality and road fields, TIME_ST, and `place_source` saying how the ward
    was arrived at - so a reader can tell a ward read off a boundary from one
    voted among neighbours.

    Never BLD_ID, never PCL_ID, never a land use. Those name a building or
    make a claim about a parcel, and this function is called for features
    that are not buildings: a minted id on a pond would be a fabricated
    record, and the whole point of the data model here is that a detected
    feature can be checked against the books.

    `survey` is the surveyed buildings layer, used only as a gazetteer: the
    ward and locality of the buildings nearest a feature are the ward and
    locality of that feature. That is a weaker statement than a ward boundary
    would give, and `place_source` says so rather than implying otherwise.

    Never raises - a missing ward must not cost a job its geometry.
    """
    from collections import Counter

    import pandas as pd

    cols = list(PLACE_FIELDS) + ["ULB_CODE", "TIME_ST", "ulb_name",
                                 "source_date", "place_source"]
    out = pd.DataFrame(index=gdf.index, columns=cols, dtype=object)
    out["ULB_CODE"] = ULB_CODE
    out["ulb_name"] = TOWN_NAME
    out["place_source"] = "not established"
    if source_date is not None:
        out["TIME_ST"] = fmt_date(source_date)
        out["source_date"] = fmt_date(source_date)
    if not len(gdf):
        return out

    try:
        if survey is not None and len(survey):
            sv = survey
            if (sv.crs is not None and gdf.crs is not None
                    and sv.crs != gdf.crs):
                sv = sv.to_crs(gdf.crs)
            lower = {str(c).lower(): c for c in sv.columns}
            tree = sv.sindex
            pts = gdf.geometry.representative_point()
            for i in gdf.index:
                near = list(tree.query(pts.loc[i].buffer(radius_m),
                                       predicate="intersects"))
                if not near:
                    out.at[i, "place_source"] = (
                        "no surveyed building within %.0f m to read a ward from"
                        % radius_m)
                    continue
                rows = sv.iloc[near]
                for f in PLACE_FIELDS:
                    src = lower.get(f.lower())
                    if src is None:
                        continue
                    vals = [v for v in rows[src].tolist()
                            if v is not None and str(v).strip()
                            and str(v) != "nan"]
                    if vals:
                        out.at[i, f] = Counter(vals).most_common(1)[0][0]
                out.at[i, "place_source"] = (
                    "ward and locality of the %d surveyed building(s) within "
                    "%.0f m" % (len(near), radius_m))
    except Exception as e:                                       # noqa: BLE001
        print("[place] ward lookup skipped: %s" % e, flush=True)

    # The road fields, from the road layer, wherever the vote left them empty.
    # Same precedence as the building attributor: geometry speaks only where
    # the record is silent.
    try:
        if roads is not None and len(roads):
            r = assign_roads(gdf, roads)
            for i in gdf.index:
                for dst in ROAD_TO_BUILDING.values():
                    if dst in out.columns and out.at[i, dst] in (None, ""):
                        if r.at[i, dst] is not None:
                            out.at[i, dst] = r.at[i, dst]
    except Exception as e:                                       # noqa: BLE001
        print("[place] road lookup skipped: %s" % e, flush=True)

    return out


# ── road alignment: a detected corridor against the delivered network ──
#
# The buildings model names the road layer as an authority ("ROAD_ID: as per
# Road thematic layer"), so a road we extract should answer in the same
# vocabulary: which recorded segment is this, and how does what we measured
# compare with what is on the books.
#
# Measured on the delivered layer (14,284 segments, 886.9 km) before any of
# this was written, because it decides what a width comparison can honestly
# say:
#   * ROW_WD (right of way) is filled on every segment, 1-121 m.
#   * CW_WD (carriageway) is 0 on 12,952 of them - and not at random. It is
#     recorded on exactly the 1,332 segments of classes 01, 02 and 05, the
#     R&B and NHAI roads. Every ULB street (class 04, 759 km of the 887) has
#     a right of way and no carriageway width.
#   * CW_WD never exceeds ROW_WD anywhere, so the two are consistent.
# So the comparison runs against CW_WD where there is one and against ROW_WD
# otherwise, and says which of the two it used. They do not mean the same
# thing: a surface narrower than its right of way is ordinary (the ROW
# includes the margins), while a surface narrower than its recorded
# carriageway is a finding.
#: Fields copied from the matched segment onto a detected road.
#:
#: Thirteen of the delivered layer's seventeen. ULB_CODE and TIME_ST are set
#: by this module rather than copied. The remaining two, RD_LEN and REMARKS,
#: are deliberately NOT copied: the road task writes the length it measured
#: into RD_LEN and its own provenance into REMARKS, and those describe the
#: geometry actually being delivered, which is what the issued field means.
#: Overwriting them with the record's values would replace a measurement with
#: a different road's figure under the same name. The record's own length and
#: remark leave here as `length_recorded_m` and `remarks_recorded`, beside a
#: `length_delta_m` - the same shape as the width comparison below, where the
#: measured and the recorded are two named fields and never one.
ROAD_CARRY = ("RD_ID", "ROAD_CODE", "RD_NAME", "RD_TYPE", "WRD_ID",
              "LOCALITY", "LOC_CODE", "MTD_BY", "CON_MAT",
              "CW_WD", "ROW_WD", "FPAT_STAT", "MDN_STAT")

#: Read off the delivered layer: class, maintaining agency and median right
#: of way agree throughout, so these labels are the data's own, not a guess.
RD_TYPE_NAME = {
    "01": "R&B road",
    "02": "R&B road, other",
    "03": "road maintained by another agency",
    "04": "municipal street",
    "05": "national highway",
}

#: How far a detected corridor may lie from a recorded segment and still be
#: called the same road. Generous, because our centreline is drawn from
#: imagery and theirs was surveyed: half a carriageway of disagreement is
#: normal. Beyond it we say the corridor is unmapped rather than name a road
#: it is not on.
SEG_SNAP_M = float(os.environ.get("DM_SEG_SNAP_M", "25"))

#: A detected line is sampled along its length instead of matched by one
#: point, because the delivered segments are short - 37 m median - and one
#: extracted corridor commonly runs over several of them. The samples vote on
#: the road's identity, which is what makes ROAD_CODE and RD_NAME reliable
#: even where the single nearest RD_ID is a neighbouring piece of the same
#: road.
SEG_SAMPLE_M = 25.0
SEG_MAX_SAMPLES = 60

SEG_MATCHED = "matched to a recorded road segment"
SEG_UNMAPPED = "no recorded road at this corridor"

#: Below this, the two numbers are the same road measured twice.
WIDTH_TOL_M = float(os.environ.get("DM_WIDTH_TOL_M", "1.0"))

W_AS_RECORDED = "as recorded"
W_NARROWER = "narrower on the ground than the recorded carriageway"
W_WIDER = "wider on the ground than the recorded carriageway"
W_OVER_ROW = "surfaced wider than the recorded right of way"
W_WITHIN_ROW = "within the recorded right of way"
W_NO_RECORD = "no recorded width to compare"
W_TOO_SHORT = "too short a stretch to judge the width"

#: A width finding is withheld below this length. Measured on a real Ongole
#: run: the extracted network includes junction stubs a few metres long, and a
#: cross-section taken across a junction spans the whole intersection - one
#: 3.7 m stub reported a 19.4 m carriageway, and a 4.5 m one reported a 6.4 m
#: narrowing. The delivered segments have a 37 m median length, so a stretch
#: shorter than this cannot characterise a carriageway. The measured and
#: recorded widths are still reported; only the verdict is withheld.
WIDTH_MIN_LEN_M = float(os.environ.get("DM_WIDTH_MIN_LEN_M", "15"))


def _seg_samples(geom, step=SEG_SAMPLE_M, cap=SEG_MAX_SAMPLES):
    """Points to match a detected feature by: along a line, one in an area."""
    import shapely
    if geom is None or geom.is_empty:
        return []
    if geom.geom_type in ("LineString", "MultiLineString"):
        length = float(geom.length)
        if length <= 0:
            return [geom.representative_point()]
        n = min(cap, max(2, int(length // step) + 1))
        if geom.geom_type == "MultiLineString":
            parts = list(geom.geoms)
        else:
            parts = [geom]
        pts = []
        for part in parts:
            plen = float(part.length)
            if plen <= 0:
                continue
            k = max(2, int(round(n * plen / length)))
            pts += [part.interpolate(j / (k - 1), normalized=True)
                    for j in range(k)]
        return pts or [geom.representative_point()]
    return [geom.representative_point()]


def attributes_for_roads(det, roads, snap_m=None, width_col=None,
                         source_date=None):
    """Recorded road attributes, and a width finding, for detected corridors.

    `det` is what the road model produced - corridor polygons or centrelines.
    `width_col` names the column holding our own measured width, if the model
    measured one (the ortho_roads chain does; a thresholded mask does not).
    Returns a DataFrame indexed like `det`; never raises on bad input, because
    a job must still deliver its geometry when the context layer is missing.
    """
    import pandas as pd

    cols = (list(ROAD_CARRY) + ["ULB_CODE", "TIME_ST", "rd_type_name",
                                "segment_match", "segment_distance_m",
                                "segments_touched", "width_measured_m",
                                "width_recorded_m", "width_basis",
                                "width_delta_m", "width_finding",
                                "length_recorded_m", "length_delta_m",
                                "remarks_recorded"])
    out = pd.DataFrame(index=det.index, columns=cols, dtype=object)
    if not len(det):
        return out
    out["ULB_CODE"] = ULB_CODE
    out["TIME_ST"] = fmt_date(source_date) if source_date else ""
    out["segment_match"] = SEG_UNMAPPED
    out["width_finding"] = W_NO_RECORD

    if roads is None or not len(roads):
        return out
    try:
        if (roads.crs is not None and det.crs is not None
                and roads.crs != det.crs):
            roads = roads.to_crs(det.crs)
    except Exception:
        return out

    rlower = {str(c).lower(): c for c in roads.columns}
    have = [f for f in ROAD_CARRY if f.lower() in rlower]
    if "rd_id" not in rlower:
        return out
    snap = SEG_SNAP_M if snap_m is None else float(snap_m)

    # One nearest() call for every sample of every feature, rather than one
    # per feature: the index is built once and the query vectorises.
    samples, owner = [], []
    for i in det.index:
        pts = _seg_samples(det.geometry.loc[i])
        samples += pts
        owner += [i] * len(pts)
    if not samples:
        return out
    import geopandas as gpd
    pts = gpd.GeoSeries(samples, crs=det.crs)
    try:
        hit = roads.sindex.nearest(pts, return_all=False,
                                   return_distance=True, max_distance=snap)
    except TypeError:
        hit = roads.sindex.nearest(pts, return_all=False, return_distance=True)
    idx, dist = hit

    # Gather each feature's matched segments before deciding anything, so the
    # vote below sees the whole corridor.
    per = {}
    for pos in range(len(idx[0])):
        d = float(dist[pos])
        if d > snap:
            continue
        who = owner[int(idx[0][pos])]
        per.setdefault(who, []).append((int(idx[1][pos]), d))

    for i, hits in per.items():
        segs = roads.iloc[[s for s, _ in hits]]
        near = min(hits, key=lambda h: h[1])
        best = roads.iloc[near[0]]

        # Identity from the road most of the corridor runs along; the segment
        # id from the single closest piece of that road, since RD_ID is per
        # segment and only one of them can be named.
        #
        # The vote is on RD_NAME and ROAD_CODE together because, measured on
        # the delivered layer, neither is a road on its own: 545 of the 960
        # ROAD_CODEs carry more than one name (code "100" spans 132 of them),
        # and 237 of the 281 names span more than one code - RD_NAME reads as
        # an area ("Throvagunta Road" is 635 segments over 47 km). Voting on
        # the pair gets both fields right far more often than voting on
        # either; `segments_touched` is there to say when a corridor crossed
        # several records, which a long one legitimately does.
        key_cols = [rlower[c] for c in ("rd_name", "road_code")
                    if c in rlower]
        if key_cols:
            keys = segs[key_cols].astype(str).agg("\x1f".join, axis=1)
            votes = keys.value_counts()
            if len(votes):
                top = votes.index[0]
                same = [h for h, k in zip(hits, keys) if k == top]
                if same:
                    best = roads.iloc[min(same, key=lambda h: h[1])[0]]
                    segs = roads.iloc[[s for s, _ in same]]

        for f in have:
            v = best[rlower[f.lower()]]
            if v is None or (isinstance(v, float) and v != v):
                continue
            if isinstance(v, str) and not v.strip():
                continue
            out.at[i, f] = v
        out.at[i, "rd_type_name"] = RD_TYPE_NAME.get(
            str(out.at[i, "RD_TYPE"] or "").strip(), "")
        # The last two of the delivered layer's fields, under names that say
        # whose figure they are. RD_LEN is the recorded length of the one
        # segment RD_ID names - not of the corridor we drew, which may run
        # along several - so it is reported, never compared silently.
        for src_f, dst_f in (("rd_len", "length_recorded_m"),
                             ("remarks", "remarks_recorded")):
            col = rlower.get(src_f)
            if col is None:
                continue
            v = best[col]
            if v is None or (isinstance(v, float) and v != v):
                continue
            if isinstance(v, str) and not v.strip():
                continue
            out.at[i, dst_f] = (round(float(v), 2) if src_f == "rd_len"
                                else str(v))
        out.at[i, "segment_match"] = SEG_MATCHED
        out.at[i, "segment_distance_m"] = round(near[1], 2)
        out.at[i, "segments_touched"] = len(set(s for s, _ in hits))

        # Measured against recorded length, but ONLY where the comparison is
        # between two of the same thing: one recorded segment, and a
        # centreline rather than a corridor polygon (whose .length is its
        # perimeter). A corridor running along four records has no single
        # recorded length to be longer or shorter than, so it gets none -
        # `length_recorded_m` is still reported for the segment RD_ID names.
        try:
            rec_len = out.at[i, "length_recorded_m"]
            geom = det.geometry.loc[i]
            if (rec_len is not None
                    and out.at[i, "segments_touched"] == 1
                    and geom is not None
                    and geom.geom_type in ("LineString", "MultiLineString")):
                out.at[i, "length_delta_m"] = round(
                    float(geom.length) - float(rec_len), 2)
        except Exception:
            pass

        # The recorded width: the carriageway where the ULB recorded one,
        # otherwise the right of way, named so a reader is never comparing a
        # surface against a corridor without being told.
        rec, basis = None, None
        cw_col, row_col = rlower.get("cw_wd"), rlower.get("row_wd")
        if cw_col is not None:
            cw = pd.to_numeric(segs[cw_col], errors="coerce")
            cw = cw[cw > 0]
            if len(cw):
                rec, basis = float(cw.median()), "carriageway (CW_WD)"
        if rec is None and row_col is not None:
            rw = pd.to_numeric(segs[row_col], errors="coerce")
            rw = rw[rw > 0]
            if len(rw):
                rec, basis = float(rw.median()), "right of way (ROW_WD)"
        if rec is not None:
            out.at[i, "width_recorded_m"] = round(rec, 2)
            out.at[i, "width_basis"] = basis

        meas = None
        if width_col and width_col in det.columns:
            try:
                v = float(det.at[i, width_col])
                if v == v and v > 0:
                    meas = v
            except (TypeError, ValueError):
                meas = None
        if meas is not None:
            out.at[i, "width_measured_m"] = round(meas, 2)
        if meas is None or rec is None:
            continue

        delta = meas - rec
        out.at[i, "width_delta_m"] = round(delta, 2)
        try:
            short = float(det.geometry.loc[i].length) < WIDTH_MIN_LEN_M
        except Exception:
            short = False
        if short:
            out.at[i, "width_finding"] = W_TOO_SHORT
        elif abs(delta) <= WIDTH_TOL_M:
            out.at[i, "width_finding"] = W_AS_RECORDED
        elif basis.startswith("carriageway"):
            out.at[i, "width_finding"] = W_WIDER if delta > 0 else W_NARROWER
        else:
            # Against a right of way, only the surface that has taken the
            # whole corridor is a finding. Narrower is how a street is built.
            out.at[i, "width_finding"] = (W_OVER_ROW if delta > 0
                                          else W_WITHIN_ROW)
    return out
