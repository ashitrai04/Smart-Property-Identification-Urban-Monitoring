r"""Where the elevation data is, and the thresholds used to read it.

Every value is overridable from the environment so the same zip runs on a
machine whose folders are laid out differently, without editing code:

    set HS_DSM_DIR=D:\survey\dsm
    set HS_DTM_DIR=D:\survey\dtm
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# The two folders of clip-wise rasters. These defaults are the laptop this
# package was built for; override with HS_DSM_DIR / HS_DTM_DIR anywhere else.
DSM_DIR = Path(os.environ.get("HS_DSM_DIR", r"C:\Users\Asus\Downloads\DSM Data"))
DTM_DIR = Path(os.environ.get("HS_DTM_DIR", r"C:\Users\Asus\Downloads\DTM Data"))

CACHE = Path(os.environ.get("HS_CACHE", ROOT / "cache"))
CACHE.mkdir(parents=True, exist_ok=True)
INDEX_PATH = CACHE / "tile_index.json"

# ── epochs ──────────────────────────────────────────────────────────
# One survey this server can measure against. Ongole now has three, and they
# are not interchangeable: a footprint measured against the wrong one returns
# a number that reads as measured and is not. So the epoch is part of the
# request, and an unknown one is refused rather than quietly defaulted.
#
#   kind "dsm_dtm"  absolute elevation. Height is DSM minus ground, where
#                   ground comes from the DTM, or from a ring of DSM just
#                   outside the footprint where no DTM reaches.
#   kind "ndsm"     already normalised to height above ground, so ground is 0
#                   by construction and neither a DTM nor a ring is read. The
#                   2017 and 2026 satellite surfaces arrive this way.
#
# `dsm`, `dtm` and `ndsm` may each name a FOLDER of clips (the original
# layout, where a survey arrives as 34 overlapping tiles) or a SINGLE raster
# (what a mosaicked nDSM is). Both are indexed the same way.
#
# The list lives in epochs.json rather than here because the paths are
# machine-specific and this repo is public. With no epochs.json the server
# falls back to exactly one epoch built from HS_DSM_DIR / HS_DTM_DIR, which is
# the behaviour every earlier deployment had.
EPOCHS_PATH = Path(os.environ.get("HS_EPOCHS", ROOT / "epochs.json"))

_LEGACY_EPOCH = {
    "key": "default",
    "label": "the configured DSM/DTM pair",
    "year": None,
    "platform": None,
    "kind": "dsm_dtm",
    "dsm": DSM_DIR,
    "dtm": DTM_DIR,
}


def _norm_epoch(raw):
    """One epoch record, with its paths resolved and its kind validated."""
    key = str(raw.get("key") or "").strip()
    if not key:
        raise ValueError("an epoch with no key")
    kind = str(raw.get("kind") or "dsm_dtm").strip().lower()
    if kind not in ("dsm_dtm", "ndsm"):
        raise ValueError("epoch %s: kind must be dsm_dtm or ndsm, not %r"
                         % (key, kind))
    out = {
        "key": key,
        "label": str(raw.get("label") or key),
        "year": int(raw["year"]) if str(raw.get("year") or "").strip() else None,
        "platform": (str(raw.get("platform")).strip().lower()
                     if raw.get("platform") else None),
        "kind": kind,
        "note": raw.get("note") or None,
        # Set where a surface is known not to be a continuous measurement -
        # the 2017 Ongole layer only ever takes values 3.4 m apart, because
        # it was synthesised from storey counts. selfcheck.py detects this and
        # names the step; recording it here is what carries the fact to the
        # machine asking for the heights, which otherwise has no way to know
        # that a 3.4 m "difference" is one quantisation step.
        "quantised_step_m": (float(raw["quantised_step_m"])
                             if raw.get("quantised_step_m") else None),
        # How a height off this surface should be PRESENTED: "floors" or
        # "metres". Separate from quantised_step_m, which says what the
        # surface is. A synthesised surface must be read as floors because a
        # metre figure off it is a storey count wearing a unit it did not
        # earn; but an operator may also want floors from a genuinely
        # measured surface, which is a presentation choice and not a fact
        # about the raster. Unset, a quantised surface reports as floors and
        # a continuous one in metres.
        # Another epoch this surface was partly filled from. The 2026 nDSM
        # carries the 2017 layer's synthesised storey values over roughly a
        # third of Ongole (identical pixel for pixel, multiples of 3.4 m), so
        # a "2026 height" there is the 2017 storey count. Pixels equal to that
        # epoch's are set aside when measuring this one.
        "exclude_where_equal_to": (str(raw["exclude_where_equal_to"]).strip()
                                   if raw.get("exclude_where_equal_to") else None),
        "report_as": ((str(raw["report_as"]).strip().lower())
                      if raw.get("report_as") else
                      ("floors" if raw.get("quantised_step_m") else "metres")),
    }
    if kind == "ndsm":
        if not raw.get("ndsm"):
            raise ValueError("epoch %s: kind ndsm needs an 'ndsm' path" % key)
        # The nDSM IS the surface being sampled, so it is indexed in the DSM
        # slot; what makes it different is that nothing is subtracted from it.
        out["dsm"] = Path(raw["ndsm"]).expanduser()
        out["dtm"] = None
    else:
        if not raw.get("dsm"):
            raise ValueError("epoch %s: kind dsm_dtm needs a 'dsm' path" % key)
        out["dsm"] = Path(raw["dsm"]).expanduser()
        out["dtm"] = Path(raw["dtm"]).expanduser() if raw.get("dtm") else None
    return out


def load_epochs():
    """-> (epochs_by_key, default_key, problems). Never raises.

    A malformed epochs.json must not stop the server: the remaining epochs are
    still measurable, and the problem is reported through /health rather than
    hidden in a traceback nobody on the other machine will ever see.
    """
    problems = []
    if not EPOCHS_PATH.exists():
        return {_LEGACY_EPOCH["key"]: dict(_LEGACY_EPOCH)}, _LEGACY_EPOCH["key"], problems
    try:
        raw = json.loads(EPOCHS_PATH.read_text(encoding="utf-8"))
    except Exception as e:
        problems.append("%s is not readable JSON (%s); falling back to the "
                        "HS_DSM_DIR/HS_DTM_DIR pair" % (EPOCHS_PATH, e))
        return {_LEGACY_EPOCH["key"]: dict(_LEGACY_EPOCH)}, _LEGACY_EPOCH["key"], problems

    items = raw.get("epochs") if isinstance(raw, dict) else raw
    out = {}
    for r in (items or []):
        try:
            e = _norm_epoch(r)
        except Exception as ex:
            problems.append(str(ex))
            continue
        if e["key"] in out:
            problems.append("duplicate epoch key %r; the later one is ignored" % e["key"])
            continue
        out[e["key"]] = e
    if not out:
        problems.append("%s defined no usable epoch; falling back to the "
                        "HS_DSM_DIR/HS_DTM_DIR pair" % EPOCHS_PATH)
        return {_LEGACY_EPOCH["key"]: dict(_LEGACY_EPOCH)}, _LEGACY_EPOCH["key"], problems

    want = os.environ.get("HS_DEFAULT_EPOCH") or (
        raw.get("default") if isinstance(raw, dict) else None)
    if want and want not in out:
        problems.append("default epoch %r is not one of %s" % (want, sorted(out)))
        want = None
    return out, (want or next(iter(out))), problems


EPOCHS, DEFAULT_EPOCH, EPOCH_PROBLEMS = load_epochs()

HOST = os.environ.get("HS_HOST", "0.0.0.0")
PORT = int(os.environ.get("HS_PORT", "8900"))

# Optional. Set the same value here and as HEIGHT_API_KEY on the HiSup machine
# to stop anything else on the LAN querying the elevation data. Empty = open,
# which is fine on a trusted network.
API_KEY = os.environ.get("HS_API_KEY", "")

CORS_ORIGINS = [o.strip() for o in os.environ.get("HS_CORS_ORIGINS", "*").split(",") if o.strip()]

# ── measurement thresholds ──────────────────────────────────────────
# Kept identical to DSM_DTM_Building_Height_Suite so the numbers this server
# returns are comparable with the 1,841-building run already produced.
FLOOR_HEIGHT = float(os.environ.get("HS_FLOOR_HEIGHT", "3.0"))
FLOOR_OFFSET = float(os.environ.get("HS_FLOOR_OFFSET", "1.2"))
MIN_HEIGHT = float(os.environ.get("HS_MIN_HEIGHT", "2.2"))
MAX_HEIGHT = float(os.environ.get("HS_MAX_HEIGHT", "60.0"))

# A footprint traced from RGB includes the wall face and a little shadow, and
# those pixels sit at ground level - averaging them in drags a roof down by a
# metre or more. Shrink the polygon before sampling so only roof is measured.
EDGE_BUFFER_M = float(os.environ.get("HS_EDGE_BUFFER_M", "0.5"))

# Ground estimated from a ring OUTSIDE the footprint, used where no DTM tile
# covers the building, and as a cross-check on the DTM where one does.
RING_INNER_M = float(os.environ.get("HS_RING_INNER_M", "1.0"))
RING_OUTER_M = float(os.environ.get("HS_RING_OUTER_M", "8.0"))

# Below this many roof pixels the percentiles are not meaningful.
MIN_PIXELS = int(os.environ.get("HS_MIN_PIXELS", "25"))

# Spread of nDSM inside one footprint, above which the result is flagged
# "rough". High spread means a tree overhanging the roof, or two buildings
# merged into one polygon. This is ADVISORY and the default is deliberately
# loose: real roofs carry parapets, stairwells and water tanks, and a tight
# threshold flags more honest buildings than it catches problems. Tighten it
# once you have seen the distribution on your own data.
ROUGH_M = float(os.environ.get("HS_ROUGH_M", "2.5"))

RASTER_EXT = {".tif", ".tiff", ".vrt", ".img", ".jp2"}
