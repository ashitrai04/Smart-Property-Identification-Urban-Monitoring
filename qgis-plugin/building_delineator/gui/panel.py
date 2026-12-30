"""The Building Delineator dock panel.

Deliberately the same shape as the webapp's map panel, because it is the same
job and the operator should not have to learn it twice: pick an area, pick a
model, set the post-processing, run, watch buildings appear, adjust the
overlay, export.

Buildings are drawn as the server finds them. That is not decoration - an
area job is minutes, and a panel that shows nothing until it finishes is
indistinguishable from one that has hung. Each building arrives as the
detector drew it and is replaced by its regularized outline a moment later,
which are the two stages the pipeline really has.
"""
import base64
import json
import math
import os
import random
import re

from qgis.core import (QgsApplication, QgsCoordinateReferenceSystem, QgsCoordinateTransform,
                       QgsFeature, QgsField, QgsFillSymbol, QgsGeometry, QgsPointXY,
                       QgsLineSymbol, QgsProject, QgsVectorLayer)
from qgis.core import Qgis, QgsMessageLog, QgsRasterLayer, QgsRectangle, QgsWkbTypes
from qgis.gui import QgsRubberBand
from qgis.PyQt.QtCore import QSettings, Qt, QTimer
from qgis.PyQt.QtGui import QColor, QIcon
from qgis.PyQt.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
                                 QFormLayout, QGroupBox, QHBoxLayout, QInputDialog, QLabel,
                                 QLineEdit, QMessageBox,
                                 QProgressBar, QPushButton, QSlider, QSpinBox, QTextEdit,
                                 QVBoxLayout, QWidget)

from .. import client
from .. import register as REG
from .draw_tool import DrawAOITool
from .job import AreaJobTask, City3DTask

WGS84 = QgsCoordinateReferenceSystem("EPSG:4326")
ICON = os.path.join(os.path.dirname(os.path.dirname(__file__)), "icon.svg")

# How long a building shows the detector's outline before the regularized one
# replaces it. Long enough to see the shape square off, short enough that a
# busy window does not look stalled.
SETTLE_MS = 700

# Task ids whose result is roads rather than buildings. The server decides what
# a task returns; this list only decides which controls make sense to offer and
# what to call the things that come back. Keep it in step with AREA_TASKS in
# gpu-server/app/buildings.py.
# Only one road model remains - the PARAM-trained DINOv3 + sharp decoder.
# The retired names stay here so a job queued under them is still shown
# with road controls rather than building ones.
ROAD_TASKS = ("roadnet", "roadnet_v2", "roadnet_param")

# Tasks whose result is a raster, not vectors. Land cover classifies every
# pixel into one of nine classes, so there is nothing to stream and nothing to
# count - asking "how many buildings" of it is meaningless. The class GeoTIFF
# is pulled at the end and added as a raster layer; it carries its own colour
# table, so QGIS styles it without help.
#
# A FALLBACK only, for a server too old to report `kind`. The live list comes
# from /area/tasks, which is why water detection and water quality needed no
# entry here: they arrived as kind="raster" and were classified correctly the
# first time the panel saw them.
RASTER_TASKS = ("landcover", "waterchange")

# Tasks that run on a raster UPLOADED from this project, rather than on the
# server's own catalogue. This is a different question from "is the result a
# raster", and conflating the two is what this constant exists to stop.
#
# Water detection draws a class map exactly as land cover does, but it is a
# server-side area job: /landcover/predict has no only_classes field, so
# sending water down the upload path would return the full nine-class map and
# present it as water. Right-looking, wrong product, no error anywhere.
#
# There is no server field for this, so it stays a written-down list - but a
# short one, and wrong entries fail loudly rather than quietly.
UPLOAD_TASKS = ("landcover", "waterchange")
# The finest a clip of a QGIS layer is uploaded at. Land cover reads at about
# 0.2 m; anything finer is upload time and tunnel limit spent on nothing.
CLIP_MIN_GSD_M = 0.15

# Tasks that compare two dates and therefore need TWO images chosen, not one.
# Water change runs the same land-cover model over both and differences the
# water class, so "which two" is the whole question the operator is asking -
# it cannot be inferred from the area the way a single-epoch job's can.
TWO_EPOCH_TASKS = ("waterchange",)

# The road regularizer's modes, measured against the project's own labels.
ROAD_REG = [("Smooth — follow the road edge (F1 0.786)", "smooth"),
            ("Corridor — centreline + width (F1 0.783)", "corridor"),
            ("Raw — no regularization", "none")]

# Colours for the layers a road run returns, so the two read apart at a glance.
LAYER_STYLE = {"roads": ("235,100,40", "polygon"),
               "road_centrelines": ("255,220,60", "line"),
               "centrelines": ("255,220,60", "line"),
               # Building change add-ons: unchanged buildings (blue, as in the
               # server's key), and buildings the drone survey found that
               # neither satellite date did (grey - not a finding).
               "persistent": ("41,121,255", "polygon"),
               # Building change v3's "check by eye": neither there nor gone on
               # the evidence - shown, never a finding.
               "not_assessed": ("210,210,210", "polygon"),
               # 3D city model: what its detectors found, drawn flat here (the
               # 3D scene itself is in the webapp's Mapping view).
               "trees": ("79,138,60", "polygon"),
               "vehicles": ("91,127,168", "polygon"),
               "open_plots": ("201,165,106", "polygon"),
               "green_cover": ("106,168,79", "polygon")}

# The presets that matter, measured rather than guessed - see PIPELINE.md.
# "Best" is four resolutions with a 2-vote agreement filter, worth about five
# points of F1 over a single pass for roughly four times the time.
QUALITY = [
    ("Best — four resolutions, agreement filter", "0.08,0.10,0.125,0.15", 2),
    ("Fast — single pass", "0.125", 1),
]

# How drone footprints are drawn. None leaves the server's default (the
# detector alone, since 2026-12-22); False asks for version 3, where a second
# segmenter supplies each building's outline and the detector decides which
# outlines are buildings - the path drone runs used from 19 to 22 Dec. No
# model names: the platform does not show them.
METHOD = [
    ("Standard — the default for the imagery", {}),
    ("Version 4 — trained on this city (drone imagery)", {"drone_detector": "v4"}),
    ("Version 3 — paired segmenter (drone imagery)", {"hisup_only": False}),
    ("v2 — seamless single detector (satellite imagery)", {"sat_detector": "v2"}),
]



def task_is_raster(meta, task_id):
    """Does this task draw a class map rather than countable features?

    Pure, for the same reason imagery_entries is: this decision used to live
    in a tuple written down beside the server's own answer, and the two drifted
    the moment the server gained a model. The server reports `kind`; the tuple
    is only consulted for a server too old to say.

    meta: {task_id: the /area/tasks dict}.
    """
    kind = ((meta or {}).get(task_id) or {}).get("kind")
    if kind:
        return kind == "raster"
    return task_id in RASTER_TASKS


def task_is_upload(task_id):
    """Does this task run on a raster uploaded from the open project?

    NOT the same question as task_is_raster, and the gap between them is the
    bug this pair exists to prevent: water detection draws a class map but
    reads the server's own COGs, and /landcover/predict - the upload endpoint -
    has no only_classes field, so uploading for it would return the full
    nine-class map and label it water.
    """
    return task_id in UPLOAD_TASKS


def task_wants_date(meta, task_id):
    """Does this task need a satellite pass chosen?"""
    return "date" in (((meta or {}).get(task_id) or {}).get("picks") or [])


def task_wants_epochs(meta, task_id):
    """Does this task compare two height records (floor change) rather than images?"""
    return "epoch_a" in (((meta or {}).get(task_id) or {}).get("picks") or [])


def epoch_entries(meta, task_id, later=False):
    """(label, id) pairs for the floor-change record boxes.

    The 2017 municipal survey is a single record of counted floors, so it can
    only be the EARLIER side; the later side lists elevation surveys only -
    the same rule the web app applies.
    """
    rows = ((meta or {}).get(task_id) or {}).get("epochs") or []
    return [(e.get("label") or e.get("id"), e.get("id")) for e in rows
            if e.get("id") and not (later and e.get("id") == "survey_2017")]


# The building detector's own controls. Every other vector model ignores them
# on the server, and a control that does nothing should not be on screen.
BUILDING_TASKS = ("hisup",)

# Road change: the two colours that say which way a road changed, as in the
# web app's legend.
ROAD_GAIN, ROAD_LOSS = "34,197,94", "239,68,68"


def layer_colour(name, legend=None):
    """The fill for one result layer: the server's own key first.

    legend: {layer name: "#rrggbb"} from /results/<job>/legend, when it has
    one. Road change reads gain/loss from the layer's name the way the web app
    does, so the map and the webapp agree on what green and red mean.
    """
    n = (name or "").lower()
    if "road" in n:
        if any(w in n for w in ("demolish", "removed", "lost", "gone", "closed")):
            return ROAD_LOSS
        if any(w in n for w in ("new", "extend", "widen", "added")):
            return ROAD_GAIN
    c = (legend or {}).get(n)
    if isinstance(c, str) and c.startswith("#") and len(c) == 7:
        return "%d,%d,%d" % (int(c[1:3], 16), int(c[3:5], 16), int(c[5:7], 16))
    return LAYER_STYLE.get(n, ("235,100,40", "polygon"))[0]


def attribute_fields(features, skip=("layer",)):
    """[(name, "double"|"string")] for every property the features carry.

    A field is a number only when every non-empty value in it is one - a
    survey id like "01" must stay text, or it loses its leading zero.
    """
    kinds = {}
    order = []
    for ft in features:
        for k, v in (ft.get("properties") or {}).items():
            if k in skip or isinstance(v, (dict, list)):
                continue
            if k not in kinds:
                kinds[k] = None
                order.append(k)
            if v is None or v == "":
                continue
            is_num = isinstance(v, (int, float)) and not isinstance(v, bool)
            if kinds[k] is None:
                kinds[k] = "double" if is_num else "string"
            elif kinds[k] == "double" and not is_num:
                kinds[k] = "string"
    return [(k, kinds[k] or "string") for k in order]


def key_rows(class_rows=None, layers=None):
    """The colour key for what is on the map: [(hex colour, label, amount)].

    class_rows: the server's class key for a class map (color, label/name,
    area_ha/percent). layers: [(layer name, hex colour, feature count)] for
    the polygon / line layers a result was drawn as. Pure, so it is tested
    without QGIS.
    """
    out = []
    for r in class_rows or []:
        c = str(r.get("color") or "")
        if not (c.startswith("#") and len(c) == 7):
            continue
        label = str(r.get("label") or r.get("name") or "").replace("_", " ")
        ha, pct = r.get("area_ha"), r.get("percent")
        amt = ("%.2f ha" % ha) if isinstance(ha, (int, float)) and ha else (
            ("%.1f%%" % pct) if isinstance(pct, (int, float)) else "")
        out.append((c.upper(), label[:1].upper() + label[1:], amt))
    for name, colour, n in layers or []:
        label = str(name).split(" — ")[-1].replace("_", " ")
        out.append((str(colour).upper(), label[:1].upper() + label[1:],
                    "{:,}".format(int(n)) if isinstance(n, (int, float)) else ""))
    return out


def key_html(rows):
    """key_rows as a small HTML table for a QLabel."""
    if not rows:
        return ""
    cells = "".join(
        '<tr><td style="background-color:%s;" width="22">&nbsp;</td>'
        '<td>&nbsp;%s</td><td align="right">&nbsp;&nbsp;%s</td></tr>'
        % (c, l.replace("&", "&amp;").replace("<", "&lt;"), a) for c, l, a in rows)
    return '<table cellspacing="2" cellpadding="1">%s</table>' % cells


def live_rings(item):
    """[(raw ring, settled ring)] for one item of a job's live feed.

    The server writes two kinds. A "final" item carries both outlines - what
    the detector found and what regularisation made of it - which the panel
    animates from one to the other. A "preview" item (a change run's epochs,
    and any model that streams through the newer live feed) carries a GeoJSON
    geometry instead, drawn as it is. The panel read every item as the first
    kind, so a preview stopped the run with KeyError: 'raw'. Anything that is
    not a polygon is skipped: the live layer holds polygons.
    """
    if not isinstance(item, dict):
        return []
    if item.get("raw") and item.get("reg"):
        return [(item["raw"], item["reg"])]
    g = item.get("geom") or item.get("geometry") or {}
    t, c = g.get("type"), g.get("coordinates") or []
    if t == "Polygon" and c:
        return [(c[0], c[0])]
    if t == "MultiPolygon":
        return [(p[0], p[0]) for p in c if p and p[0]]
    return []


def run_entries(rows):
    """Finished runs from the shared list, newest first: (label, row) pairs.

    Pure so it is tested without QGIS. A run is finished when it says "done",
    or - written by an older web app - carries a count and no status at all.
    """
    import time as _t
    out = []
    for r in rows or []:
        if not r.get("jobId"):
            continue
        st = r.get("status")
        if not (st == "done" or (st is None and r.get("count") is not None)):
            continue
        label = re.sub(r"\s*\(2 epochs?\)\s*$", "", str(r.get("taskLabel") or r.get("task") or "run"))
        bits = [label]
        if r.get("imageryName"):
            bits.append(str(r["imageryName"]))
        if isinstance(r.get("count"), (int, float)) and r.get("kind") != "raster":
            bits.append("{:,}".format(int(r["count"])))
        if r.get("when"):
            bits.append(_t.strftime("%d %b %H:%M", _t.localtime(r["when"] / 1000.0)))
        out.append((" · ".join(bits), r))
    out.sort(key=lambda e: -(e[1].get("when") or 0))
    return out


def is_3d_run(row):
    """A finished 3D city model run - opened as a QGIS package, not as a layer."""
    return bool(row) and (str(row.get("task") or "") == "scene3d"
                          or "3d city" in str(row.get("taskLabel") or "").lower())


def run_title(row):
    """The layer title for a past run: its model, and its image when known."""
    label = re.sub(r"\s*\(2 epochs?\)\s*$", "", str(row.get("taskLabel") or row.get("task") or "Run"))
    return "%s (%s)" % (label, row["imageryName"]) if row.get("imageryName") else label


def _coords(geom):
    """Every (lon, lat) in a Polygon / MultiPolygon GeoJSON geometry."""
    def walk(c):
        if c and isinstance(c[0], (int, float)):
            yield c[0], c[1]
        else:
            for x in c or []:
                yield from walk(x)
    return list(walk((geom or {}).get("coordinates")))


def aoi_vs_image(feature, bounds):
    """Where a drawn area sits against an image's footprint.

    Returns "off-map" when the area's coordinates are not longitudes and
    latitudes at all - what an area drawn over a raster with no coordinate
    system gives, since QGIS lays such a raster out in pixel units at 0,0 -
    "outside" when it misses the image, "partial" when it runs past its edge
    and "inside" when it is within it. `bounds` is [west, south, east, north];
    None skips the image test.
    """
    pts = _coords((feature or {}).get("geometry"))
    if not pts:
        return "off-map"
    xs = [x for x, _ in pts]; ys = [y for _, y in pts]
    w, e, s_, n = min(xs), max(xs), min(ys), max(ys)
    if not (-180 <= w <= e <= 180 and -90 <= s_ <= n <= 90):
        return "off-map"
    if not bounds:
        return "inside"
    bw, bs, be, bn = bounds
    if e <= bw or w >= be or n <= bs or s_ >= bn:
        return "outside"
    if w >= bw and e <= be and s_ >= bs and n <= bn:
        return "inside"
    return "partial"


def raster_unplaced(projection, gcp_count, geotransform):
    """True when a raster file carries no location at all.

    Such a file is laid out by QGIS in pixel units at 0,0 of whatever CRS the
    project uses. In a project in metres (UTM, Web Mercator) an area drawn
    over it gets real, valid-looking coordinates - a spot in the sea off
    Africa, or on the equator - so the area alone cannot reveal the mistake;
    only the layer under it can.
    """
    if projection or gcp_count:
        return False
    return geotransform is None or tuple(geotransform) == (0, 1, 0, 0, 0, 1)


QGIS_SUFFIX = " — open in QGIS (sent to the server on Run)"


def imagery_entries(is_raster, qgis_rasters, server_rows, hide_layers=()):
    """What the Imagery box should offer. (label, data) pairs, in order.

    Pure so it can be tested without QGIS, which is the whole point: this
    decision has been got wrong twice by eye.

    Land cover runs on an upload, so it offers ONLY rasters open in the
    project - listing the server's catalogue beside them invites picking
    something that is not on screen. Every other model is a server-side job
    streaming from the server's own COGs. Those offer the server's catalogue
    first and then every raster open in QGIS that the server does not yet
    have: picking one sends it to the server (once - it is remembered) and
    the job then runs on it, instead of failing with "no ingested imagery
    covers that area".

    qgis_rasters: (layer_id, name, pixel_size) tuples.
    server_rows:  the /area/imagery dicts.
    hide_layers:  QGIS layer ids already registered - the server row above
                  stands for them, and listing both is the same image twice.
    """
    out = []
    if is_raster:
        for lid, name, px in qgis_rasters:
            out.append(("%s%s" % (name, (" — %.2f m" % px) if px else ""),
                        ("qgis", lid)))
        if not out:
            out.append(("No raster layer open in QGIS — add one", None))
        return out

    out.append(("Auto — finest over the area (server, else an open QGIS raster)", None))
    for im in server_rows or []:
        gsd = im.get("gsd_m")
        out.append(("%s — %s%s" % (im.get("name") or im.get("id"),
                                    im.get("kind") or "?",
                                    (", %.2f m" % gsd) if gsd else ""),
                    im.get("id")))
    for lid, name, px in qgis_rasters or []:
        if lid in (hide_layers or ()):
            continue
        out.append(("%s%s" % (name, QGIS_SUFFIX), ("qgis", lid)))
    return out


def server_epoch_b_entries(server_rows, exclude_id=None, qgis_rasters=(),
                           exclude_layer=None, hide_layers=()):
    """What "Compare with" should offer for a SERVER-SIDE change product.

    Building change and vegetation change compare two of the server's own
    rasters. The panel offered them with no way to name the second one, so
    every run died on "building change needs two epochs: pass imagery_id_b" -
    a model in the list that could not be run at all.

    No "Auto" entry, unlike the first box: there is no sensible default
    second epoch, and a blank is exactly the failure this replaces.
    """
    out = []
    for im in server_rows or []:
        if exclude_id is not None and im.get("id") == exclude_id:
            continue
        gsd = im.get("gsd_m")
        out.append(("%s — %s%s" % (im.get("name") or im.get("id"),
                                   im.get("kind") or "?",
                                   (", %.2f m" % gsd) if gsd else ""),
                    im.get("id")))
    # Rasters open in QGIS too: either date of a comparison can be an image
    # the server has never seen, sent to it on Run like the first box's.
    for lid, name, _px in qgis_rasters or ():
        if lid == exclude_layer or lid in (hide_layers or ()):
            continue
        out.append(("%s%s" % (name, QGIS_SUFFIX), ("qgis", lid)))
    if not out:
        out.append(("The server has only one raster — nothing to compare", None))
    return out


def task_needs_server_epoch_b(meta, task_id):
    """Does this task want a second epoch from the SERVER's catalogue?

    `needs` says two imagery ids are required; the upload list says whether
    they come from this project instead. Both are needed to answer, which is
    why neither alone was enough to spot that these models never ran.
    """
    needs = ((meta or {}).get(task_id) or {}).get("needs") or []
    return "imagery_id_b" in needs and not task_is_upload(task_id)


def epoch_b_entries(qgis_rasters, exclude_layer_id=None):
    """What the "Compare with" box should offer: the other open rasters.

    Pure, for the same reason imagery_entries is - this is a decision worth
    testing without standing up QGIS.

    The layer already chosen as the earlier epoch is left out. Comparing a
    raster with itself returns "nothing changed" after several minutes of
    GPU time, which looks exactly like a broken model rather than a silly
    question, so it is better not to be offerable at all.
    """
    out = []
    for lid, name, px in qgis_rasters:
        if exclude_layer_id is not None and lid == exclude_layer_id:
            continue
        out.append(("%s%s" % (name, (" - %.2f m" % px) if px else ""),
                    ("qgis", lid)))
    if not out:
        out.append(("Add a second raster to QGIS to compare against", None))
    return out


class DelineatorPanel(QWidget):
    def __init__(self, iface, parent=None):
        super().__init__(parent)
        self.iface = iface
        self.canvas = iface.mapCanvas()
        self.aoi_geom = None          # QgsGeometry, canvas CRS
        self.resolved = None          # the address "auto" resolved to
        self.task = None
        self.layer = None
        self.job_id = None            # set as soon as the server issues one
        self.result_layers = []       # layers built from a non-streamed result
        self.pending = []             # [(fid, reg_ring, due_ms)]
        self.tool = None
        self.prev_tool = None
        # The panel owns the AOI outline, not the map tool. A tool is created
        # fresh on every draw, so a band owned by one could never be cleared
        # by the next - which is why the old outline stayed on the canvas.
        self.aoi_band = QgsRubberBand(self.canvas, QgsWkbTypes.PolygonGeometry)
        self.aoi_band.setFillColor(QColor(0, 0, 0, 0))     # outline only
        self.aoi_band.setStrokeColor(QColor(34, 197, 94))
        self.aoi_band.setWidth(2)
        self._build()
        QTimer.singleShot(0, self.refresh_models)

        # The Imagery list keeps itself current: a raster added to or removed
        # from the project shows up at once, and the server's list is re-read
        # every minute - an image registered from the webapp or another QGIS
        # appears without pressing Check.
        self._fill_soon = QTimer(self)
        self._fill_soon.setSingleShot(True)
        self._fill_soon.setInterval(300)
        self._fill_soon.timeout.connect(self._fill_imagery)
        QgsProject.instance().layersAdded.connect(self._fill_soon.start)
        QgsProject.instance().layersRemoved.connect(self._fill_soon.start)
        self._poll_imagery = QTimer(self)
        self._poll_imagery.setInterval(60000)
        self._poll_imagery.timeout.connect(self._poll_server_imagery)
        self._poll_imagery.start()

        self.settle_timer = QTimer(self)
        self.settle_timer.timeout.connect(self._settle)
        self.settle_timer.setInterval(200)

    # ── layout ──────────────────────────────────────────────────
    def _build(self):
        v = QVBoxLayout(self)
        v.setContentsMargins(8, 8, 8, 8)

        # server
        srv = QGroupBox("Model server")
        sl = QVBoxLayout(srv)
        row = QHBoxLayout()
        self.server = QComboBox()
        self.server.setEditable(True)
        # "auto" first and selected: the plugin asks the backend where the
        # server currently is. The free tunnel changes hostname on every
        # restart, so a remembered URL goes stale but "auto" never does.
        self.server.addItems(["auto", "http://127.0.0.1:8777", "http://127.0.0.1:8800"])
        self.server.setToolTip(
            "Leave on \"auto\" to look the server up, which works whether it is "
            "on this machine or another one. Or paste an address.")
        self.btn_check = QPushButton("Check")
        self.btn_check.clicked.connect(self.refresh_models)
        row.addWidget(self.server, 1)
        row.addWidget(self.btn_check)
        sl.addLayout(row)
        self.server_note = QLabel("not checked")
        self.server_note.setWordWrap(True)
        self.server_note.setStyleSheet("color: grey;")
        sl.addWidget(self.server_note)
        v.addWidget(srv)

        # area
        area = QGroupBox("Area of interest")
        al = QVBoxLayout(area)
        row = QHBoxLayout()
        self.btn_draw = QPushButton(QIcon(ICON), "Draw on map")
        self.btn_draw.clicked.connect(self.start_draw)
        self.btn_layer = QPushButton("Use selected layer")
        self.btn_layer.clicked.connect(self.use_layer)
        self.btn_clear = QPushButton("Clear")
        self.btn_clear.clicked.connect(self.clear_aoi)
        for b in (self.btn_draw, self.btn_layer, self.btn_clear):
            row.addWidget(b)
        al.addLayout(row)
        self.area_note = QLabel("No area yet — draw one, or select a polygon layer.")
        self.area_note.setWordWrap(True)
        self.area_note.setStyleSheet("color: grey;")
        al.addWidget(self.area_note)
        v.addWidget(area)

        # model + post-processing
        opt = QGroupBox("Model and post-processing")
        f = QFormLayout(opt)
        self.model = QComboBox()
        f.addRow("Model", self.model)

        # Which raster to run on. Without this the server silently takes the
        # finest one that intersects the area, and with 3 cm drone cover that
        # means a satellite epoch can never be chosen however much you want to
        # compare against it.
        self.imagery = QComboBox()
        self._server_rows = []
        self.imagery.setToolTip(
            "Which raster to run on. The server's own come first, then every "
            "raster open in QGIS: picking one of those sends it to the server "
            "on Run (once; it is remembered) and the model runs on it. "
            "“Auto” takes the finest server image covering the area, or, "
            "if the server has none there, the raster open in QGIS under it.")
        f.addRow("Imagery", self.imagery)

        # The second epoch. Water change needs two images and the question is
        # "which two", so both come from the layers open in QGIS - the same
        # list, so the two boxes cannot be describing different worlds.
        self.imagery_b = QComboBox()
        self.imagery_b.setToolTip(
            "The later date, compared against the one above. Both are read "
            "from the rasters open in this project, clipped to the drawn "
            "area and uploaded - the server never has to hold either of them.")
        f.addRow("Compare with", self.imagery_b)

        # Which satellite pass to read. Water quality is the only task that
        # needs one: it finds the water on this host's imagery and then reads
        # Sentinel-2 for a date, and most calendar days have no pass at all.
        # The list therefore comes from the catalogue, never from a date edit.
        self.date = QComboBox()
        self.date.setToolTip(
            "Sentinel-2 passes over the drawn area, newest first, with the "
            "cloud cover of each. A cloudy pass is a date that exists and "
            "tells you nothing about the water.")
        f.addRow("Satellite pass", self.date)

        # Floor change compares two RECORDS of each building's height, not two
        # pictures: the 2017 municipal survey (floors counted on the ground)
        # or any elevation survey the server holds, against a later one.
        self.epoch_a = QComboBox()
        self.epoch_a.setToolTip("The earlier record: the 2017 municipal survey or an elevation survey.")
        f.addRow("Earlier record", self.epoch_a)
        self.epoch_b = QComboBox()
        self.epoch_b.setToolTip("The later record - an elevation survey.")
        f.addRow("Later record", self.epoch_b)

        self.quality = QComboBox()
        self.quality.addItems([q[0] for q in QUALITY])
        f.addRow("Quality", self.quality)

        self.method = QComboBox()
        self.method.addItems([m[0] for m in METHOD])
        self.method.setToolTip(
            "Standard runs the default for the imagery. Version 4 (drone) "
            "is fine-tuned on this city's own survey: it finds more "
            "buildings, rejects trees, and never draws two outlines over "
            "each other - slower than Standard. Version 3 (drone) pairs "
            "the detector with a segmenter that draws each roof - slower, "
            "better where roofs touch. v2 (satellite) reads one blended "
            "map with no segmenter - far fewer false buildings.\n\n"
            "A method meant for other imagery is ignored, so Standard is "
            "always safe.")
        f.addRow("Method", self.method)

        self.regularize = QCheckBox("Square off to rectilinear outlines")
        self.regularize.setChecked(True)
        self.regularize.setToolTip(
            "Block-consistent regularization: neighbours end up sharing walls "
            "instead of nearly sharing them. Costs about 0.005 of F1 and makes "
            "80% of footprints clean rectangles.")
        f.addRow("", self.regularize)

        self.core = QDoubleSpinBox()
        self.core.setRange(0.5, 0.99)
        self.core.setSingleStep(0.01)
        self.core.setValue(0.90)
        self.core.setToolTip(
            "Confidence a pixel needs to seed a building. Lower finds more and "
            "merges more terraces; higher is cleaner but loses small houses.")
        f.addRow("Seed confidence", self.core)

        self.gsd = QDoubleSpinBox()
        self.gsd.setRange(0.0, 1.0)
        self.gsd.setSingleStep(0.005)
        self.gsd.setDecimals(3)
        self.gsd.setValue(0.125)
        self.gsd.setToolTip(
            "Ground resolution the model reads at, m/px. 0.125 measured best; "
            "this is the single most sensitive setting.")
        f.addRow("Working resolution", self.gsd)

        # Road controls. Hidden for building tasks and vice versa: the previous
        # version showed "Seed confidence" and "Square off to rectilinear
        # outlines" while Road extraction was selected, which are meaningless
        # there and were quietly sent to a model that ignores them.
        self.road_reg = QComboBox()
        self.road_reg.addItems([lbl for lbl, _ in ROAD_REG])
        self.road_reg.setToolTip(
            "Smooth follows the model's own outline. Corridor rebuilds the "
            "carriageway from a smoothed centreline - cleaner to look at, "
            "marginally worse against the labels. Centrelines come back "
            "either way.")
        self.row_road_reg = f.addRow("Road shape", self.road_reg) or self.road_reg
        self._rows = f
        v.addWidget(opt)
        self.model.currentIndexChanged.connect(self._model_changed)
        # Changing the earlier epoch has to rebuild the later one's list, or
        # the layer just chosen stays offered as its own comparison.
        self.imagery.currentIndexChanged.connect(self._fill_imagery_b)

        # run
        self.btn_run = QPushButton(QIcon(ICON), "Run on this area")
        self.btn_run.clicked.connect(self.run)
        v.addWidget(self.btn_run)
        self.btn_stop = QPushButton("Stop")
        self.btn_stop.clicked.connect(self.stop)
        self.btn_stop.setVisible(False)
        v.addWidget(self.btn_stop)

        self.bar = QProgressBar()
        self.bar.setVisible(False)
        v.addWidget(self.bar)

        # results
        res = QGroupBox("Results")
        rl = QVBoxLayout(res)
        self.count = QLabel("—")
        rl.addWidget(self.count)
        # What each colour on the map means, with its area or count - the
        # Layers panel shows this for a class map but not for the polygon
        # layers, and nothing on the panel said it at all.
        self.key = QLabel("")
        self.key.setTextFormat(Qt.RichText)
        self.key.setWordWrap(True)
        rl.addWidget(self.key)
        row = QHBoxLayout()
        row.addWidget(QLabel("Opacity"))
        self.opacity = QSlider(Qt.Horizontal)
        self.opacity.setRange(0, 100)
        self.opacity.setValue(55)
        self.opacity.valueChanged.connect(self._set_opacity)
        row.addWidget(self.opacity, 1)
        rl.addLayout(row)
        self.btn_height = QPushButton("Measure heights")
        self.btn_height.clicked.connect(self.measure_heights)
        self.btn_height.setEnabled(False)
        self.btn_height.setToolTip(
            "Asks the DSM machine for a height per building, through the model "
            "server - the same route the web app uses, so the two cannot "
            "disagree. Needs that second machine to be on; if it is not, this "
            "says so and the footprints are unaffected.")
        rl.addWidget(self.btn_height)

        self.btn_export = QPushButton("Export…")
        self.btn_export.clicked.connect(self.export)
        self.btn_export.setEnabled(False)
        rl.addWidget(self.btn_export)
        v.addWidget(res)

        # Past runs: everything finished on the server - from the web app, this
        # panel or a script - opened here with every attribute, the server's
        # own colours and its image in the title. Without this a run could only
        # be seen in QGIS by the panel that started it.
        past = QGroupBox("Past runs")
        pl = QVBoxLayout(past)
        self.runs = QComboBox()
        self.runs.setToolTip("Finished runs on the server, newest first: model · image · count · when.")
        pl.addWidget(self.runs)
        row = QHBoxLayout()
        self.btn_runs = QPushButton("Refresh")
        self.btn_runs.clicked.connect(self._refresh_runs)
        self.btn_open = QPushButton("Open on map")
        self.btn_open.clicked.connect(self.open_run)
        row.addWidget(self.btn_runs)
        row.addWidget(self.btn_open, 1)
        pl.addLayout(row)
        # A 3D city model run opens as its own QGIS project: the models, the
        # objects and the imagery, with a 3D view already open on them.
        self.btn_open3d = QPushButton("Open 3D in QGIS")
        self.btn_open3d.setToolTip(
            "For a 3D city model run: packs it on the server if needed, downloads "
            "and unpacks it (Documents/Urbanly 3D), then opens it here with the "
            "3D view showing the models. Replaces the current project.")
        self.btn_open3d.clicked.connect(self.open_3d_run)
        self.btn_open3d.setEnabled(False)
        pl.addWidget(self.btn_open3d)
        self.runs.currentIndexChanged.connect(self._runs_pick)
        v.addWidget(past)

        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(90)
        v.addWidget(self.log)
        v.addStretch(1)

    # ── server ──────────────────────────────────────────────────
    # ── which controls belong to which model ───────────────────
    def _is_road(self):
        return (self.model.currentData() or "") in ROAD_TASKS

    def _task_meta(self, key=None, default=None):
        """What the server said about the selected task.

        The panel used to keep its own copy of every fact about every model
        and compare notes with the server by eye. /area/tasks reports `kind`,
        `needs` and `picks`, so the only honest source is the server that is
        about to run the job.
        """
        t = (getattr(self, "_tasks_meta", {}) or {}).get(
            self.model.currentData() or "", {})
        return t if key is None else t.get(key, default)

    def _is_raster(self):
        return task_is_raster(getattr(self, "_tasks_meta", {}),
                              self.model.currentData() or "")

    def _is_upload(self):
        return task_is_upload(self.model.currentData() or "")

    def _wants_date(self):
        return task_wants_date(getattr(self, "_tasks_meta", {}),
                               self.model.currentData() or "")

    def _needs_server_epoch_b(self):
        return task_needs_server_epoch_b(getattr(self, "_tasks_meta", {}),
                                         self.model.currentData() or "")

    def _wants_epochs(self):
        return task_wants_epochs(getattr(self, "_tasks_meta", {}),
                                 self.model.currentData() or "")

    def _is_building(self):
        return (self.model.currentData() or "") in BUILDING_TASKS

    def _fill_epochs(self):
        meta, tid = getattr(self, "_tasks_meta", {}), self.model.currentData() or ""
        # The web app's defaults - the counted survey against the newest
        # surface - unless the operator has already chosen.
        for box, later, default in ((self.epoch_a, False, "survey_2017"),
                                    (self.epoch_b, True, "sat26")):
            keep = box.currentData() or default
            box.clear()
            for label, eid in epoch_entries(meta, tid, later=later):
                box.addItem(label, eid)
            i = box.findData(keep)
            if i >= 0:
                box.setCurrentIndex(i)

    def _is_two_epoch(self):
        """Two rasters uploaded from this project and compared.

        Server-side change products also compare two dates, but they take two
        imagery ids from the server's catalogue and are NOT this. Deriving
        this from the server's `needs` would route them into the upload path,
        which answers a different endpoint.
        """
        return (self.model.currentData() or "") in TWO_EPOCH_TASKS

    def _noun(self):
        if self._is_two_epoch():
            return "change map"
        if self._is_raster():
            return "class map"
        if self._is_road():
            return "roads"
        return {"hisup": "buildings", "parking": "parking lots", "openplot": "open plots",
                "floorchange": "buildings"}.get(self.model.currentData() or "", "features")

    def _model_changed(self):
        """Show only the parameters the selected model actually reads.

        The server hands each task the parameters it knows and ignores the
        rest, so sending the wrong ones is harmless - but showing them is not.
        A "Seed confidence" spinner beside Road extraction says the number does
        something, and it does not.
        """
        road = self._is_road()
        raster = self._is_raster()
        two = self._is_two_epoch()
        if hasattr(self, "imagery"):
            self._fill_imagery()
        # The second epoch box only makes sense for a two-date comparison.
        # Leaving it visible for the others would be a control that silently
        # does nothing, which is the same mistake as the spinner below.
        if hasattr(self, "imagery_b"):
            # Either kind of comparison needs it: two uploads, or two of the
            # server's own rasters. Only the source of the list differs.
            pair = two or self._needs_server_epoch_b()
            self.imagery_b.setVisible(pair)
            lbl = self._rows.labelForField(self.imagery_b)
            if lbl is not None:
                lbl.setVisible(pair)
            lbl = self._rows.labelForField(self.imagery)
            if lbl is not None:
                lbl.setText("Earlier date" if pair else "Imagery")
        # Land cover reads none of the building controls, and the working
        # resolution one is worse than useless there: it is sent as a floor the
        # server may not coarsen, which is what made large AOIs fail. Hiding it
        # and sending nothing lets the job size itself.
        # Only the building detector reads these; parking, open plots, the
        # change products and floor change ignore them on the server.
        for w in (self.quality, self.method, self.regularize, self.core, self.gsd):
            show = self._is_building()
            w.setVisible(show)
            lbl = self._rows.labelForField(w)
            if lbl is not None:
                lbl.setVisible(show)
        self.road_reg.setVisible(road)
        lbl = self._rows.labelForField(self.road_reg)
        if lbl is not None:
            lbl.setVisible(road)
        # The satellite pass box, for the one task that reads one.
        if hasattr(self, "date"):
            wants = self._wants_date()
            self.date.setVisible(wants)
            lbl = self._rows.labelForField(self.date)
            if lbl is not None:
                lbl.setVisible(wants)
            if wants and self.date.count() == 0:
                self._fill_dates()
        # Floor change: two record boxes, and no imagery - it reads none.
        if hasattr(self, "epoch_a"):
            want_ep = self._wants_epochs()
            for box in (self.epoch_a, self.epoch_b):
                box.setVisible(want_ep)
                lbl = self._rows.labelForField(box)
                if lbl is not None:
                    lbl.setVisible(want_ep)
            if want_ep:
                self._fill_epochs()
            if hasattr(self, "imagery"):
                self.imagery.setVisible(not want_ep)
                lbl = self._rows.labelForField(self.imagery)
                if lbl is not None:
                    lbl.setVisible(not want_ep)
        # Heights come from a DSM of rooftops; only building footprints have them.
        if hasattr(self, "btn_height"):
            self.btn_height.setVisible(self._is_building())
        if self.layer is None:
            self.count.setText(f"0 {self._noun()}")

    def refresh_models(self):
        # processEvents below lets a second refresh start inside this one -
        # the one queued at start-up, or a second click on Check - and both
        # then filled the list, so every model was offered twice.
        if getattr(self, "_refreshing", False):
            return
        self._refreshing = True
        try:
            self._refresh_models()
        finally:
            self._refreshing = False

    def _refresh_models(self):
        asked = self.server.currentText().strip()
        self.model.clear()
        self.server_note.setText("looking…")
        self.server_note.setStyleSheet("color: grey;")
        QgsApplication.processEvents()
        url = client.resolve(asked)
        self.resolved = url
        try:
            h = client.health(url, timeout=8)
            tasks = client.tasks(url, timeout=10)
        except client.ServerError as e:
            self.server_note.setText(
                f"✗ {e}" + "\n\n"
                + ("No server found. Start it with start_everything.bat on the "
                   "machine that has the GPU — it publishes its own address, "
                   "which this panel looks up."
                   if asked.lower() in ("", "auto") else
                   "Or set this back to \"auto\" to look the address up."))
            self.server_note.setStyleSheet("color: #b91c1c;")
            return
        # Keep the server's own description of each task. kind, needs and
        # picks all used to be written down here as well and compared by eye;
        # the copy is what drifted, so there is no longer a copy.
        self._tasks_meta = {t.get("id"): t for t in tasks}
        for t in tasks:
            label = t["label"]
            if t.get("available") is False:
                # Offered but struck through in words, not hidden. A task
                # missing because its credentials are unset is a thing the
                # operator can fix; silently dropping it says nothing.
                why = t.get("unavailable_why") or "not available on this server"
                label = "%s — %s" % (label, why)
            self.model.addItem(label, t["id"])
            if t.get("note"):
                self.model.setItemData(self.model.count() - 1, t["note"],
                                       Qt.ToolTipRole)
            if t.get("available") is False:
                item = self.model.model().item(self.model.count() - 1)
                if item is not None:
                    item.setEnabled(False)

        self._refresh_imagery(url)
        self._model_changed()
        self._refresh_runs()
        gpu = (h.get("gpu") or {}).get("name")
        where = f"\n{url}" if asked.lower() in ("", "auto") else ""
        self.server_note.setText(f"✓ {h.get('device', '?')}"
                                 + (f" · {gpu}" if gpu else "") + where)
        self.server_note.setStyleSheet("color: #15803d;")

    # ── area ────────────────────────────────────────────────────
    # ── running on a raster that is open in QGIS, not on the server ─────
    #
    # Land cover and water change both take this path: the AOI is clipped out
    # of the layer here, posted as an upload, and the raster that comes back
    # is georeferenced with the clip's own transform. The other models answer
    # with vectors from a server-side job and have no equivalent endpoint.
    #
    # The three steps below are shared rather than copied. The first draft of
    # water change duplicated them, and a copy of the colour-table ordering
    # rule is a copy that can be fixed in one place and left wrong in the
    # other.

    def _clip_to_aoi(self, layer_id, what="image"):
        """Clip one open QGIS raster to the drawn AOI.

        Returns a dict with the clip's path and geotransform, or None - having
        already reset the run UI and said why, so the caller just returns.
        """
        import tempfile
        from osgeo import gdal

        lyr = QgsProject.instance().mapLayer(layer_id)
        if lyr is None:
            self._reset_run_ui()
            self._log("That QGIS layer is gone.")
            return None

        src = lyr.source().split("|")[0]
        geom = self._aoi_geojson()
        if not geom:
            self._reset_run_ui()
            self._log("Draw an area first.")
            return None

        # The AOI is in EPSG:4326; the file is in its own CRS.
        ring = geom["geometry"]["coordinates"][0]
        wgs = QgsCoordinateReferenceSystem("EPSG:4326")
        tr = QgsCoordinateTransform(wgs, lyr.crs(), QgsProject.instance())
        xs, ys = [], []
        for x, y in ring:
            pt = tr.transform(QgsPointXY(float(x), float(y)))
            xs.append(pt.x()); ys.append(pt.y())
        ulx, uly, lrx, lry = min(xs), max(ys), max(xs), min(ys)

        px = lyr.rasterUnitsPerPixelX() or 0.0
        # Metres per layer unit: 1 in a projected CRS, about 111 km per
        # degree (narrowing with latitude) in a geographic one. Without this a
        # layer in degrees reported a "resolution" of 0.0000005.
        if lyr.crs().isGeographic():
            lat = (uly + lry) / 2.0
            m_per_unit = 111320.0 * max(0.1, math.cos(math.radians(lat)))
        else:
            m_per_unit = 1.0
        native_m = px * m_per_unit
        wpx = int(abs(lrx - ulx) / px) if px else 0
        hpx = int(abs(uly - lry) / px) if px else 0
        self._log("Clipping %s (%s) — %d x %d px at %.2f m"
                  % (lyr.name(), what, wpx, hpx, native_m))

        # Sent no finer than CLIP_MIN_GSD_M. Land cover reads at 20 cm, so a
        # 3-6 cm drone layer sent as it is costs 10-40 times the upload for
        # nothing - and a whole 500 m drone clip at 6 cm is over the tunnel's
        # 100 MB request limit. Coarser layers go as they are. 8192 px a side
        # stays the hard cap the predict endpoints enforce.
        opts = {"format": "GTiff", "projWin": [ulx, uly, lrx, lry],
                "projWinSRS": lyr.crs().toWkt(), "bandList": [1, 2, 3],
                "resampleAlg": "average",
                "creationOptions": ["COMPRESS=DEFLATE"]}
        step = px
        if native_m and native_m < CLIP_MIN_GSD_M:
            step = px * CLIP_MIN_GSD_M / native_m
        cap = 8192
        if step and max(abs(lrx - ulx), abs(uly - lry)) / step > cap:
            step = max(abs(lrx - ulx), abs(uly - lry)) / cap
        if step and step != px:
            opts["width"] = max(1, int(round(abs(lrx - ulx) / step)))
            opts["height"] = max(1, int(round(abs(uly - lry) / step)))
            self._log("   sent at %.2f m (%d x %d px) — the model reads at about 0.2 m"
                      % (step * m_per_unit, opts["width"], opts["height"]))

        clip = os.path.join(tempfile.gettempdir(),
                            "urbanly_clip_%s_%s.tif" % (what, layer_id[:8]))
        try:
            ds = gdal.Translate(clip, src, **opts)
            if ds is None:
                raise RuntimeError("GDAL could not clip that area out of the layer")
            gt_ = ds.GetGeoTransform()
            out = {"path": clip, "gt": gt_,
                   "wkt": ds.GetProjection(), "cw": ds.RasterXSize,
                   "ch": ds.RasterYSize, "px": px, "layer": lyr,
                   # The clip's own pixel, in metres - what the model is told.
                   "gsd_m": abs(gt_[1]) * m_per_unit}
            ds = None
        except Exception as e:
            self._reset_run_ui()
            self._log("Clip failed: %s" % e)
            return None
        self._log("   uploading %.1f MB…" % (os.path.getsize(clip) / 1e6))
        return out

    def _georeference(self, b64, clip, rows, out_name):
        """Give a returned class/change PNG the clip's position, and write it.

        Returns the GeoTIFF's path, or None (having already said why).
        """
        from osgeo import gdal

        png = os.path.splitext(clip["path"])[0] + "_%s.png" % out_name
        with open(png, "wb") as fh:
            fh.write(base64.b64decode(b64))

        # The model may have worked at a different size, so the pixel size is
        # scaled by the ratio rather than copied - copying it is how a result
        # ends up the right shape in the wrong place. Water change makes that
        # the normal case rather than the exception: its shared grid is the
        # COARSER of the two epochs, so the result rarely matches either clip.
        out_tif = os.path.splitext(clip["path"])[0] + "_%s.tif" % out_name
        gt = clip["gt"]
        png_ds = gdal.Open(png)
        if png_ds is None:
            self._log("Could not read the raster the server sent back.")
            return None
        lw, lh = png_ds.RasterXSize, png_ds.RasterYSize
        drv = gdal.GetDriverByName("GTiff")
        dst = drv.Create(out_tif, lw, lh, 1, gdal.GDT_Byte, ["COMPRESS=DEFLATE"])
        dst.SetGeoTransform((gt[0], gt[1] * clip["cw"] / float(lw), gt[2],
                             gt[3], gt[4], gt[5] * clip["ch"] / float(lh)))
        dst.SetProjection(clip["wkt"])
        band = dst.GetRasterBand(1)

        # Colour table BEFORE the pixels, and this order is not a style
        # preference. A palette sets the TIFF PhotometricInterpretation tag,
        # which libtiff will not let you change once data has been written -
        # the other order dies with
        #   TIFFSetField: Cannot modify tag "PhotometricInterpretation"
        #                 while writing
        # and loses the whole result at the last step. Reproduced both ways in
        # QGIS's own GDAL before fixing.
        #
        # The colours come from the legend in the response, not a copy kept
        # here: a second palette is a second palette that can drift. Class 0
        # is transparent in both models - "unknown" for land cover, "no water"
        # for water change - so the imagery stays visible underneath.
        #
        # The per-class alpha below is set but does NOT survive the write: a
        # TIFF ColorMap tag is RGB only, so everything except the nodata class
        # reads back opaque. Measured, not assumed - a round trip through
        # QGIS's own GDAL returns 255 for a class written as 235. It is left
        # in because it costs nothing and is right if the format ever carries
        # it; what actually keeps the result readable as an overlay is class 0
        # being nodata, which is most of the raster.
        ct = gdal.ColorTable()
        for r in (rows or []):
            h = (r.get("color") or "").lstrip("#")
            if len(h) != 6:
                continue
            rgb = tuple(int(h[k:k + 2], 16) for k in (0, 2, 4))
            ct.SetColorEntry(int(r.get("id", 0)),
                             rgb + (0 if r.get("name") in ("unknown", "no water")
                                    else int(r.get("alpha", 255)),))
        band.SetRasterColorTable(ct)
        band.SetNoDataValue(0)
        band.WriteArray(png_ds.GetRasterBand(1).ReadAsArray())
        band = None; dst = None; png_ds = None
        return out_tif

    def _style_class_raster(self, layer, rows):
        """Give a class raster a paletted renderer with labelled classes.

        A GeoTIFF colour table makes QGIS draw the right colours, but its
        legend entry is just the raster name - the Layers panel shows no key,
        so nothing on screen says which colour is "encroached" and which is
        "receded". A paletted renderer carries a LABEL per value, and that is
        what QGIS prints in the legend, in the print layout and in the map
        export.

        Falls back silently to the colour table if this QGIS cannot build the
        renderer: a drawn-but-unlabelled layer beats an exception.
        """
        try:
            from qgis.core import (QgsPalettedRasterRenderer,
                                   QgsRasterShader, QgsColorRampShader)
        except ImportError:
            return False
        classes = []
        for r in (rows or []):
            try:
                v = int(r.get("id", -1))
            except (TypeError, ValueError):
                continue
            # Value 0 is "nothing here" in both models and is drawn
            # transparent; listing it would put a meaningless row at the top
            # of every legend.
            if v <= 0:
                continue
            h = (r.get("color") or "").lstrip("#")
            if len(h) != 6:
                continue
            col = QColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
            name = r.get("label") or r.get("name") or str(v)
            area = r.get("area_ha")
            if isinstance(area, (int, float)) and area > 0:
                name = "%s  (%.2f ha)" % (name, area)
            elif isinstance(r.get("percent"), (int, float)):
                name = "%s  (%.1f%%)" % (name, r["percent"])
            classes.append(QgsPalettedRasterRenderer.Class(v, col, name))
        if not classes:
            return False
        try:
            layer.setRenderer(QgsPalettedRasterRenderer(
                layer.dataProvider(), 1, classes))
            layer.triggerRepaint()
            return True
        except Exception:
            return False

    def _run_on_qgis_layer(self, layer_id, url):
        """Classify the AOI out of a QGIS layer the server does not have."""
        if not self._is_upload():
            self._reset_run_ui()
            QMessageBox.information(
                self, "Not supported for this model",
                "Running on a QGIS layer is implemented for Land cover and "
                "Water change only. For the other models, pick a Server "
                "entry, or ingest the raster so it joins the server's "
                "catalogue.")
            return

        clip = self._clip_to_aoi(layer_id)
        if clip is None:
            return

        try:
            res = client.landcover_predict(clip["path"], server=url,
                                           gsd=(clip.get("gsd_m") or None))
        except Exception as e:
            self._reset_run_ui()
            self._log("The server refused the upload: %s" % str(e)[:200])
            return

        b64 = res.get("classes_png")
        if not b64:
            # An older server only returned the class map alongside the RGB
            # overlay. Ask again the expensive way rather than fail: the
            # overlay is wasted bytes here, but a result beats an error.
            self._log("   server did not send a class map; retrying with overlay…")
            try:
                res = client.landcover_predict(clip["path"], server=url,
                                               gsd=(clip.get("gsd_m") or None),
                                               want_overlay=True, preview_max=256)
            except Exception as e:
                self._reset_run_ui()
                self._log("Retry failed: %s" % str(e)[:200])
                return
            b64 = res.get("classes_png")
        if not b64:
            self._reset_run_ui()
            self._log("The server returned no class map.")
            return

        rows_all = res.get("classes") or []
        out_tif = self._georeference(b64, clip, rows_all, "classes")
        if out_tif is None:
            self._reset_run_ui()
            return

        name = clip["layer"].name()
        out = QgsRasterLayer(out_tif, "Land cover — %s" % name)
        if not out.isValid():
            self._reset_run_ui()
            self._log("QGIS could not open %s" % out_tif)
            return
        self._style_class_raster(out, rows_all)
        out.setOpacity(self.opacity.value() / 100.0)
        QgsProject.instance().addMapLayer(out)
        self.result_layers.append(out)
        self.class_raster = out_tif
        rows = [r for r in rows_all
                if r.get("name") != "unknown" and (r.get("percent") or 0) > 0.05]
        rows.sort(key=lambda r: -(r.get("percent") or 0))
        self.class_rows = rows
        for r in rows:
            ha = r.get("area_ha")
            self._log("   %-12s %5.1f%%%s" % (r.get("name"), r.get("percent") or 0,
                                              ("  %.1f ha" % ha) if ha else ""))
        self._reset_run_ui()
        self.btn_export.setEnabled(True)
        self.count.setText("class map")
        self._log("Finished — class raster from %s added to the map." % name)

    def _run_waterchange_on_qgis_layers(self, layer_a_id, layer_b_id, url):
        """Compare two open QGIS rasters over the drawn AOI.

        Both epochs are clipped to the same area and posted together, so the
        server puts them on one grid and classifies both with the same model.
        Sending them as two separate land-cover runs and differencing here
        would be the same arithmetic over two independently chosen working
        resolutions, which measures the resampling as much as the water.
        """
        clip_a = self._clip_to_aoi(layer_a_id, "earlier")
        if clip_a is None:
            return
        clip_b = self._clip_to_aoi(layer_b_id, "later")
        if clip_b is None:
            return

        name_a = clip_a["layer"].name()
        name_b = clip_b["layer"].name()
        self._log("Comparing %s → %s — the model runs over both, so give it "
                  "a minute or two." % (name_a, name_b))

        # gsd is deliberately not sent: it applies to BOTH images, so forcing
        # one layer's pixel size onto the other would be a lie about the
        # coarser one and every area would come out wrong. A clip out of a
        # QGIS layer is a GeoTIFF and carries its own.
        try:
            res = client.waterchange_predict(clip_a["path"], clip_b["path"],
                                             server=url)
        except Exception as e:
            self._reset_run_ui()
            self._log("The server refused the upload: %s" % str(e)[:200])
            return

        b64 = res.get("change_png")
        if not b64:
            self._reset_run_ui()
            self._log("The server returned no change map.")
            return

        rows_all = res.get("classes") or []
        # The change map comes back on the SHARED grid, which may match
        # neither clip. _georeference scales by the ratio, so either clip
        # places it correctly - they were cut from one AOI.
        out_tif = self._georeference(b64, clip_a, rows_all, "waterchange")
        if out_tif is None:
            self._reset_run_ui()
            return

        out = QgsRasterLayer(out_tif, "Water change — %s → %s" % (name_a, name_b))
        if not out.isValid():
            self._reset_run_ui()
            self._log("QGIS could not open %s" % out_tif)
            return
        self._style_class_raster(out, rows_all)
        out.setOpacity(self.opacity.value() / 100.0)
        QgsProject.instance().addMapLayer(out)
        self.result_layers.append(out)
        self.class_raster = out_tif

        st = res.get("stats") or {}
        a_m2 = st.get("water_area_a_m2") or 0
        b_m2 = st.get("water_area_b_m2") or 0
        pct = st.get("net_change_pct")
        self._log("   water %.2f ha → %.2f ha   %+.2f ha%s"
                  % (a_m2 / 1e4, b_m2 / 1e4, (b_m2 - a_m2) / 1e4,
                     ("  (%+.1f%%)" % pct) if pct is not None else ""))
        rows = [r for r in rows_all
                if r.get("name") != "no water" and (r.get("area_m2") or 0) > 0]
        self.class_rows = rows
        for r in rows:
            self._log("   %-13s %9.0f m2  %6.2f ha"
                      % (r.get("label") or r.get("name"),
                         r.get("area_m2") or 0, r.get("area_ha") or 0))
        # Worth saying every run rather than hoping it is remembered: a thin
        # rim of change along a shoreline is the two dates not lining up, and
        # a bund exposed by falling water classifies as built ground, so real
        # recession can read as encroachment.
        self._log("   Check encroachment along a shoreline against the "
                  "imagery before reporting it.")
        self._reset_run_ui()
        self.btn_export.setEnabled(True)
        self.count.setText("change map")
        self._log("Finished — change raster added to the map.")

    # ── rasters open in QGIS that the server does not have ─────────
    def _registry(self):
        """{cache key: [model-server imagery ids]} for rasters already sent."""
        try:
            reg = json.loads(QSettings().value("urbanly/registered", "{}") or "{}")
        except ValueError:
            return {}
        return {k: (v if isinstance(v, list) else [v]) for k, v in reg.items()}

    def _server_ids(self):
        return {r.get("id") for r in getattr(self, "_server_rows", [])}

    def _remember(self, key, gid):
        reg = self._registry()
        reg[key] = [gid] + [g for g in reg.get(key, []) if g != gid][:4]
        QSettings().setValue("urbanly/registered", json.dumps(reg))
        self._refresh_imagery()

    def _layer_src(self, lyr):
        return lyr.source().split("|")[0]

    def _layer_bounds(self, lyr):
        """The layer's footprint as (west, south, east, north) in EPSG:4326."""
        tr = QgsCoordinateTransform(lyr.crs(), QgsCoordinateReferenceSystem("EPSG:4326"),
                                    QgsProject.instance())
        r = tr.transformBoundingBox(lyr.extent())
        return (r.xMinimum(), r.yMinimum(), r.xMaximum(), r.yMaximum())

    def _layer_gsd(self, lyr):
        px = lyr.rasterUnitsPerPixelX() or 0.0
        if lyr.crs().isGeographic():
            c = lyr.extent().center().y()
            return px * 111320.0 * max(0.1, math.cos(math.radians(c)))
        return px

    def _known_gid(self, lyr):
        """The server id this layer was registered under, if the server still has it."""
        return REG.known_id(self._registry().get(REG.cache_key(self.resolved, self._layer_src(lyr))),
                            self._server_ids())

    def _hidden_layers(self):
        return {l.id() for l in self._qgis_rasters() if self._known_gid(l)}

    def _poll_server_imagery(self):
        if self.task is None and self.resolved and self.isVisible():
            self._refresh_imagery()

    def _upload_token(self, url):
        """The server's upload key: asked for once, then remembered.

        Writes to the server need it - its address is public, and an open
        upload would be free disk for anyone. On the A100 it is in
        upload.env beside the code; the webapp's Uploaded imagery uses the same.
        """
        try:
            cfg = client.upload_config(url, timeout=15)
        except client.ServerError as e:
            QMessageBox.information(
                self, "This server cannot take new images",
                "The image is not on the server and this server does not "
                "accept uploads (%s). Pick an image from the server's list, "
                "or run on a server that is newer." % e)
            return None
        if not cfg.get("enabled"):
            QMessageBox.information(
                self, "Uploads are switched off",
                "The image is not on the server, and uploads are switched off "
                "there (no upload key is set on the server).")
            return None
        tok = (QSettings().value("urbanly/upload_key", "") or "").strip()
        if tok:
            return tok
        tok, ok = QInputDialog.getText(
            self, "Upload key",
            "This image is not on the server yet, so it will be sent there "
            "first.\n\nEnter the server's upload key (asked once, then "
            "remembered on this computer):", QLineEdit.Password)
        tok = (tok or "").strip()
        if not ok or not tok:
            return None
        QSettings().setValue("urbanly/upload_key", tok)
        return tok

    def _registration(self, layer_id, param, url):
        """(server id, None) if the layer is already on the server, else
        (None, a registration for the job to carry out), or False if it
        cannot be sent - having already said why."""
        lyr = QgsProject.instance().mapLayer(layer_id)
        if lyr is None:
            QMessageBox.information(self, "Layer gone", "That QGIS layer is no longer in the project.")
            return False
        src = self._layer_src(lyr)
        bounds = self._layer_bounds(lyr)
        clip = clip_srs = None
        try:
            size = os.path.getsize(src)
        except OSError:
            size = 0
        if size > REG.WHOLE_MAX_BYTES:
            # Too big to send whole for one run: the drawn area plus a margin.
            ring = self._aoi_geojson()["geometry"]["coordinates"][0]
            tr = QgsCoordinateTransform(QgsCoordinateReferenceSystem("EPSG:4326"),
                                        lyr.crs(), QgsProject.instance())
            pts = [tr.transform(QgsPointXY(float(x), float(y))) for x, y in ring]
            m = REG.CLIP_MARGIN_M
            if lyr.crs().isGeographic():
                m = m / 111320.0
            xs, ys = [p.x() for p in pts], [p.y() for p in pts]
            clip = (min(xs) - m, max(ys) + m, max(xs) + m, min(ys) - m)
            clip_srs = lyr.crs().toWkt()
        key = REG.cache_key(url, src, clip)
        gid = REG.known_id(self._registry().get(key), self._server_ids())
        if gid:
            return gid, None
        tok = self._upload_token(url)
        if not tok:
            return False
        try:
            mtime = os.path.getmtime(src)
        except OSError:
            mtime = None
        return None, {
            "param": param, "src": src, "clip": clip, "clip_srs": clip_srs,
            "token": tok, "key": key, "bounds": bounds,
            "kind": REG.infer_kind(self._layer_gsd(lyr)),
            "district": REG.infer_district(bounds, getattr(self, "_server_rows", [])),
            "captured": REG.infer_year(lyr.name(), os.path.basename(src), mtime=mtime),
            "label": lyr.name() + (" (part)" if clip else ""),
        }

    def _auto_qgis(self):
        """Auto's fallback: the open raster under the area when the server has none there."""
        bb = self._aoi_wgs84().boundingBox()
        aoi = (bb.xMinimum(), bb.yMinimum(), bb.xMaximum(), bb.yMaximum())
        rasters = []
        for lyr in self._qgis_rasters():
            try:
                rasters.append((lyr.id(), self._layer_bounds(lyr), self._layer_gsd(lyr)))
            except Exception:
                continue
        return REG.auto_pick(aoi, getattr(self, "_server_rows", []), rasters)

    def _refresh_imagery(self, url=None):
        """Re-read the server's catalogue, then rebuild the Imagery box."""
        try:
            self._server_rows = client.imagery(url or self.resolved, timeout=10)
        except Exception:
            self._server_rows = getattr(self, "_server_rows", [])
        self._fill_imagery()
        return len(getattr(self, "_server_rows", []))

    def _qgis_rasters(self):
        """File-backed raster layers open in this project, top of the tree first.

        File-backed only: a WMS or an in-memory layer has no file to clip, so
        offering it would be a choice that cannot be acted on.
        """
        out = []
        root = QgsProject.instance().layerTreeRoot()
        for node in root.findLayers():
            lyr = node.layer()
            if not isinstance(lyr, QgsRasterLayer) or not lyr.isValid():
                continue
            src = lyr.source().split("|")[0]
            if not os.path.exists(src):
                continue
            out.append(lyr)
        return out

    def _fill_imagery(self):
        """Render imagery_entries() into the combo, keeping the selection."""
        want = self.imagery.currentData() if self.imagery.count() else None
        rasters = []
        for lyr in self._qgis_rasters():
            try:
                px = lyr.rasterUnitsPerPixelX()
            except Exception:
                px = 0
            rasters.append((lyr.id(), lyr.name(), px))
        entries = imagery_entries(self._is_upload(), rasters,
                                  getattr(self, "_server_rows", []),
                                  hide_layers=self._hidden_layers())
        self.imagery.blockSignals(True)
        self.imagery.clear()
        for label, data in entries:
            self.imagery.addItem(label, data)
        if want is not None:
            i = self.imagery.findData(want)
            if i >= 0:
                self.imagery.setCurrentIndex(i)
        self.imagery.blockSignals(False)
        self._fill_imagery_b()

    def _fill_imagery_b(self):
        """Render epoch_b_entries() into the second combo, keeping the choice."""
        if not hasattr(self, "imagery_b"):
            return
        want = self.imagery_b.currentData() if self.imagery_b.count() else None
        chosen = self.imagery.currentData() if self.imagery.count() else None
        exclude = chosen[1] if isinstance(chosen, tuple) and chosen[0] == "qgis" else None
        rasters = []
        for lyr in self._qgis_rasters():
            try:
                px = lyr.rasterUnitsPerPixelX()
            except Exception:
                px = 0
            rasters.append((lyr.id(), lyr.name(), px))
        self.imagery_b.blockSignals(True)
        self.imagery_b.clear()
        if self._needs_server_epoch_b():
            # A server-side comparison: both epochs are the server's own
            # rasters, so the box lists those and not the open project.
            entries = server_epoch_b_entries(
                getattr(self, "_server_rows", []),
                chosen if isinstance(chosen, str) else None,
                qgis_rasters=rasters, exclude_layer=exclude,
                hide_layers=self._hidden_layers())
        else:
            entries = epoch_b_entries(rasters, exclude)
        for label, data in entries:
            self.imagery_b.addItem(label, data)
        if want is not None:
            i = self.imagery_b.findData(want)
            if i >= 0:
                self.imagery_b.setCurrentIndex(i)
        self.imagery_b.blockSignals(False)

    def start_draw(self):
        self.prev_tool = self.canvas.mapTool()
        self.tool = DrawAOITool(self.canvas)
        self.tool.finished.connect(self._drawn)
        self.canvas.setMapTool(self.tool)
        self.area_note.setText("Click to add corners, right-click or Enter to finish, "
                               "Backspace to undo, Esc to cancel.")

    def _drawn(self, geom):
        if geom is not None:
            self.aoi_geom = geom
            self._dates_stale()
            self._show_aoi()
            self._describe_aoi()
        if self.prev_tool is not None:
            self.canvas.setMapTool(self.prev_tool)

    def use_layer(self):
        layer = self.iface.activeLayer()
        if not isinstance(layer, QgsVectorLayer) or layer.geometryType() != 2:
            # The active layer is often the result just added - a raster for a
            # land-cover run - so refusing outright and saying nothing else
            # reads as a dead button. Fall back to the project's polygon
            # layers: use the only one if there is only one, otherwise name
            # them so the operator knows what to select.
            polys = [l for l in QgsProject.instance().mapLayers().values()
                     if isinstance(l, QgsVectorLayer) and l.geometryType() == 2]
            if len(polys) == 1:
                layer = polys[0]
                self._log("Using the only polygon layer: %s" % layer.name())
            elif polys:
                QMessageBox.information(
                    self, "Pick a polygon layer",
                    "Select one of these in the Layers panel first:" + chr(10) + chr(10)
                    + chr(10).join("  - " + l.name() for l in polys[:12]))
                return
            else:
                QMessageBox.information(
                    self, "Pick a polygon layer",
                    "This project has no polygon layer to take an area from." + chr(10)
                    + "Use “Draw on map” instead, or load a polygon layer.")
                return
        feats = list(layer.selectedFeatures()) or list(layer.getFeatures())
        geoms = [f.geometry() for f in feats if not f.geometry().isEmpty()]
        if not geoms:
            QMessageBox.information(self, "Nothing to use", "That layer has no polygons.")
            return
        g = QgsGeometry.unaryUnion(geoms)
        tr = QgsCoordinateTransform(layer.crs(), self.canvas.mapSettings().destinationCrs(),
                                    QgsProject.instance())
        g.transform(tr)
        self.aoi_geom = g
        self._dates_stale()
        self._show_aoi()
        self._describe_aoi(f"from {layer.name()}")

    def _describe_aoi(self, extra=""):
        # Area in square kilometres, which is the unit the operator thinks in
        # and the one that predicts how long this will take.
        d = QgsCoordinateTransform(self.canvas.mapSettings().destinationCrs(), WGS84,
                                   QgsProject.instance())
        g = QgsGeometry(self.aoi_geom)
        g.transform(d)
        from qgis.core import QgsDistanceArea
        da = QgsDistanceArea()
        da.setSourceCrs(WGS84, QgsProject.instance().transformContext())
        da.setEllipsoid("WGS84")
        km2 = da.measureArea(g) / 1e6
        self.area_note.setText(f"Area ready{' ' + extra if extra else ''} — {km2:.3f} km²")
        self.area_note.setStyleSheet("color: #15803d;")

    def _show_aoi(self):
        self.aoi_band.reset(QgsWkbTypes.PolygonGeometry)
        if self.aoi_geom is not None:
            self.aoi_band.setToGeometry(self.aoi_geom, None)

    def clear_aoi(self):
        self.aoi_geom = None
        if self.tool:
            self.tool.reset()
            # Drop the drawing tool too, or the next click keeps adding
            # vertices to an area the operator just cleared.
            if self.canvas.mapTool() is self.tool:
                self.canvas.unsetMapTool(self.tool)
            self.tool = None
        self.aoi_band.reset(QgsWkbTypes.PolygonGeometry)
        self.area_note.setText("No area yet — draw one, or select a polygon layer.")
        self.area_note.setStyleSheet("color: grey;")

    def _dates_stale(self):
        """Forget the satellite passes: they were listed for another area."""
        if hasattr(self, "date") and self.date.isVisible():
            self._fill_dates()
        elif hasattr(self, "date"):
            self.date.clear()

    def _aoi_bbox(self):
        """(minx, miny, maxx, maxy) of the drawn area in EPSG:4326, or None."""
        if self.aoi_geom is None:
            return None
        try:
            d = QgsCoordinateTransform(
                self.canvas.mapSettings().destinationCrs(), WGS84,
                QgsProject.instance())
            g = QgsGeometry(self.aoi_geom)
            g.transform(d)
            r = g.boundingBox()
            return (r.xMinimum(), r.yMinimum(), r.xMaximum(), r.yMaximum())
        except Exception:
            return None

    def _fill_dates(self):
        """Ask the server which satellite passes cover the drawn area.

        Needs an area: the passes are the ones over THIS box, so with nothing
        drawn there is nothing to ask about, and the box says so rather than
        sitting empty with no explanation.
        """
        if not hasattr(self, "date"):
            return
        self.date.clear()
        bbox = self._aoi_bbox()
        if bbox is None:
            self.date.addItem("draw an area first, then press Check", None)
            return
        url = self.resolved or client.resolve(self.server.currentText())
        try:
            ans = client.sentinel_dates(bbox, server=url)
        except client.ServerError as e:
            self.date.addItem("could not reach the catalogue (%s)" % e, None)
            return
        if not ans.get("configured"):
            self.date.addItem(
                "unavailable - %s" % (ans.get("why")
                                      or "no Copernicus credentials"), None)
            return
        rows = ans.get("dates") or []
        if not rows:
            self.date.addItem(
                "no pass found - %s" % (ans.get("why") or "try a wider area"),
                None)
            return
        for r in rows:
            cc = r.get("cloud")
            self.date.addItem(
                "%s%s" % (r.get("date"),
                          "" if cc is None else "  ·  %g%% cloud" % cc),
                r.get("date"))

    def _aoi_wgs84(self):
        d = QgsCoordinateTransform(self.canvas.mapSettings().destinationCrs(), WGS84,
                                   QgsProject.instance())
        g = QgsGeometry(self.aoi_geom)
        g.transform(d)
        return g

    def _aoi_geojson(self):
        return {"type": "Feature", "properties": {}, "geometry": json.loads(self._aoi_wgs84().asJson())}

    def _unplaced_under_aoi(self):
        """Names of raster layers under the drawn area that have no location."""
        try:
            from osgeo import gdal
        except ImportError:
            return []
        canvas_crs = self.canvas.mapSettings().destinationCrs()
        box = self.aoi_geom.boundingBox()
        out = []
        for lyr in QgsProject.instance().mapLayers().values():
            if not isinstance(lyr, QgsRasterLayer) or lyr.providerType() != "gdal":
                continue
            try:
                ds = gdal.Open(lyr.dataProvider().dataSourceUri().split("|")[0])
                unplaced = ds is not None and raster_unplaced(
                    ds.GetProjection(), ds.GetGCPCount(),
                    ds.GetGeoTransform(can_return_null=True))
                ds = None
            except Exception:
                continue
            if not unplaced:
                continue
            # An unplaced raster is drawn in the canvas's own units, so its
            # extent compares with the area as it stands - no transform.
            if lyr.extent().intersects(box):
                out.append(lyr.name())
        return out

    def _where(self, west, south, east, north):
        return "%.5f N, %.5f E" % ((south + north) / 2, (west + east) / 2)

    # ── running ─────────────────────────────────────────────────
    def run(self):
        if self.aoi_geom is None:
            QMessageBox.information(self, "No area",
                                    "Draw an area, or select a polygon layer, first.")
            return
        if self.model.count() == 0:
            QMessageBox.information(self, "No models",
                                    "Check the server first — no model list yet.")
            return
        # Re-resolve rather than reusing what Check found. The free tunnel takes
        # a new hostname whenever the server restarts, and the old one stops
        # resolving entirely - so an address that was right when Check ran can
        # be dead by the time Run is pressed, which failed the job with
        # "getaddrinfo failed" while the server itself was perfectly fine.
        # resolve() is cheap and prefers localhost, so this costs nothing when
        # QGIS and the server share a machine.
        url = client.resolve(self.server.currentText())
        self.resolved = url
        unplaced = self._unplaced_under_aoi()
        if unplaced:
            QMessageBox.information(
                self, "This image has no location",
                "The area is drawn over %s, which has no coordinate system. "
                "QGIS lays such a file out at 0,0 in pixel units, so the area "
                "is not really over the place in the picture."
                % ", ".join("'%s'" % n for n in unplaced)
                + chr(10) + chr(10) +
                "Remove that layer, load the georeferenced copy of the image "
                "(a GeoTIFF that opens in the right place over the basemap), "
                "draw the area over that, and run again.")
            return
        if aoi_vs_image(self._aoi_geojson(), None) == "off-map":
            QMessageBox.information(
                self, "The area is not on the map",
                "The area you drew does not have real coordinates - this "
                "happens when it is drawn over a raster that has no "
                "coordinate system, which QGIS places at 0,0 in pixel units."
                + chr(10) + chr(10) +
                "Load the georeferenced copy of the image (a GeoTIFF that "
                "opens in the right place over the basemap), draw the area "
                "over that, and run again.")
            return
        if self._is_raster():
            # Nothing from the building controls applies, and work_gsd_m in
            # particular must NOT be sent: the server treats an explicit value
            # as a floor it may not coarsen, so passing this panel's 0.125 m
            # made every AOI over ~0.2 km2 fail with "82 megapixels ... needs
            # 1814 MB". Left unset, the job picks a resolution that fits and
            # says in its message when it had to coarsen.
            params = {}
        elif self._is_road():
            mode = ROAD_REG[self.road_reg.currentIndex()][1]
            params = {"reg_mode": mode, "regularize": mode != "none"}
        elif not self._is_building():
            # Parking, open plots, road change, floor change: each runs its
            # own pipeline and reads none of the building detector's controls
            # - the web app sends them nothing else either.
            params = {}
        else:
            scales, votes = QUALITY[self.quality.currentIndex()][1:]
            params = {
                "scales": [float(x) for x in scales.split(",")],
                "min_votes": votes,
                "core": self.core.value(),
                "work_gsd_m": self.gsd.value(),
                "regularize": self.regularize.isChecked(),
            }
            # Each choice only applies to its own kind of imagery; on the
            # other kind the server ignores it and runs its default.
            params.update(METHOD[self.method.currentIndex()][1])

        # The satellite pass, for the task that reads one. Refused rather
        # than defaulted: picking a date on the operator's behalf would hand
        # back a quality map for a day they did not choose, and a cloudy pass
        # looks like clean water nothing is wrong with.
        if self._wants_date():
            chosen_date = self.date.currentData()
            if not chosen_date:
                self._reset_run_ui()
                QMessageBox.information(
                    self, "No satellite pass chosen",
                    "%s reads Sentinel-2 for one date. Pick a pass in the "
                    "\u201cSatellite pass\u201d box - if it is empty, draw the "
                    "area first and press Check, which is what fills it."
                    % self.model.currentText())
                return
            params["date"] = chosen_date

        # Floor change: the two records to compare, as the web app sends them.
        if self._wants_epochs():
            ea, eb = self.epoch_a.currentData(), self.epoch_b.currentData()
            if not ea or not eb or ea == eb:
                QMessageBox.information(
                    self, "Pick two records",
                    "Building floor change compares two records of each "
                    "building's height. Choose different ones in "
                    "\u201cEarlier record\u201d and \u201cLater record\u201d.")
                return
            params["epoch_a"], params["epoch_b"] = ea, eb

        # Drop the previous run's result layers. Leaving them behind is how a
        # second road run reads as twice as many roads.
        for lyr in self.result_layers:
            try:
                QgsProject.instance().removeMapLayer(lyr.id())
            except Exception:
                pass
        self.result_layers = []
        self._new_layer()
        self.log.clear()
        self.bar.setValue(0)
        self.bar.setVisible(True)
        self.btn_run.setVisible(False)
        self.btn_stop.setVisible(True)

        self.job_id = None

        # Everything from here to addTask runs AFTER the panel has switched
        # itself into the running state, so anything that raises in between
        # leaves a progress bar, a live Stop button and no task behind it -
        # a panel that looks busy forever and a Stop that cannot work, because
        # self.task is still None. That is exactly what a NameError in this
        # block did. The job never started; the panel only looked like it had.
        try:
            # Which raster to run on. Blank means "let the server choose",
            # which is the finest one covering the area - the behaviour
            # before this control existed.
            if (hasattr(self, "imagery") and not self._is_upload()
                    and self.imagery.count() <= 1):
                # The server may have gained /area/imagery since this panel
                # loaded. One cheap GET beats telling the operator to press
                # Check. Only for server-side models - land cover's list comes
                # from the open project and never needs the server.
                self._refresh_imagery(url)
            chosen_img = (self.imagery.currentData()
                          if hasattr(self, "imagery") and not self._wants_epochs() else None)

            is_qgis = isinstance(chosen_img, tuple) and chosen_img[0] == "qgis"
            # _is_upload, not _is_raster. Water detection and water quality
            # draw class maps but read the server's own COGs, and demanding an
            # open QGIS layer from them would refuse to run a job the server
            # is perfectly able to do.
            if self._is_upload() and not is_qgis:
                # These models run on an open QGIS raster. Falling through here
                # would quietly queue a server job against whatever raster the
                # server thinks is best - the opposite of choosing.
                self._reset_run_ui()
                QMessageBox.information(
                    self, "No image selected",
                    "%s runs on a raster layer open in QGIS. Add one to the "
                    "project, then pick it in the %s box."
                    % (self.model.currentText(),
                       "Earlier date" if self._is_two_epoch() else "Imagery"))
                return

            if self._is_two_epoch():
                # Two dates, both chosen here. Checked before any clipping so
                # a missing second epoch costs a dialog, not several minutes.
                chosen_b = self.imagery_b.currentData()
                if not (isinstance(chosen_b, tuple) and chosen_b[0] == "qgis"):
                    self._reset_run_ui()
                    QMessageBox.information(
                        self, "No second image",
                        "%s compares two dates. Pick the later one in the "
                        "“Compare with” box - it has to be a raster "
                        "open in this project too."
                        % self.model.currentText())
                    return
                if chosen_b[1] == chosen_img[1]:
                    self._reset_run_ui()
                    QMessageBox.information(
                        self, "Same image twice",
                        "Both boxes name the same layer, so there is nothing "
                        "to compare. Pick a different later date.")
                    return
                self._run_waterchange_on_qgis_layers(chosen_img[1], chosen_b[1], url)
                return

            if is_qgis and self._is_upload():
                # A layer the server has never seen. Clip and upload instead
                # of queuing an area job, which can only read the server's
                # own catalogue.
                self._run_on_qgis_layer(chosen_img[1], url)
                return

            # Server-side models on an image the server does not have: it is
            # sent there first (by the job, off the GUI thread) and the run
            # then reads it like any other. Auto reaches for an open raster
            # only when nothing on the server covers the area.
            registrations = []
            aoi = self._aoi_geojson()
            if chosen_img is None and not self._wants_epochs() and hasattr(self, "imagery"):
                lid = self._auto_qgis()
                if lid:
                    lyr = QgsProject.instance().mapLayer(lid)
                    self._log("Auto: the server has no image over this area - using "
                              "%s, open in QGIS" % (lyr.name() if lyr else lid))
                    chosen_img, is_qgis = ("qgis", lid), True
            chosen_lid = chosen_img[1] if is_qgis else None
            if is_qgis:
                got = self._registration(chosen_img[1], "imagery_id", url)
                if got is False:
                    self._reset_run_ui()
                    return
                chosen_img, reg = got
                if reg:
                    registrations.append(reg)
                    self._log("Imagery: %s (not on the server yet - it is sent first, "
                              "filed as %s %s, %s)" % (reg["label"], reg["district"],
                                                       reg["captured"], reg["kind"]))
                    where = aoi_vs_image(aoi, reg["bounds"])
                    if where == "outside":
                        self._reset_run_ui()
                        QMessageBox.information(
                            self, "The area is not over this image",
                            "The area you drew does not overlap %s." % reg["label"])
                        return
                    if where == "partial":
                        g = self._aoi_wgs84().intersection(
                            QgsGeometry.fromRect(QgsRectangle(*reg["bounds"])))
                        if not g.isEmpty():
                            aoi = {"type": "Feature", "properties": {},
                                   "geometry": json.loads(g.asJson())}
                            self._log("   area trimmed to the image's footprint")

            if chosen_img:
                params["imagery_id"] = chosen_img
                self._log("Imagery: %s" % self.imagery.currentText())
                row = next((r for r in getattr(self, "_server_rows", [])
                            if r.get("id") == chosen_img), None)
                bounds = (row or {}).get("bounds")
                where = aoi_vs_image(aoi, bounds)
                if where == "outside":
                    self._reset_run_ui()
                    bb = self._aoi_wgs84().boundingBox()
                    here = self._where(bb.xMinimum(), bb.yMinimum(),
                                       bb.xMaximum(), bb.yMaximum())
                    QMessageBox.information(
                        self, "The area is not over this image",
                        "The area you drew does not overlap %s, so the model "
                        "would have nothing to read."
                        % (row.get("name") or chosen_img)
                        + chr(10) + chr(10) +
                        "Your area is at %s; the image is at %s (map CRS %s)."
                        % (here, self._where(*bounds),
                           self.canvas.mapSettings().destinationCrs().authid()
                           or "unknown")
                        + chr(10) + chr(10) +
                        "If the picture under your area is a copy with no "
                        "location, QGIS has put it in the wrong place: load "
                        "the georeferenced copy instead. Otherwise draw the "
                        "area over the image, or choose Auto.")
                    self._log("   area at %s, image at %s"
                              % (here, self._where(*bounds)))
                    return
                if where == "partial":
                    # Only the part over the image can be read. Sending the
                    # whole drawn area makes a small image a "large area"
                    # run of pieces that each find nothing.
                    g = self._aoi_wgs84().intersection(
                        QgsGeometry.fromRect(QgsRectangle(*bounds)))
                    if not g.isEmpty():
                        aoi = {"type": "Feature", "properties": {},
                               "geometry": json.loads(g.asJson())}
                        self._log("   area trimmed to the image's footprint")

            # The second epoch for a server-side comparison. Checked here
            # rather than left to the server, which answers "building change
            # needs two epochs: pass imagery_id_b" - true, and no use to
            # someone looking at a panel that never asked for one.
            if self._needs_server_epoch_b():
                other = self.imagery_b.currentData()
                if isinstance(other, tuple) and other[0] == "qgis":
                    if other[1] == chosen_lid:
                        self._reset_run_ui()
                        QMessageBox.information(
                            self, "Same image twice",
                            "Both boxes name the same raster, so there is nothing "
                            "to compare.")
                        return
                    else:
                        got = self._registration(other[1], "imagery_id_b", url)
                        if got is False:
                            self._reset_run_ui()
                            return
                        other, reg_b = got
                        if reg_b:
                            registrations.append(reg_b)
                            other = "pending:b"
                have_a = chosen_img or any(r["param"] == "imagery_id" for r in registrations)
                if not other or not have_a:
                    self._reset_run_ui()
                    QMessageBox.information(
                        self, "Two epochs needed",
                        "%s compares two dates. Choose the earlier raster in "
                        "\u201cEarlier date\u201d and the later one in "
                        "\u201cCompare with\u201d - both from the server's "
                        "catalogue."
                        % self.model.currentText())
                    return
                if other == chosen_img:
                    self._reset_run_ui()
                    QMessageBox.information(
                        self, "Same image twice",
                        "Both boxes name the same raster, so there is nothing "
                        "to compare.")
                    return
                if other != "pending:b":
                    params["imagery_id_b"] = other
                self._log("Compare with: %s" % self.imagery_b.currentText())

            self.task = AreaJobTask(url, self.model.currentData(), aoi, params,
                                    registrations=registrations)
            self.task.registered.connect(self._remember)
            self.task.started_job.connect(self._job_started)
            self.task.found.connect(self._add_buildings)
            self.task.note.connect(self._log)
            self.task.failed.connect(self._failed)
            self.task.progressChanged.connect(lambda p: self.bar.setValue(int(p)))
            self.task.taskCompleted.connect(self._done)
            self.task.taskTerminated.connect(self._done)
            self.settle_timer.start()
            QgsApplication.taskManager().addTask(self.task)
        except Exception as e:
            import traceback
            self._reset_run_ui()
            self._log("Could not start the job: %s" % e)
            QgsMessageLog.logMessage(traceback.format_exc(), "Building Delineator",
                                     Qgis.Critical)
            QMessageBox.warning(self, "Could not start", str(e))

    def _reset_run_ui(self):
        """Put the panel back to idle. Safe to call twice."""
        self.settle_timer.stop()
        self.bar.setVisible(False)
        self.btn_run.setVisible(True)
        self.btn_stop.setVisible(False)
        self.task = None
        self._refresh_key()

    def stop(self):
        if self.task:
            self.task.cancel()
            self._log("Stopping…")
            return
        # No task: the panel is wedged in the running state rather than
        # actually running something. Give the operator their buttons back
        # instead of a Stop that does nothing.
        self._reset_run_ui()
        self._log("Nothing was running — panel reset.")

    def _job_started(self, jid):
        self.job_id = jid

    def _load_result(self, title=None):
        """Fetch a result the job never streamed.

        Building runs publish each window as it finishes, so the map fills in
        while the model works. The road model does not - it writes its layers
        once, at the end - so the panel sat at "0 buildings" through a run that
        had in fact succeeded, and showed nothing when it finished. This is the
        other half: when nothing arrived live, ask for the finished result.
        """
        if not self.job_id:
            return 0
        try:
            fc = client.area_result(self.job_id, server=self.resolved)
        except client.ServerError as e:
            self._log(f"Could not fetch the result: {e}")
            return 0
        feats = fc.get("features") or []
        if not feats:
            return 0

        # Split by the layer each feature names - a road run returns polygons
        # and centrelines together, and a line in a polygon layer is dropped
        # silently by the provider, which is its own kind of invisible failure.
        groups = {}
        for ft in feats:
            name = str((ft.get("properties") or {}).get("layer") or "result").lower()
            groups.setdefault(name, []).append(ft)

        # The server's own colours for this job, where it has a key (change
        # products do), so QGIS and the web app paint a class the same way.
        legend = {}
        try:
            rows = (client.result_legend(self.job_id, server=self.resolved) or {}).get("classes", [])
            legend = {str(r.get("name") or "").lower(): r.get("color") for r in rows if r.get("color")}
        except Exception:
            pass

        # Field types by number (2 int, 6 double, 10 string): the same ids in
        # Qt 5's QVariant and Qt 6's QMetaType, so this runs on QGIS 3 and 4.
        total = 0
        self._full_layers = []
        title = title or self.model.currentText().split(" — ")[0]
        for name, items in sorted(groups.items()):
            colour = layer_colour(name, legend)
            kind = LAYER_STYLE.get(name, ("", "polygon"))[1]
            geom_kinds = {(f.get("geometry") or {}).get("type", "") for f in items}
            if kind != "line" and geom_kinds & {"LineString", "MultiLineString"}:
                kind = "line"
            if geom_kinds and geom_kinds <= {"Point", "MultiPoint"}:
                kind = "point"
            wkb = {"line": "MultiLineString", "point": "MultiPoint"}.get(kind, "MultiPolygon")
            lyr = QgsVectorLayer(f"{wkb}?crs=EPSG:4326",
                                 f"{title} — {name.replace('_', ' ')}", "memory")
            dp = lyr.dataProvider()
            # Every attribute the server wrote - survey fields, heights,
            # change verdicts - not just an id and an area. The layer is the
            # result; dropping its columns made it a picture of one.
            fields = attribute_fields(items)
            qf = [QgsField("fid", 2), QgsField("layer", 10)]
            qf += [QgsField(k, 6 if t == "double" else 10)
                   for k, t in fields if k not in ("fid",)]
            dp.addAttributes(qf)
            lyr.updateFields()
            names = [k for k, _ in fields if k != "fid"]
            types = dict(fields)
            made = []
            for i, ft in enumerate(items):
                g = QgsGeometry.fromWkt(_geojson_wkt(ft.get("geometry")))
                if g is None or g.isEmpty():
                    continue
                f = QgsFeature(lyr.fields())
                f.setGeometry(g)
                props = ft.get("properties") or {}
                f["fid"] = i + 1
                f["layer"] = name
                for k in names:
                    v = props.get(k)
                    if v is None or v == "":
                        continue
                    f[k] = float(v) if types.get(k) == "double" else str(v)
                made.append(f)
            if not made:
                continue
            dp.addFeatures(made)
            if kind == "line":
                lyr.renderer().setSymbol(
                    QgsLineSymbol.createSimple({"color": colour, "width": "0.6"}))
            elif kind == "point":
                pass                       # QGIS's default marker reads fine
            else:
                lyr.renderer().setSymbol(QgsFillSymbol.createSimple(
                    {"color": colour + ",90", "outline_color": colour,
                     "outline_width": "0.3"}))
            lyr.setOpacity(self.opacity.value() / 100.0)
            lyr.updateExtents()
            QgsProject.instance().addMapLayer(lyr)
            self.result_layers.append(lyr)
            self._full_layers.append(lyr)
            total += len(made)
            self._log(f"{len(made)} {name.replace('_', ' ')}")
        return total

    def _adopt_full_result(self):
        """Make the fully attributed layer the one Export and heights use."""
        full = getattr(self, "_full_layers", []) or []
        if not full:
            return
        if self.layer is not None and self.layer not in full:
            try:
                QgsProject.instance().removeMapLayer(self.layer.id())
            except Exception:
                pass
        self.pending = []
        self.layer = max(full, key=lambda l: l.featureCount())

    def _load_classes(self, title=None, kind=None):
        """Pull a finished land-cover job's class raster and add it to the map.

        The GeoTIFF has its own colour table, so QGIS renders the nine classes
        straight away. The legend call is best-effort: if it fails the raster
        is still on the map, which is the part that matters.
        """
        import tempfile
        if not self.job_id:
            return 0
        kind = kind or self.model.currentData() or "classes"
        title = title or self.model.currentText().split(" — ")[0] or "Class map"
        dest = os.path.join(tempfile.gettempdir(), "%s_%s.tif" % (kind, self.job_id))
        try:
            client.download_classes(self.job_id, dest, server=self.resolved)
        except Exception as e:
            self._log("Could not fetch the class raster: %s" % str(e)[:140])
            return 0
        lyr = QgsRasterLayer(dest, "%s — %s" % (title, self.job_id[:12]))
        if not lyr.isValid():
            self._log("QGIS could not open %s" % dest)
            return 0
        self.class_rows = []
        rows = []
        try:
            rows = (client.result_legend(self.job_id, server=self.resolved) or {}).get("classes", [])
            # Land cover reports a SHARE of the area, water change reports an
            # AREA. Filtering on percent alone dropped every water-change row,
            # so the run finished with a coloured raster and no key at all.
            rows = [r for r in rows
                    if r.get("name") not in ("unknown", "no water")
                    and ((r.get("percent") or 0) > 0.05 or (r.get("area_m2") or 0) > 0)]
            rows.sort(key=lambda r: -(r.get("percent") or r.get("area_m2") or 0))
            self.class_rows = rows
            for r in rows:
                pct, ha = r.get("percent"), r.get("area_ha")
                bits = []
                if isinstance(pct, (int, float)):
                    bits.append("%5.1f%%" % pct)
                if isinstance(ha, (int, float)) and ha:
                    bits.append("%.2f ha" % ha)
                self._log("   %-13s %s" % (r.get("label") or r.get("name"),
                                           "  ".join(bits)))
        except Exception:
            pass
        # Labelled classes, so the Layers panel says what each colour means,
        # and the panel's own opacity slider applies from the start.
        self._style_class_raster(lyr, rows)
        lyr.setOpacity(self.opacity.value() / 100.0)
        QgsProject.instance().addMapLayer(lyr)
        self.result_layers.append(lyr)
        self.class_raster = dest
        return 1

    def _done(self):
        try:
            self._done_inner()
        finally:
            self._refresh_key()

    def _done_inner(self):
        self.bar.setVisible(False)
        self.btn_run.setVisible(True)
        self.btn_stop.setVisible(False)
        self.settle_timer.stop()
        self._settle(force=True)
        if self._is_raster():
            # The result is the class raster. Some class-map tasks ALSO return
            # polygons - water detection hands back one per water body - so an
            # empty vector layer is dropped and a populated one is kept and
            # counted, rather than every class map being assumed featureless.
            n = self._load_classes()
            if not n:
                # Some change products answer with polygons and no raster -
                # building change by delineation does. "Could not load the
                # raster" was the wrong verdict for a run that succeeded.
                vec = self._load_result()
                if vec:
                    self._adopt_full_result()
                    self.btn_export.setEnabled(True)
                    self.count.setText("%d features" % vec)
                    self._log("Finished — %d features added to the map." % vec)
                    self.task = None
                    return
            feats = 0
            if self.layer is not None:
                try:
                    feats = self.layer.featureCount()
                except (AttributeError, RuntimeError):
                    feats = 0
                if feats == 0:
                    QgsProject.instance().removeMapLayer(self.layer.id())
                    self.layer = None
            self.btn_export.setEnabled(bool(n) or feats > 0)
            noun = "change map" if self._is_two_epoch() else "class map"
            if feats:
                self.count.setText("%d %s · %s"
                                   % (feats,
                                      "feature" if feats == 1 else "features",
                                      noun))
            else:
                self.count.setText(noun if n else "no result")
            self._log(("Finished — %s added to the map." % noun) if n
                      else "Finished, but the raster could not be loaded.")
            if hasattr(self, "btn_height"):
                self.btn_height.setEnabled(False)
            self.task = None
            return
        # The finished result, with every attribute the server wrote. What
        # streamed in during the run is a preview - outline and area only - so
        # it is replaced by the real thing when there is one. Tasks that
        # publish only at the end (roads, parking, change products) have no
        # preview, and this is the only way their result reaches the map.
        n = self._load_result()
        if n:
            self._adopt_full_result()
        else:
            n = self.layer.featureCount() if self.layer else 0
            if self.layer is not None and n == 0:
                QgsProject.instance().removeMapLayer(self.layer.id())
                self.layer = None
        self.btn_export.setEnabled(n > 0)
        self.count.setText(f"{n} {self._noun()}")
        self._log(f"Finished — {n} {self._noun()}." if n
                  else "Finished — nothing found in this area.")
        if hasattr(self, "btn_height"):
            self.btn_height.setEnabled(bool(self.job_id) and n > 0
                                       and not self._is_road())
        self.task = None

    # ── past runs ───────────────────────────────────────────────
    def _refresh_runs(self):
        self.runs.clear()
        if not self.resolved:
            self.runs.addItem("check the server first", None)
            return
        try:
            rows = client.runs(self.resolved)
        except client.ServerError as e:
            self.runs.addItem("could not read the run list: %s" % str(e)[:80], None)
            return
        entries = run_entries(rows)
        for label, row in entries:
            self.runs.addItem(label, row)
        if not entries:
            self.runs.addItem("no finished runs on this server", None)

    def _runs_pick(self, *_):
        row = self.runs.currentData()
        is3d = is_3d_run(row)
        self.btn_open3d.setEnabled(is3d and not getattr(self, "_city3d_task", None))

    def open_3d_run(self):
        """Fetch a 3D city model run's QGIS package and open it, 3D view and all."""
        row = self.runs.currentData()
        if not is_3d_run(row) or not self.resolved:
            return
        prj = QgsProject.instance()
        if prj.isDirty() and QMessageBox.question(
                self, "Open the 3D city model",
                "This opens the 3D city model as its own project, closing the one "
                "open now. Its unsaved changes will be lost.\n\nContinue?") != QMessageBox.Yes:
            return
        from qgis.PyQt.QtCore import QStandardPaths
        docs = QStandardPaths.writableLocation(QStandardPaths.DocumentsLocation) or os.path.expanduser("~")
        out = os.path.join(docs, "Urbanly 3D", re.sub(r"[^A-Za-z0-9_]", "_", row["jobId"]))
        self._log("3D city model: %s → %s" % (run_title(row), out))
        task = City3DTask(self.resolved, row["jobId"], out)
        self._city3d_task = task
        self.btn_open3d.setEnabled(False)
        self.bar.setValue(0)
        self.bar.setVisible(True)
        task.note.connect(self._log)
        task.progressChanged.connect(lambda p: self.bar.setValue(int(p)))
        task.ready.connect(self._open_city3d)
        task.failed.connect(lambda e: self._log("Could not fetch the 3D city model: %s" % e))
        task.taskCompleted.connect(self._city3d_over)
        task.taskTerminated.connect(self._city3d_over)
        QgsApplication.taskManager().addTask(task)

    def _city3d_over(self):
        self._city3d_task = None
        if not self.task:
            self.bar.setVisible(False)
        self._runs_pick()

    def _open_city3d(self, qgz):
        """Open the unpacked project with its macro off - ready() does the same
        work here, so nobody is asked whether to trust the project's code."""
        from qgis.core import QgsSettings
        from .. import city3d_view
        st = QgsSettings()
        key = "qgis/enablePythonEmbedded"
        had = st.contains(key)
        old = st.value(key)
        st.setValue(key, "Never")
        try:
            ok = self.iface.addProject(qgz)
        finally:
            if had:
                st.setValue(key, old)
            else:
                st.remove(key)
        if ok is False:
            self._log("QGIS could not open %s" % qgz)
            return
        city3d_view.ready(QgsProject.instance(), self.iface)
        self._log("Opened the 3D city model - the 3D view opens in a moment. "
                  "The files are in %s" % os.path.dirname(qgz))

    def open_run(self):
        """Load a finished run onto the map, as if this panel had just run it."""
        row = self.runs.currentData()
        if not row:
            return
        jid = row["jobId"]
        title = run_title(row)
        self.job_id = jid
        self.class_rows = []
        self.result_layers = []
        self.key.setText("")
        self.layer = None
        self._full_layers = []
        self.count.setText("loading %s…" % title)
        QgsApplication.processEvents()
        n, noun = 0, "features"
        if row.get("kind") == "raster":
            n = self._load_classes(title=title, kind=row.get("task"))
            noun = "class map"
            if n:
                self._log("Opened %s — class map." % title)
        if not n:
            n = self._load_result(title=title)
            noun = "features"
            if n:
                self._adopt_full_result()
                self._log("Opened %s — %d features." % (title, n))
        if not n:
            self.count.setText("—")
            self._log("%s has no result on this server any more." % title)
            return
        self.btn_export.setEnabled(True)
        self.count.setText(("%d %s" % (n, noun)) if noun != "class map" else noun)
        if hasattr(self, "btn_height"):
            self.btn_height.setEnabled(False)
        self._refresh_key()
        self._zoom_to_run(row)

    def _zoom_to_run(self, row):
        """Frame the run's own area, in whatever CRS the map is in."""
        try:
            aoi = row.get("aoi")
            if isinstance(aoi, str):
                aoi = json.loads(aoi)
            feats = (aoi or {}).get("features") or ([aoi] if aoi else [])
            xs, ys = [], []
            for f in feats:
                for ring in ((f.get("geometry") or {}).get("coordinates") or []):
                    for x, y in ring:
                        xs.append(x)
                        ys.append(y)
            if not xs:
                return
            rect = QgsRectangle(min(xs), min(ys), max(xs), max(ys))
            tr = QgsCoordinateTransform(QgsCoordinateReferenceSystem("EPSG:4326"),
                                        self.canvas.mapSettings().destinationCrs(),
                                        QgsProject.instance())
            self.canvas.setExtent(tr.transformBoundingBox(rect))
            self.canvas.refresh()
        except Exception:
            pass

    def measure_heights(self):
        """Join DSM heights onto the footprints of the run just finished.

        POST /height/area/<jid> answers with a GeoJSON FeatureCollection -
        {"type", "features", "height_status", "layer"} - where every feature
        carries the fields height.py's FIELDS names, in the order the job's
        GeoPackage stores them. An earlier version of this method guessed at
        that shape, looked for res["items"], found nothing, and reported "the
        height server returned nothing" for responses that were complete.
        """
        if not (self.job_id and self.layer):
            return
        self.btn_height.setEnabled(False)
        self._log("Asking the height server…")
        try:
            res = client.enrich_area_heights(self.job_id, server=self.resolved)
        except client.ServerError as e:
            self._log(f"No heights: {e}")
            QMessageBox.information(
                self, "Height server",
                f"Could not measure heights:\n\n{e}\n\n"
                "This needs the second machine - the one holding the DSM and "
                "DTM - to be running and reachable. The footprints are "
                "unaffected.")
            self.btn_height.setEnabled(True)
            return

        items = res.get("features") or []
        status = res.get("height_status") or {}
        state = status.get("state", "?")

        # The server distinguishes "no DSM machine configured" from "measured
        # nothing", and the difference is the whole of what to do next.
        if state in ("not_configured", "error", "failed") or not items:
            detail = status.get("detail") or status.get("reason") or ""
            self._log(f"No heights ({state}){': ' + detail if detail else ''}")
            QMessageBox.information(
                self, "Height server",
                {"not_configured":
                     "No height server is configured. The machine holding the "
                     "DSM and DTM has to be running, and this server has to "
                     "know its address - see height-server/README.md.",
                 "failed":
                     "The height server was reached but measured nothing. "
                     "Usually that means the DSM does not cover this area.",
                 "empty":
                     "That job has no footprints to measure."}.get(
                     state, f"No heights came back (state: {state}).")
                + (f"\n\n{detail}" if detail else ""))
            self.btn_height.setEnabled(True)
            return

        # Add the fields once. Only the handful worth carrying into QGIS - the
        # server returns sixteen, and a attribute table of diagnostics is worse
        # than one of answers.
        want = [("height_m", 6), ("floors", 6), ("floor_label", 10),
                ("roof_elev_m", 6), ("ground_elev_m", 6), ("quality", 10)]
        dp = self.layer.dataProvider()
        have = {f.name() for f in self.layer.fields()}
        add = [QgsField(n, t) for n, t in want if n not in have]
        if add:
            dp.addAttributes(add)
            self.layer.updateFields()
        idx = {n: self.layer.fields().indexOf(n) for n, _ in want}

        # Position, not id: the server returns the same features, in the same
        # order, as the GeoPackage this job wrote.
        fids = [f.id() for f in self.layer.getFeatures()]
        changes, n = {}, 0
        for fid, item in zip(fids, items):
            props = item.get("properties") or {}
            if props.get("height_m") is None:
                continue
            row = {}
            for name, _ in want:
                v = props.get(name)
                if v is None or idx[name] < 0:
                    continue
                row[idx[name]] = v if isinstance(v, str) else float(v)
            if row:
                changes[fid] = row
                n += 1
        if changes:
            dp.changeAttributeValues(changes)
            self.layer.triggerRepaint()

        total = len(fids)
        summary = status.get("summary") or {}
        mean = summary.get("mean_height_m")
        self._log(f"Heights: {n} of {total} measured"
                  + (f", mean {mean:.1f} m" if isinstance(mean, (int, float)) else "")
                  + (f" ({state})" if state != "ok" else ""))
        if len(items) != total:
            self._log(f"  note: server returned {len(items)} features for "
                      f"{total} on screen - matched by position, so check one.")
        self.btn_height.setEnabled(True)

    def _failed(self, message):
        if "401 from /upload" in message:
            # A wrong key is forgotten, so the next run asks again.
            QSettings().remove("urbanly/upload_key")
            message += "\n\nThe upload key was not accepted; you will be asked for it again."
        self._log(f"Failed: {message}")
        QMessageBox.warning(self, "The job failed", message)

    def _log(self, text):
        self.log.append(text)

    # ── the result layer ────────────────────────────────────────
    def _refresh_key(self):
        """Fill the colour key from the class map and the result layers on the map."""
        layers = []
        for lyr in list(getattr(self, "result_layers", []) or []) + (
                [self.layer] if getattr(self, "layer", None) is not None else []):
            try:
                if not hasattr(lyr, "featureCount") or lyr.featureCount() <= 0:
                    continue
                sym = lyr.renderer().symbol()
                col = sym.color().name() if sym is not None else "#999999"
                item = (lyr.name(), col, lyr.featureCount())
                if item not in layers:
                    layers.append(item)
            except (AttributeError, RuntimeError):
                continue
        rows = key_rows(getattr(self, "class_rows", None), layers)
        self.key.setText(key_html(rows))

    def _new_layer(self):
        self.class_rows = []
        self.key.setText("")
        self.layer = QgsVectorLayer("Polygon?crs=EPSG:4326", "Urbanly buildings", "memory")
        dp = self.layer.dataProvider()
        dp.addAttributes([QgsField("building_id", 2), QgsField("area_m2", 6),
                          QgsField("colour", 10), QgsField("stage", 10)])
        self.layer.updateFields()
        # One colour per building, data-defined: adjacent houses sharing a wall
        # only read as separate buildings when they are drawn differently.
        sym = QgsFillSymbol.createSimple({"color": "0,0,0,0", "outline_width": "0.4"})
        sym.symbolLayer(0).setDataDefinedProperty(
            sym.symbolLayer(0).PropertyFillColor, _expr("colour"))
        sym.symbolLayer(0).setDataDefinedProperty(
            sym.symbolLayer(0).PropertyStrokeColor, _expr("colour"))
        self.layer.renderer().setSymbol(sym)
        self._set_opacity(self.opacity.value())
        QgsProject.instance().addMapLayer(self.layer)
        self.pending = []
        self.count.setText(f"0 {self._noun()}")

    def _add_buildings(self, items):
        if self.layer is None:
            return
        dp = self.layer.dataProvider()
        feats = []
        import time
        due = time.time() * 1000 + SETTLE_MS
        for it in items:
            for raw, reg in live_rings(it):
                colour = "%d,%d,%d" % (random.randint(60, 230), random.randint(60, 230),
                                       random.randint(60, 230))
                f = QgsFeature(self.layer.fields())
                f.setGeometry(_ring_geom(raw))
                f["building_id"] = 0
                f["area_m2"] = float(it.get("area_m2") or 0)
                f["colour"] = colour
                f["stage"] = "raw"
                feats.append((f, reg))
        if not feats:
            return
        ok, added = dp.addFeatures([f for f, _ in feats])
        for (f, reg), made in zip(feats, added):
            self.pending.append((made.id(), reg, due))
        self.layer.updateExtents()
        self.layer.triggerRepaint()
        self.count.setText(f"{self.layer.featureCount()} {self._noun()}")

    def _settle(self, force=False):
        """Replace detector outlines with the regularized ones once they are due."""
        if not self.pending or self.layer is None:
            return
        import time
        now = time.time() * 1000
        still, changes, attrs = [], {}, {}
        for fid, reg, due in self.pending:
            if force or now >= due:
                changes[fid] = _ring_geom(reg)
                idx = self.layer.fields().indexFromName("stage")
                attrs[fid] = {idx: "reg"}
            else:
                still.append((fid, reg, due))
        if changes:
            self.layer.dataProvider().changeGeometryValues(changes)
            self.layer.dataProvider().changeAttributeValues(attrs)
            self.layer.triggerRepaint()
        self.pending = still

    def _set_opacity(self, value):
        """Drive whatever this run produced - vectors OR the class raster.

        It only ever reached self.layer, which is the vector result, so for
        land cover and water change the slider moved and nothing happened:
        the overlay sat at full strength over the imagery with no way to see
        through it.
        """
        o = value / 100.0
        if self.layer is not None:
            self.layer.setOpacity(o)
            self.layer.triggerRepaint()
        for lyr in list(getattr(self, "result_layers", [])):
            try:
                lyr.setOpacity(o)
                lyr.triggerRepaint()
            except (AttributeError, RuntimeError):
                pass          # layer removed from the project under us

    def export(self):
        if self._is_raster() or getattr(self, "class_raster", None):
            return self._export_classes()
        if self.layer is None or self.layer.featureCount() == 0:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export footprints", "buildings.gpkg",
            "GeoPackage (*.gpkg);;GeoJSON (*.geojson);;ESRI Shapefile (*.shp)")
        if not path:
            return
        from qgis.core import QgsVectorFileWriter
        fmt = {".gpkg": "GPKG", ".geojson": "GeoJSON", ".shp": "ESRI Shapefile"}.get(
            os.path.splitext(path)[1].lower(), "GPKG")
        opts = QgsVectorFileWriter.SaveVectorOptions()
        opts.driverName = fmt
        err = QgsVectorFileWriter.writeAsVectorFormatV3(
            self.layer, path, QgsProject.instance().transformContext(), opts)
        if err[0] == QgsVectorFileWriter.NoError:
            self._log(f"Exported to {path}")
        else:
            QMessageBox.warning(self, "Export failed", str(err))

    def _export_classes(self):
        """Save the class raster, and the class table beside it.

        The GeoTIFF is copied rather than re-rendered: it already carries the
        colour table and the CRS, so a copy is lossless and opens anywhere.
        The CSV is written alongside because the per-class areas are the thing
        a land-use survey actually reports, and re-deriving them from the
        raster later means getting the pixel area right all over again.
        """
        import shutil
        src = getattr(self, "class_raster", None)
        two = self._is_two_epoch()
        if not src or not os.path.exists(src):
            QMessageBox.information(
                self, "Nothing to export",
                "Run %s first." % ("the water-change model" if two
                                   else "the land-cover model"))
            return
        # Named for the model that made it. A water-change raster saved as
        # landcover_*.tif is a file that will be misread a month from now.
        default = "%s_%s.tif" % ("waterchange" if two else "landcover",
                                 self.job_id or "result")
        path, _ = QFileDialog.getSaveFileName(
            self, "Export %s" % ("change map" if two else "class map"),
            default, "GeoTIFF (*.tif *.tiff)")
        if not path:
            return
        if not os.path.splitext(path)[1]:
            path += ".tif"
        try:
            shutil.copyfile(src, path)
        except Exception as e:
            QMessageBox.warning(self, "Export failed", str(e))
            return
        self._log("Exported %s to %s"
                  % ("change map" if two else "class map", path))

        rows = getattr(self, "class_rows", None) or []
        if rows:
            csv_path = os.path.splitext(path)[0] + (
                "_change.csv" if two else "_classes.csv")
            try:
                with open(csv_path, "w", encoding="utf-8") as fh:
                    fh.write("class,percent,area_m2,area_ha,colour\n")
                    for r in rows:
                        fh.write("%s,%s,%s,%s,%s\n" % (
                            r.get("name", ""), r.get("percent", ""),
                            r.get("area_m2", ""), r.get("area_ha", ""),
                            r.get("color", "")))
                self._log("Class areas written to %s" % csv_path)
            except Exception as e:
                self._log("Could not write the class table: %s" % str(e)[:120])

    def unload(self):
        try:
            self._poll_imagery.stop()
            QgsProject.instance().layersAdded.disconnect(self._fill_soon.start)
            QgsProject.instance().layersRemoved.disconnect(self._fill_soon.start)
        except Exception:
            pass
        if self.task:
            self.task.cancel()
        self.aoi_band.reset(QgsWkbTypes.PolygonGeometry)
        if self.tool and self.canvas.mapTool() is self.tool:
            self.canvas.unsetMapTool(self.tool)


def _geojson_wkt(geom):
    """GeoJSON geometry -> WKT.

    QgsGeometry has no GeoJSON constructor in every QGIS this plugin supports,
    and json->WKT by hand is short enough that pulling in a dependency for it
    would be worse. Handles the four types the server actually emits.
    """
    if not geom:
        return ""
    t = geom.get("type")
    c = geom.get("coordinates") or []

    def pts(seq):
        return ", ".join(f"{p[0]} {p[1]}" for p in seq)

    def ring(r):
        return "(" + pts(r) + ")"

    def poly(p):
        return "(" + ", ".join(ring(r) for r in p) + ")"

    if t == "Polygon":
        return "MULTIPOLYGON((" + ", ".join(ring(r) for r in c) + "))"
    if t == "MultiPolygon":
        return "MULTIPOLYGON(" + ", ".join(poly(p) for p in c) + ")"
    if t == "LineString":
        return "MULTILINESTRING(" + ring(c) + ")"
    if t == "MultiLineString":
        return "MULTILINESTRING(" + ", ".join(ring(r) for r in c) + ")"
    if t == "Point":
        return "MULTIPOINT((%s %s))" % (c[0], c[1])
    if t == "MultiPoint":
        return "MULTIPOINT(" + ", ".join("(%s %s)" % (p[0], p[1]) for p in c) + ")"
    return ""


def _ring_geom(ring):
    return QgsGeometry.fromPolygonXY([[QgsPointXY(float(x), float(y)) for x, y in ring]])


def _expr(field):
    from qgis.core import QgsProperty
    return QgsProperty.fromExpression(f'"{field}"')
