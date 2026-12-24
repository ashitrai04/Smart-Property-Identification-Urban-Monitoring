"""Exercise the plugin's logic with QGIS stubbed out.

QGIS cannot be launched from this environment, and "it parses" is not the same
as "it runs". This stubs the qgis and osgeo imports with just enough behaviour
to import the algorithms, build them, and run the pure-Python parts - GeoJSON
to features, and the area/extent handling - then checks the rest against a
real server. It catches the mistakes that actually happen: a name imported
from the wrong module, a typo in a method, a geometry branch never taken, a
field written that was never declared.

Run:  python test_without_qgis.py [server-url]
"""
import sys
import types

# ── stub qgis ────────────────────────────────────────────────────
class _AnyMeta(type):
    """Lets class-level lookups resolve too, e.g. QTimer.singleShot."""
    def __getattr__(cls, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _Any()


class _Any(metaclass=_AnyMeta):
    """Stands in for any QGIS class: constructs, allows anything, returns self."""
    def __init__(self, *a, **k):
        self._a, self._k = a, k

    def __getattr__(self, n):
        if n.startswith("__"):
            raise AttributeError(n)
        return _Any()

    def __call__(self, *a, **k):
        return _Any()

    def __or__(self, other):
        return self


class _Point:
    def __init__(self, x, y):
        self.x, self.y = float(x), float(y)


class _Geometry:
    def __init__(self, rings=None, kind="Polygon"):
        self.rings, self.kind = rings or [], kind

    @staticmethod
    def fromPolygonXY(rings):
        return _Geometry(rings, "Polygon")

    @staticmethod
    def fromMultiPolygonXY(polys):
        return _Geometry([r for p in polys for r in p], "MultiPolygon")

    def isEmpty(self):
        return not self.rings


class _Fields:
    def __init__(self):
        self.names = []

    def append(self, f):
        self.names.append(f.name)

    def __len__(self):
        return len(self.names)


class _Field:
    def __init__(self, name, typ=None):
        self.name = name


class _Feature:
    def __init__(self, fields=None):
        self.fields, self.attrs, self.geom = fields, {}, None

    def setGeometry(self, g):
        self.geom = g

    def __setitem__(self, k, v):
        # The real QgsFeature silently ignores an unknown field; that would
        # hide a typo until someone opened the attribute table.
        if self.fields is not None and k not in self.fields.names:
            raise KeyError(f"field {k!r} was never declared in out_fields()")
        self.attrs[k] = v

    def __getitem__(self, k):
        return self.attrs[k]


class _Rect:
    def __init__(self, empty=False, b=(0, 0, 1, 1)):
        self._empty, self._b = empty, b

    def isEmpty(self):
        return self._empty

    def xMinimum(self):
        return self._b[0]

    def yMinimum(self):
        return self._b[1]

    def xMaximum(self):
        return self._b[2]

    def yMaximum(self):
        return self._b[3]


class _Signal:
    def __init__(self):
        self.slots = []

    def connect(self, fn):
        self.slots.append(fn)

    def emit(self, *a):
        for fn in self.slots:
            fn(*a)


class _Action:
    def __init__(self, icon=None, text="", parent=None):
        self.text, self.tip = text, ""
        self.triggered = _Signal()

    def setStatusTip(self, t):
        self.tip = t


class _ToolBar:
    def __init__(self):
        self.actions = []

    def setObjectName(self, n):
        self.name = n

    def addAction(self, a):
        self.actions.append(a)


class _Iface:
    """Just enough QgisInterface to see whether initGui/unload are balanced."""
    def __init__(self):
        self.toolbars, self.menu, self.icons, self.docks = [], [], [], []

    def addToolBar(self, name):
        tb = _ToolBar()
        self.toolbars.append(tb)
        return tb

    def mainWindow(self):
        return None

    def mapCanvas(self):
        return _Any()

    def activeLayer(self):
        return None

    def addDockWidget(self, area, dock):
        self.docks.append(dock)

    def removeDockWidget(self, dock):
        self.docks.remove(dock)

    def addPluginToMenu(self, menu, action):
        self.menu.append((menu, action))

    def removePluginMenu(self, menu, action):
        self.menu.remove((menu, action))

    def removeToolBarIcon(self, action):
        self.icons.append(action)


def _install_stubs():
    """Install stub qgis / osgeo modules.

    Any attribute not defined explicitly resolves to _Any, so the stubs do not
    have to be extended every time the plugin imports another Qt widget. The
    few classes that are spelled out are the ones whose behaviour the tests
    actually depend on.
    """
    def catch_all(mod):
        mod.__getattr__ = lambda name: _Any
        return mod

    qgis = types.ModuleType("qgis")
    core = catch_all(types.ModuleType("qgis.core"))
    core.QgsProcessingException = type("QgsProcessingException", (RuntimeError,), {})
    core.QgsPointXY = _Point
    core.QgsGeometry = _Geometry
    core.QgsFields = _Fields
    core.QgsField = _Field
    core.QgsFeature = _Feature
    qgis.core = core
    gui = catch_all(types.ModuleType("qgis.gui"))
    qgis.gui = gui

    pyqt = types.ModuleType("qgis.PyQt")
    qtcore = catch_all(types.ModuleType("qgis.PyQt.QtCore"))
    qtcore.QVariant = _Any()
    qtcore.Qt = _Any()
    qtcore.pyqtSignal = lambda *a, **k: _Signal()
    qtgui = catch_all(types.ModuleType("qgis.PyQt.QtGui"))
    qtwidgets = catch_all(types.ModuleType("qgis.PyQt.QtWidgets"))
    qtwidgets.QAction = _Action
    pyqt.QtCore, pyqt.QtGui, pyqt.QtWidgets = qtcore, qtgui, qtwidgets
    qgis.PyQt = pyqt

    for name, mod in (("qgis", qgis), ("qgis.core", core), ("qgis.gui", gui),
                      ("qgis.PyQt", pyqt), ("qgis.PyQt.QtCore", qtcore),
                      ("qgis.PyQt.QtGui", qtgui), ("qgis.PyQt.QtWidgets", qtwidgets)):
        sys.modules[name] = mod

    sys.modules["osgeo"] = catch_all(types.ModuleType("osgeo"))


_install_stubs()

# ── harness ──────────────────────────────────────────────────────
FAILS = []


def check(label, fn):
    try:
        fn()
        print(f"  PASS  {label}")
    except Exception as e:
        FAILS.append(label)
        print(f"  FAIL  {label}: {type(e).__name__}: {e}")


def main():
    server = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8777"
    sys.path.insert(0, ".")

    print("importing the plugin with QGIS stubbed")
    from building_delineator import client
    from building_delineator.algorithms import common
    from building_delineator.algorithms.detect_area import DetectInAreaAlgorithm
    from building_delineator.algorithms.detect_raster import DetectInRasterAlgorithm
    from building_delineator.provider import BuildingDelineatorProvider
    print("  imports OK\n")

    print("algorithm metadata")
    for cls in (DetectInRasterAlgorithm, DetectInAreaAlgorithm):
        a = cls()

        def meta(a=a):
            assert a.name() and a.name().islower(), "name must be a lowercase id"
            assert a.displayName() and a.group() and a.groupId()
            assert "<p>" in a.shortHelpString(), "help should be rich text"
            assert isinstance(a.createInstance(), cls)
        check(f"{cls.__name__} metadata", meta)
    check("provider ids", lambda: (lambda p: (
        p.id() and p.name() and p.longName()))(BuildingDelineatorProvider()))

    print("\nplugin GUI wiring")
    import building_delineator.plugin as plugin_mod
    registry = []
    plugin_mod.QgsApplication = type("A", (), {
        "processingRegistry": staticmethod(lambda: type("R", (), {
            "addProvider": staticmethod(lambda p: registry.append(p)),
            "removeProvider": staticmethod(lambda p: registry.remove(p)),
        })())})

    iface = _Iface()
    plug = plugin_mod.BuildingDelineatorPlugin(iface)
    plug.initGui()
    check("initGui registers the provider", lambda: _eq(len(registry), 1))
    check("initGui adds three toolbar buttons (panel + two algorithms)",
          lambda: _eq(len(iface.toolbars[0].actions), 3))
    check("initGui adds three menu entries", lambda: _eq(len(iface.menu), 3))

    # The panel is the first button and is built lazily, so this is also the
    # only check here that the panel module imports and constructs at all.
    iface.toolbars[0].actions[0].triggered.emit()
    check("the panel button builds and docks the panel",
          lambda: (_eq(len(iface.docks), 1), _eq(plug.panel is not None, True)))
    check("asking twice reuses the same dock",
          lambda: (iface.toolbars[0].actions[0].triggered.emit(),
                   _eq(len(iface.docks), 1)))

    shown = []
    plugin_mod.QMessageBox = type("MB", (), {
        "warning": staticmethod(lambda *a, **k: shown.append(a[1]))})

    def button_without_processing():
        # Processing disabled is exactly the state this plugin was first
        # opened in, so the button must explain it rather than raise an
        # ImportError into the QGIS log where nobody will look.
        sys.modules["processing"] = None
        try:
            iface.toolbars[0].actions[1].triggered.emit()
        finally:
            del sys.modules["processing"]
        assert shown, "no message shown when Processing is off"

    check("a button with Processing off explains what to turn on",
          button_without_processing)

    ran = []
    fake = types.ModuleType("processing")
    fake.execAlgorithmDialog = lambda alg, params: ran.append(alg)
    sys.modules["processing"] = fake
    iface.toolbars[0].actions[1].triggered.emit()
    iface.toolbars[0].actions[2].triggered.emit()
    del sys.modules["processing"]
    check("the two buttons open the two algorithms",
          lambda: _eq(ran, ["urbanly:detectinarea", "urbanly:detectinraster"]))

    plug.unload()
    check("unload removes the provider, menu entries and the dock",
          lambda: (_eq(len(registry), 0), _eq(len(iface.menu), 0),
                   _eq(len(iface.docks), 0)))

    print("\nserver discovery")
    check("an explicit URL passes straight through",
          lambda: _eq(client.resolve("http://example.test:1234/"),
                      "http://example.test:1234"))
    check("auto falls back to localhost when discovery finds nothing",
          lambda: _with_no_discovery(
              client, lambda: _eq(client.resolve("auto"), client.LOCAL_SERVER)))
    check("discover returns None rather than raising when offline",
          lambda: _with_no_discovery(
              client, lambda: _eq(client.discover(timeout=1), None)))
    check("an empty server box behaves like auto",
          lambda: _with_no_discovery(
              client, lambda: _eq(client.resolve(""), client.LOCAL_SERVER)))

    # The field failure this guards: the free tunnel takes a new hostname on
    # every restart and the old one stops resolving, so a published address is
    # not evidence that it works. Returning one unchecked killed a run with
    # "getaddrinfo failed" while the server was up on localhost.
    def _dead_discovery(body):
        real_d, real_a = client.discover, client.alive
        client.discover = lambda timeout=8: "https://gone.invalid"
        client.alive = lambda base, timeout=2.5: False
        try:
            return body()
        finally:
            client.discover, client.alive = real_d, real_a

    check("a published address that does not answer is not returned",
          lambda: _dead_discovery(
              lambda: _eq(client.resolve("auto"), client.LOCAL_SERVER)))

    print("\nGeoJSON to features")
    fc = {"features": [
        {"geometry": {"type": "Polygon",
                      "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]},
         "properties": {"building_id": 7, "area_m2": 42.5, "n_vertices": 4,
                        "layer": "buildings"}},
        {"geometry": {"type": "Polygon",
                      "coordinates": [[[0, 0], [1, 0], [0, 1], [0, 0]],
                                      [[0.2, 0.2], [0.4, 0.2], [0.3, 0.4], [0.2, 0.2]]]},
         "properties": {}},
        {"geometry": {"type": "LineString", "coordinates": [[0, 0], [1, 1]]},
         "properties": {}},
        {"geometry": {"type": "Polygon", "coordinates": [[[0, 0], [1, 1]]]},
         "properties": {}},
    ]}
    feats = common.features_from_geojson(fc, common.out_fields())
    check("keeps 2 real polygons, drops the line and the 2-point ring",
          lambda: _eq(len(feats), 2))
    check("properties carried across",
          lambda: (_eq(feats[0]["building_id"], 7), _eq(feats[0]["area_m2"], 42.5)))
    check("missing properties default instead of crashing",
          lambda: (_eq(feats[1]["building_id"], 2), _eq(feats[1]["area_m2"], None)))
    check("interior ring kept (a courtyard is not building)",
          lambda: _eq(len(feats[1].geom.rings), 2))
    check("empty collection is not an error",
          lambda: _eq(len(common.features_from_geojson({"features": []},
                                                       common.out_fields())), 0))

    print("\narea-of-interest handling")
    alg = DetectInAreaAlgorithm()
    alg.parameterAsSource = lambda *a, **k: None
    alg.parameterAsExtent = lambda *a, **k: _Rect(b=(80.0, 15.0, 80.1, 15.1))
    aoi = alg._aoi({}, None, _Any())

    def ring_ok():
        ring = aoi["geometry"]["coordinates"][0]
        _eq(aoi["geometry"]["type"], "Polygon")
        _eq(len(ring), 5)
        assert ring[0] == ring[-1], "ring must close"
    check("an extent becomes a closed 5-point ring", ring_ok)

    alg.parameterAsExtent = lambda *a, **k: _Rect(empty=True)
    check("no boundary and no extent gives None, so the caller can explain",
          lambda: _eq(alg._aoi({}, None, _Any()), None))

    print("\nimages open in QGIS that the server does not have")
    _register_checks()
    _city3d_checks()

    print(f"\nagainst the real server at {server}")
    try:
        h = client.health(server, timeout=8)
    except client.ServerError as e:
        print(f"  SKIP  server not reachable ({e})")
    else:
        check("health reports a building model",
              lambda: _in("hisup", h.get("capabilities") or []))
        check("check_server accepts it",
              lambda: common.check_server(client, server, _Any()))

        def dead_url():
            try:
                common.check_server(client, "http://127.0.0.1:9", _Any())
            except Exception as e:
                assert "cannot reach" in str(e) or "start_everything" in str(e).lower(), str(e)
                return
            raise AssertionError("a dead server should have been reported")
        check("a dead URL is reported in plain words", dead_url)

        # ---- what the Imagery box offers -------------------------------
        # Got wrong twice by eye, so it is a pure function and it is tested.
        from building_delineator.gui.panel import (UPLOAD_TASKS,
                                                    epoch_b_entries,
                                                    imagery_entries,
                                                    server_epoch_b_entries,
                                                    task_is_raster,
                                                    task_is_upload,
                                                    task_needs_server_epoch_b,
                                                    task_wants_date)

        QGIS_RASTERS = [("l1", "ongole_2026_sat", 0.30),
                        ("l2", "Ongole_ORI_V3_jpeg92", 0.03)]
        SERVER_ROWS = [{"id": "img_a", "name": "Ongole drone survey",
                        "kind": "drone", "gsd_m": 0.03},
                       {"id": "img_b", "name": "Ongole 2026 satellite",
                        "kind": "satellite", "gsd_m": 0.30}]

        def landcover_lists_only_qgis():
            e = imagery_entries(True, QGIS_RASTERS, SERVER_ROWS)
            data = [d for _, d in e]
            assert data == [("qgis", "l1"), ("qgis", "l2")], data
            labels = " ".join(l for l, _ in e)
            assert "Auto" not in labels, labels
            assert "drone survey" not in labels, "a server raster leaked in: " + labels
        check("land cover offers the open QGIS rasters and nothing else",
              landcover_lists_only_qgis)

        def landcover_with_no_layers_says_so():
            e = imagery_entries(True, [], SERVER_ROWS)
            assert len(e) == 1 and e[0][1] is None, e
            assert "No raster layer" in e[0][0], e[0][0]
        check("land cover with no open raster says so instead of offering the server",
              landcover_with_no_layers_says_so)

        def server_models_offer_server_then_qgis():
            e = imagery_entries(False, QGIS_RASTERS, SERVER_ROWS)
            data = [d for _, d in e]
            assert data[0] is None, "first entry should be Auto"
            assert data[1:3] == ["img_a", "img_b"], data
            assert data[3:] == [("qgis", "l1"), ("qgis", "l2")], data
        check("server-side models offer the server catalogue, then the open QGIS rasters",
              server_models_offer_server_then_qgis)

        # ---- the drawn area against the chosen image -------------------
        # Repalle: a 500 m drone image. An area drawn over the same image
        # loaded WITHOUT its coordinate system lands at 0,0 in pixel units.
        from building_delineator.gui.panel import aoi_vs_image, raster_unplaced
        REP = [80.8330855, 16.0195839, 80.8377817, 16.0241257]
        def sq(w, s, e, n):
            return {"type": "Feature", "geometry": {"type": "Polygon",
                    "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]}}

        def area_checks():
            _eq(aoi_vs_image(sq(80.834, 16.020, 80.836, 16.022), REP), "inside")
            _eq(aoi_vs_image(sq(80.82, 16.01, 80.85, 16.03), REP), "partial")
            _eq(aoi_vs_image(sq(80.0, 15.5, 80.01, 15.51), REP), "outside")
            # pixel units read as degrees: x up to 8334, y down to -8334
            _eq(aoi_vs_image(sq(1200, -6000, 5200, -2000), REP), "off-map")
            _eq(aoi_vs_image(sq(1200, -6000, 5200, -2000), None), "off-map")
            _eq(aoi_vs_image(sq(80.0, 15.5, 80.01, 15.51), None), "inside")
            multi = {"type": "Feature", "geometry": {"type": "MultiPolygon", "coordinates": [
                sq(80.834, 16.020, 80.835, 16.021)["geometry"]["coordinates"],
                sq(80.836, 16.022, 80.837, 16.023)["geometry"]["coordinates"]]}}
            _eq(aoi_vs_image(multi, REP), "inside")
        check("an area is placed against the image: inside, partial, outside, off the map",
              area_checks)

        def unplaced_rasters():
            # what GDAL reports for a plain TIFF with no location
            _eq(raster_unplaced("", 0, None), True)
            _eq(raster_unplaced("", 0, (0, 1, 0, 0, 0, 1)), True)
            # a georeferenced one, and one placed by ground control points
            _eq(raster_unplaced('PROJCS["WGS 84 / UTM zone 44N"]', 0,
                                (509000.0, 0.06, 0, 1772000.0, 0, -0.06)), False)
            _eq(raster_unplaced("", 4, None), False)
            # a world file gives a transform without a projection
            _eq(raster_unplaced("", 0, (509000.0, 0.06, 0, 1772000.0, 0, -0.06)), False)
        check("a raster with no location is recognised, a placed one is not",
              unplaced_rasters)

        # ---- the second epoch box, for water change --------------------
        def epoch_b_offers_the_other_layers():
            e = epoch_b_entries(QGIS_RASTERS, "l1")
            data = [d for _, d in e]
            assert data == [("qgis", "l2")], data
        check("the compare-with box leaves out the layer already chosen",
              epoch_b_offers_the_other_layers)

        def epoch_b_offers_all_when_nothing_chosen():
            e = epoch_b_entries(QGIS_RASTERS, None)
            data = [d for _, d in e]
            assert data == [("qgis", "l1"), ("qgis", "l2")], data
        check("the compare-with box offers every open raster before a choice is made",
              epoch_b_offers_all_when_nothing_chosen)

        def epoch_b_never_offers_the_server():
            e = epoch_b_entries(QGIS_RASTERS, None)
            labels = " ".join(l for l, _ in e)
            assert "drone survey" not in labels, "a server raster leaked in: " + labels
            assert not any(isinstance(d, str) for _, d in e), e
        check("the compare-with box reads QGIS, never the server catalogue",
              epoch_b_never_offers_the_server)

        def epoch_b_with_one_layer_says_so():
            e = epoch_b_entries([QGIS_RASTERS[0]], "l1")
            assert len(e) == 1 and e[0][1] is None, e
            assert "second raster" in e[0][0], e[0][0]
        check("one open raster cannot be compared with itself, and the box says so",
              epoch_b_with_one_layer_says_so)

        live = [t["id"] for t in client.tasks(server)]
        offered = [t[0] for t in alg._tasks]

        # Subset, not equality. The Processing algorithm writes vector sinks,
        # so a raster-only model like land cover deliberately does not appear
        # there - offering it would hand back an empty sink, which is worse
        # than not offering it. What must never happen is the reverse: the
        # algorithm offering a model the server cannot run.
        def offers_only_real_models():
            missing = [t for t in offered if t not in live]
            assert not missing, "algorithm offers models the server lacks: %s" % missing
        check("every model the algorithm offers exists on the server",
              offers_only_real_models)

        def raster_models_are_panel_only():
            raster_only = [t["id"] for t in client.tasks(server)
                           if (t.get("kind") or "") == "raster"]
            leaked = [t for t in raster_only if t in offered]
            assert not leaked, ("raster-only models must stay out of the vector "
                                "Processing algorithm: %s" % leaked)
        check("raster-only models are not offered by the vector algorithm",
              raster_models_are_panel_only)

        # ── how the panel decides to RUN each model ──────────────────
        meta = {t.get("id"): t for t in client.tasks(server)}

        def raster_follows_the_server():
            for t in client.tasks(server):
                _eq(task_is_raster(meta, t["id"]),
                    (t.get("kind") or "") == "raster")
        check("every model's raster-ness is the server's answer, not a local list",
              raster_follows_the_server)

        def upload_models_are_a_subset_of_raster_models():
            # Every upload model draws a class map, but not the reverse. If
            # this ever inverts, a server-side class map is being uploaded.
            for t in UPLOAD_TASKS:
                if t in meta:
                    assert task_is_raster(meta, t), (
                        "%s is uploaded but the server does not call it a "
                        "raster product" % t)
        check("the upload list never contains a non-raster model",
              upload_models_are_a_subset_of_raster_models)

        def water_runs_server_side():
            # The one that matters: /landcover/predict has no only_classes
            # field, so uploading for water detection returns the full
            # nine-class map and calls it water. It must stay a server job.
            if "water" in meta:
                assert task_is_raster(meta, "water"), "water should draw a class map"
                assert not task_is_upload("water"), (
                    "water detection must run on the server's own imagery, "
                    "not an upload - the upload endpoint cannot select a class")
        check("water detection runs on the server, not an upload",
              water_runs_server_side)

        def date_picker_matches_the_server():
            for t in client.tasks(server):
                _eq(task_wants_date(meta, t["id"]),
                    "date" in (t.get("picks") or []))
            # and the live server really does ask for one somewhere, or the
            # whole date box is dead code nothing reaches.
            assert any(task_wants_date(meta, k) for k in meta), (
                "no model asks for a date; the Satellite pass box is unreachable")
        check("the date box appears for exactly the models that need a date",
              date_picker_matches_the_server)

        def dates_come_back_for_a_real_box():
            ans = client.sentinel_dates(
                (80.0145, 15.5032, 80.0179, 15.5066), server=server)
            if not ans.get("configured"):
                return                      # no credentials here; not a fault
            rows = ans.get("dates") or []
            assert rows, "configured but no pass found over the city"
            assert all(len(r.get("date") or "") == 10 for r in rows), rows[:3]
        check("the satellite pass list answers for a real area",
              dates_come_back_for_a_real_box)

        def every_two_epoch_model_can_be_given_two_epochs():
            # The server refuses a change job with no imagery_id_b. Any model
            # declaring that need must therefore be reachable through one of
            # the two "Compare with" paths, or the panel is offering a model
            # that cannot be run at all - which is what it was doing.
            from building_delineator.gui.panel import TWO_EPOCH_TASKS
            for t in client.tasks(server):
                if "imagery_id_b" not in (t.get("needs") or []):
                    continue
                tid = t["id"]
                assert (tid in TWO_EPOCH_TASKS
                        or task_needs_server_epoch_b(meta, tid)), (
                    "%s needs a second epoch and the panel has no box that "
                    "collects one" % tid)
        check("every two-epoch model has a way to be given its second epoch",
              every_two_epoch_model_can_be_given_two_epochs)

        def server_epoch_b_leaves_out_the_first_choice():
            e = server_epoch_b_entries(SERVER_ROWS, SERVER_ROWS[0]["id"])
            ids = [d for _l, d in e]
            assert SERVER_ROWS[0]["id"] not in ids, ids
            assert len(ids) == len(SERVER_ROWS) - 1, ids
        check("the server compare-with box leaves out the raster already chosen",
              server_epoch_b_leaves_out_the_first_choice)

        def server_epoch_b_offers_no_auto():
            # "Auto" is a sensible first epoch and never a sensible second.
            e = server_epoch_b_entries(SERVER_ROWS, None)
            assert all(d is not None for _l, d in e), e
            assert not any("Auto" in l for l, _d in e), e
        check("the server compare-with box never offers Auto",
              server_epoch_b_offers_no_auto)

        def one_server_raster_cannot_be_compared_with_itself():
            e = server_epoch_b_entries(SERVER_ROWS[:1], SERVER_ROWS[0]["id"])
            assert len(e) == 1 and e[0][1] is None, e
            assert "nothing to compare" in e[0][0], e[0][0]
        check("one server raster cannot be compared with itself, and the box says so",
              one_server_raster_cannot_be_compared_with_itself)

    # ── every model the server lists can be run from the panel ──
    from building_delineator.gui.panel import (attribute_fields, epoch_entries,
                                               layer_colour, task_wants_epochs)
    META = {"floorchange": {"picks": ["epoch_a", "epoch_b"], "epochs": [
        {"id": "survey_2017", "label": "2017 municipal survey"},
        {"id": "sat17", "label": "2017 satellite nDSM"},
        {"id": "sat26", "label": "2026 satellite nDSM"}]},
        "hisup": {"kind": "vector"}}

    def floor_change_asks_for_two_records():
        assert task_wants_epochs(META, "floorchange")
        assert not task_wants_epochs(META, "hisup")
        early = [i for _l, i in epoch_entries(META, "floorchange")]
        late = [i for _l, i in epoch_entries(META, "floorchange", later=True)]
        assert early == ["survey_2017", "sat17", "sat26"], early
        assert "survey_2017" not in late and late == ["sat17", "sat26"], late
    check("floor change offers two records, the counted survey only as the earlier",
          floor_change_asks_for_two_records)

    def road_change_reads_gain_and_loss():
        _eq(layer_colour("new_roads"), "34,197,94")
        _eq(layer_colour("widened_roads"), "34,197,94")
        _eq(layer_colour("demolished_roads"), "239,68,68")
        _eq(layer_colour("encroached", {"encroached": "#DC2626"}), "220,38,38")
    check("road change is green for gained road and red for lost, legend colours used",
          road_change_reads_gain_and_loss)

    def attributes_keep_their_types():
        f = attribute_fields([
            {"properties": {"area_m2": 12.5, "LU_CODE": "01", "WARD_NO": 35, "layer": "b"}},
            {"properties": {"area_m2": None, "LU_CODE": "02", "WARD_NO": "NA", "note": None}}])
        d = dict(f)
        _eq(d["area_m2"], "double")
        _eq(d["LU_CODE"], "string")            # "01" keeps its leading zero
        _eq(d["WARD_NO"], "string")            # mixed: text wins, nothing is lost
        _eq(d["note"], "string")
        assert "layer" not in d
    check("every result attribute comes through, numbers as numbers and codes as text",
          attributes_keep_their_types)

    from building_delineator.gui.panel import run_entries, run_title

    def past_runs_listed_newest_first_finished_only():
        rows = [
            {"jobId": "split_a", "task": "hisup", "taskLabel": "Building delineation", "status": "done",
             "count": 47443, "kind": "vector", "imageryName": "Ongole drone survey (2022)", "when": 2000},
            {"jobId": "split_b", "task": "vegchange", "taskLabel": "Vegetation change (2 epochs)",
             "status": "done", "count": 17025, "kind": "raster", "when": 3000},
            {"jobId": "split_c", "task": "water", "status": "running", "when": 4000},
            {"jobId": "split_d", "task": "parking", "taskLabel": "Parking lot detection", "count": 46, "when": 1000},
            {"jobId": "split_e", "task": "roadnet", "status": "cancelled", "when": 5000},
        ]
        e = run_entries(rows)
        _eq([r["jobId"] for _l, r in e], ["split_b", "split_a", "split_d"])
        assert e[0][0].startswith("Vegetation change ·") and "2 epochs" not in e[0][0], e[0][0]
        assert "17,025" not in e[0][0], e[0][0]            # a raster's count is not features
        assert "Ongole drone survey (2022)" in e[1][0] and "47,443" in e[1][0], e[1][0]
        _eq(run_title(rows[0]), "Building delineation (Ongole drone survey (2022))")
        _eq(run_title(rows[1]), "Vegetation change")
    check("past runs: finished only, newest first, labelled with model, image and count",
          past_runs_listed_newest_first_finished_only)

    from building_delineator.gui.panel import key_html, key_rows

    def colour_key_says_what_each_colour_is():
        rows = key_rows(
            [{"name": "encroached", "label": "Water built over", "color": "#E3000F", "area_ha": 1.07},
             {"name": "lc", "label": "rangeland", "color": "#00FF24", "percent": 33.1},
             {"name": "bad", "color": "red"}],
            [("Building change — not_assessed", "#94a3b8", 5587)])
        _eq(rows, [("#E3000F", "Water built over", "1.07 ha"), ("#00FF24", "Rangeland", "33.1%"),
                   ("#94A3B8", "Not assessed", "5,587")])
        h = key_html(rows)
        assert "background-color:#E3000F" in h and "Water built over" in h and "5,587" in h, h
        _eq(key_html([]), "")
    check("the colour key names every colour on the map, with its area or count",
          colour_key_says_what_each_colour_is)

    from building_delineator.gui.panel import live_rings

    def live_feed_reads_both_kinds_of_item():
        ring = [[80.0, 15.0], [80.001, 15.0], [80.001, 15.001], [80.0, 15.0]]
        _eq(live_rings({"kind": "final", "raw": ring, "reg": ring}), [(ring, ring)])
        _eq(live_rings({"kind": "preview", "geom": {"type": "Polygon", "coordinates": [ring]}}), [(ring, ring)])
        _eq(len(live_rings({"kind": "preview", "geom": {"type": "MultiPolygon", "coordinates": [[ring], [ring]]}})), 2)
        _eq(live_rings({"kind": "preview", "geom": {"type": "LineString", "coordinates": ring}}), [])
        _eq(live_rings({"kind": "preview"}), [])
    check("live feed: final and preview items both draw, nothing else crashes the run",
          live_feed_reads_both_kinds_of_item)

    def building_change_addons_have_colours():
        _eq(layer_colour("not_assessed"), "210,210,210")
        _eq(layer_colour("persistent", {"persistent": "#2979FF"}), "41,121,255")
    check("building change add-ons: unchanged blue from the key, not assessed grey",
          building_change_addons_have_colours)

    try:
        live = client.tasks(client.resolve("auto"), timeout=15)
    except Exception as e:                                    # noqa: BLE001
        live = None
        print(f"  skip  live model list ({e})")
    if live:
        def every_live_model_has_its_inputs():
            meta = {t["id"]: t for t in live}
            for t in live:
                picks = t.get("picks") or []
                if "epoch_a" in picks:
                    assert epoch_entries(meta, t["id"]) and epoch_entries(meta, t["id"], later=True), t["id"]
                for p in picks:
                    assert p in ("date", "epoch_a", "epoch_b"), (t["id"], p)
        check("every model on the live server has a box for each thing it needs",
              every_live_model_has_its_inputs)

    print()
    print(("FAILED: " + ", ".join(FAILS)) if FAILS else "all checks passed")
    return 1 if FAILS else 0


def _register_checks():
    import json as _json
    import os as _os
    import tempfile
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from building_delineator import client
    from building_delineator import register as R
    from building_delineator.gui.panel import imagery_entries, server_epoch_b_entries

    QGIS = [("l1", "Repalle_ORI_64", 0.03), ("l2", "ongole_2026_sat", 0.30)]
    ROWS = [{"id": "img_a", "name": "Ongole drone", "kind": "drone", "gsd_m": 0.03,
             "bounds": [80.03, 15.49, 80.07, 15.53], "district": "Prakasam"}]

    def registered_layer_is_not_listed_twice():
        e = imagery_entries(False, QGIS, ROWS, hide_layers={"l1"})
        data = [d for _l, d in e]
        assert ("qgis", "l1") not in data and ("qgis", "l2") in data, data
    check("a raster already sent is listed once, as the server's", registered_layer_is_not_listed_twice)

    def compare_box_offers_qgis_except_the_first():
        e = server_epoch_b_entries(ROWS, None, qgis_rasters=QGIS, exclude_layer="l1")
        data = [d for _l, d in e]
        assert data == ["img_a", ("qgis", "l2")], data
    check("the compare-with box offers open rasters too, never the first choice",
          compare_box_offers_qgis_except_the_first)

    REP = (80.8330855, 16.0195839, 80.8377817, 16.0241257)    # Repalle, 500 m
    ONG = (80.04, 15.50, 80.05, 15.51)

    def auto_uses_qgis_only_where_server_has_nothing():
        q = [("l1", REP, 0.03), ("l2", (80.0, 15.0, 81.0, 16.5), 0.30)]
        assert R.auto_pick(REP, ROWS, q) == "l1", "finest open raster under the area"
        assert R.auto_pick(ONG, ROWS, q) is None, "server covers Ongole: it chooses"
        assert R.auto_pick((70, 10, 70.1, 10.1), ROWS, q) is None, "nothing anywhere"
    check("Auto reaches for an open raster only where the server has no image",
          auto_uses_qgis_only_where_server_has_nothing)

    def details_are_inferred():
        _eq(R.infer_kind(0.03), "drone")
        _eq(R.infer_kind(0.5), "satellite")
        _eq(R.infer_year("Repalle_ORI_64", "ongole_2017_sat.tif"), "2017")
        _eq(R.infer_year("x", mtime=1700000000), "2023")
        _eq(R.infer_district(ONG, ROWS), "Prakasam")
        _eq(R.infer_district(REP, ROWS), "other")      # ~60 km+ from Ongole
    check("kind, year and district are worked out without asking", details_are_inferred)

    def cache_ignores_the_tunnel_address():
        f = _os.path.abspath(__file__)
        a = R.cache_key("https://a.trycloudflare.com", f)
        b = R.cache_key("https://b.trycloudflare.com", f)
        _eq(a, b)
        assert R.cache_key(None, f, (1, 2, 3, 4)) != a, "a clip is a different upload"
        _eq(R.known_id(["img_old", "img_a"], {"img_a"}), "img_a")
        _eq(R.known_id(["img_gone"], {"img_a"}), None)
    check("a restart of the tunnel does not send the same image again",
          cache_ignores_the_tunnel_address)

    # A fake data server speaking the real /upload protocol.
    state = {"bytes": b"", "status": None, "polls": 0, "tok": "k1"}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, obj):
            body = _json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _ok(self):
            if self.headers.get("X-Upload-Token") != state["tok"]:
                self._send(401, {"detail": "Wrong or missing upload key."})
                return False
            return True

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            data = self.rfile.read(n)
            if not self._ok():
                return
            if self.path == "/upload/start":
                body = _json.loads(data)
                state.update(size=body["size"], meta=body)
                if state["status"] == "ready":
                    return self._send(200, {"name": "n1", "status": "ready", "gpu_id": "img_new"})
                state["status"] = "uploading"
                return self._send(200, {"name": "n1", "status": "uploading",
                                        "bytes": len(state["bytes"]), "chunk_mb": 1})
            if self.path == "/upload/n1/finish":
                assert len(state["bytes"]) == state["size"]
                state["status"] = "registering"
                return self._send(200, {"name": "n1", "status": "registering"})

        def do_PUT(self):
            n = int(self.headers.get("Content-Length") or 0)
            data = self.rfile.read(n)
            if not self._ok():
                return
            off = int(self.path.split("offset=")[1])
            assert off == len(state["bytes"])
            state["bytes"] += data
            return self._send(200, {"bytes": len(state["bytes"])})

        def do_GET(self):
            state["polls"] += 1
            if state["polls"] >= 2:
                state["status"] = "ready"
                return self._send(200, {"name": "n1", "status": "ready", "gpu_id": "img_new"})
            return self._send(200, {"name": "n1", "status": "registering", "note": "compressing"})

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = "http://127.0.0.1:%d" % srv.server_port
    blob = _os.urandom(2_500_000)                        # 3 pieces of 1 MB
    fd, path = tempfile.mkstemp(suffix=".tif")
    _os.write(fd, blob)
    _os.close(fd)
    try:
        def uploads_in_pieces_and_returns_the_model_id():
            seen = []
            gid = client.register_raster(path, "k1", "drone", "Bapatla", "2026", "Repalle",
                                         server=url, on_progress=lambda p, m: seen.append(p),
                                         poll=0.01)
            _eq(gid, "img_new")
            assert state["bytes"] == blob, "bytes arrived out of order or short"
            assert state["meta"]["district"] == "Bapatla", state["meta"]
            assert max(seen) == 100.0, seen
        check("an image is sent in pieces and comes back with the models' id",
              uploads_in_pieces_and_returns_the_model_id)

        def second_send_is_answered_at_once():
            before = len(state["bytes"])
            _eq(client.register_raster(path, "k1", "drone", "Bapatla", "2026", "Repalle",
                                       server=url, poll=0.01), "img_new")
            _eq(len(state["bytes"]), before)
        check("the same image sent again is not uploaded twice", second_send_is_answered_at_once)

        def wrong_key_says_401():
            try:
                client.register_raster(path, "bad", "drone", "x", "2026", "x", server=url, poll=0.01)
            except client.ServerError as e:
                assert "401 from /upload" in str(e), e     # the panel forgets the key on this
                return
            raise AssertionError("a wrong key was accepted")
        check("a wrong upload key is reported so the panel can ask again", wrong_key_says_401)
    finally:
        srv.shutdown()
        _os.remove(path)


def _with_no_discovery(client, fn):
    """Run fn with the discovery endpoint pointed somewhere dead.

    A laptop with no route to the backend is the normal case this has to
    survive, so it is worth testing rather than assuming.
    """
    old = client.DISCOVERY
    client.DISCOVERY = "http://127.0.0.1:9/nothing"
    try:
        return fn()
    finally:
        client.DISCOVERY = old


def _city3d_checks():
    import io
    import json as _json
    import os as _os
    import tempfile
    import threading
    import zipfile
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from building_delineator import client
    from building_delineator.gui.panel import is_3d_run
    from building_delineator.gui.job import City3DTask

    def picks_3d_runs():
        assert is_3d_run({"jobId": "j", "task": "scene3d"})
        assert is_3d_run({"jobId": "j", "task": "x", "taskLabel": "3D city model"})
        assert not is_3d_run({"jobId": "j", "task": "hisup"})
        assert not is_3d_run(None)
    check("Open 3D in QGIS is offered for 3D city model runs only", picks_3d_runs)

    def zip_bytes(names):
        b = io.BytesIO()
        with zipfile.ZipFile(b, "w") as z:
            for n in names:
                z.writestr(n, "x" * 10)
        return b.getvalue()

    def unzip_refuses_escape():
        d = tempfile.mkdtemp()
        zp = _os.path.join(d, "bad.zip")
        open(zp, "wb").write(zip_bytes(["ok.txt", "../evil.txt"]))
        try:
            client.safe_unzip(zp, _os.path.join(d, "out"))
            raise AssertionError("unpacked a path outside the folder")
        except client.ServerError:
            pass
        assert not _os.path.exists(_os.path.join(d, "evil.txt"))
    check("a package cannot write outside its own folder", unzip_refuses_escape)

    PKG = zip_bytes(["city3d.qgz", "scene_3dtiles/tileset.json", "objects.gpkg"])
    calls = {"post": 0, "get": 0, "dl": 0}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj):
            b = _json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_POST(self):
            calls["post"] += 1
            self._json({"state": "building"})

        def do_GET(self):
            if "download=1" in self.path:
                calls["dl"] += 1
                self.send_response(200)
                self.send_header("content-length", str(len(PKG)))
                self.end_headers()
                self.wfile.write(PKG)
                return
            calls["get"] += 1
            self._json({"state": "uploading"} if calls["get"] < 2 else {"state": "ready", "bytes": len(PKG)})

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = "http://127.0.0.1:%d" % srv.server_port
    out = _os.path.join(tempfile.mkdtemp(), "job_x")
    import time as _t
    sleep = _t.sleep
    _t.sleep = lambda s: None
    try:
        def fetches_and_unpacks():
            t = City3DTask(url, "job_x", out)
            t.isCanceled = lambda: False          # the QGIS stub answers truthy
            t.setProgress = lambda p: None
            assert t.run() is True, t._error
            _eq(t._qgz, _os.path.join(out, "city3d.qgz"))
            assert _os.path.exists(_os.path.join(out, "scene_3dtiles", "tileset.json"))
            assert not _os.path.exists(_os.path.join(out, "package.zip")), "the zip is removed"
            _eq(calls["dl"], 1)
        check("Open 3D in QGIS packs, waits, downloads and unpacks the run", fetches_and_unpacks)

        def second_open_does_not_download_again():
            calls["get"] = 5
            t = City3DTask(url, "job_x", out)
            t.isCanceled = lambda: False          # the QGIS stub answers truthy
            t.setProgress = lambda p: None
            assert t.run() is True, t._error
            _eq(calls["dl"], 1)
        check("opening the same 3D run again reuses the unpacked package",
              second_open_does_not_download_again)
    finally:
        _t.sleep = sleep
        srv.shutdown()


def _eq(got, want):
    assert got == want, f"expected {want!r}, got {got!r}"


def _in(needle, hay):
    assert needle in hay, f"{needle!r} not in {hay!r}"


if __name__ == "__main__":
    sys.exit(main())
