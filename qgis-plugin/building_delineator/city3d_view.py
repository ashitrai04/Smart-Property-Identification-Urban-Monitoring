"""Open an Urbanly 3D city model package so it is ready to look at.

The same code runs in two places, so the result is the same either way:
  * as the package's own project macro (city3d.qgz, gpu-server's
    assets/city3d_template.qgs carries a copy of everything below the marker), and
  * from the plugin's "Open 3D in QGIS", which opens the project with macros
    off and calls ready() itself, so nobody is asked about macros.

What it does, after the project has loaded:
  1. adds the "3D models" layer (Cesium 3D Tiles) from the folder the project
     was opened from - QGIS stores those by absolute path only - and gives it
     the 3D renderer a layer added from code lacks;
  2. frames the buildings on the 2D map;
  3. opens a 3D map view looking down at the models at an angle, unless the
     project already has one open.
"""
# ---- shared with the project macro: keep the two copies the same ----------
import os

URBANLY_3D_VIEW = "Urbanly 3D"


def _iface():
    try:
        from qgis.utils import iface
        return iface
    except Exception:                                                # noqa: BLE001
        return None


def add_models_layer(prj=None):
    """The "3D models" layer, pointed at this project's folder. Returns it."""
    from qgis.core import QgsProject, QgsTiledSceneLayer
    prj = prj or QgsProject.instance()
    here = os.path.dirname(prj.fileName()).replace("\\", "/")
    ts = here + "/scene_3dtiles/tileset.json"
    if not os.path.exists(ts):
        return None
    src = "url=file:///" + ts
    old = prj.mapLayersByName("3D models")
    lyr = old[0] if old else None
    if lyr is not None and lyr.source() != src:
        lyr.setDataSource(src, "3D models", "cesiumtiles")
    if lyr is None:
        lyr = QgsTiledSceneLayer(src, "3D models", "cesiumtiles")
        if not lyr.isValid():
            return None
        prj.addMapLayer(lyr, False)
        prj.layerTreeRoot().insertLayer(0, lyr)
    if lyr.renderer3D() is None:
        # A layer added from code has no 3D renderer, and a 3D view then
        # draws nothing for it; the Data Source Manager adds one by default.
        try:
            from qgis._3d import QgsTiledSceneLayer3DRenderer
            lyr.setRenderer3D(QgsTiledSceneLayer3DRenderer())
        except Exception:                                            # noqa: BLE001
            pass
    return lyr


def _area(prj, crs):
    """The run's area in `crs`: the buildings, else the 3D models."""
    from qgis.core import QgsCoordinateTransform
    for name in ("Buildings", "3D models", "Imagery"):
        for lyr in prj.mapLayersByName(name):
            ext = lyr.extent()
            if ext.isEmpty() or not ext.isFinite():
                continue
            try:
                return QgsCoordinateTransform(lyr.crs(), crs, prj).transformBoundingBox(ext)
            except Exception:                                        # noqa: BLE001
                continue
    return None


def frame_2d(prj=None, iface=None):
    from qgis.core import QgsProject
    prj, iface = prj or QgsProject.instance(), iface or _iface()
    if not iface:
        return
    ext = _area(prj, iface.mapCanvas().mapSettings().destinationCrs())
    if ext is not None:
        iface.mapCanvas().setExtent(ext.buffered(30))
        iface.mapCanvas().refresh()


def open_3d(prj=None, iface=None):
    """A 3D map view of the models, at an angle. None if one is open already."""
    from qgis.core import QgsProject, QgsVector3D
    from qgis.PyQt.QtCore import QTimer
    prj, iface = prj or QgsProject.instance(), iface or _iface()
    if not iface or not hasattr(iface, "createNewMapCanvas3D"):
        return None
    try:
        if iface.mapCanvases3D():
            return None
    except Exception:                                                # noqa: BLE001
        pass
    canvas = iface.createNewMapCanvas3D(URBANLY_3D_VIEW)
    if canvas is None:
        return None

    def aim():
        try:
            ext = _area(prj, canvas.mapSettings().crs())
            if ext is None:
                return
            c = ext.center()
            d = max(ext.width(), ext.height(), 120.0)
            canvas.cameraController().setLookingAtMapPoint(
                QgsVector3D(c.x(), c.y(), 0.0), d * 0.85, 50.0, 0.0)
        except Exception:                                            # noqa: BLE001
            pass
    aim()
    QTimer.singleShot(1500, aim)       # again once the scene has set itself up
    return canvas


def ready(prj=None, iface=None, delay_ms=1200):
    """Everything above, the 3D view once the project has finished loading."""
    from qgis.core import QgsProject
    from qgis.PyQt.QtCore import QTimer
    prj, iface = prj or QgsProject.instance(), iface or _iface()
    add_models_layer(prj)
    frame_2d(prj, iface)
    QTimer.singleShot(delay_ms, lambda: open_3d(prj, iface))
# ---- end of the shared part -----------------------------------------------
