"""Run an area job without freezing QGIS.

The panel cannot simply poll in the GUI thread: an area job is minutes, and
every blocking request would stutter the canvas. QgsTask puts the polling on a
worker thread; results come back as signals, which Qt delivers on the GUI
thread, so the layer is only ever touched from where it is safe to touch it.

The task emits buildings as they arrive rather than at the end, because the
server publishes each window as it finishes and watching the work is the point.
"""
from qgis.core import QgsTask
from qgis.PyQt.QtCore import pyqtSignal

from .. import client


class AreaJobTask(QgsTask):
    # list of {"reg": ring, "raw": ring, "area_m2": float}
    found = pyqtSignal(list)
    note = pyqtSignal(str)
    failed = pyqtSignal(str)
    # The job id, as soon as the server issues it. The panel needs it to fetch
    # a result that was never streamed, and to ask the height server about the
    # same run - neither of which it could do while the id lived only here.
    started_job = pyqtSignal(str)
    # (cache key, model-server imagery id) once a QGIS raster is registered,
    # so the panel remembers it and the next run does not send it again.
    registered = pyqtSignal(str, str)

    def __init__(self, server, task, aoi, params, description="Delineating buildings",
                 registrations=None):
        super().__init__(description, QgsTask.CanCancel)
        self.server, self.task, self.aoi, self.params = server, task, aoi, params
        # Rasters open in QGIS that the server has never seen: each is made
        # into an upload copy, registered, and its id put in params[param].
        self.registrations = list(registrations or [])
        self.job_id = None
        self.total = 0
        self._error = ""

    def _register(self, r):
        import os
        import tempfile
        from .. import register as R
        tmp = os.path.join(tempfile.gettempdir(),
                           "urbanly_upload_%s.tif" % os.urandom(4).hex())
        try:
            self.note.emit("Preparing %s for the server%s…"
                           % (r["label"], " (the drawn area only - the file is large)"
                              if r.get("clip") else ""))
            R.make_upload_copy(r["src"], tmp, clip=r.get("clip"), clip_srs=r.get("clip_srs"))
            self.note.emit("   upload copy %.0f MB" % (os.path.getsize(tmp) / 1e6))
            last = [-10.0]

            def prog(pct, msg):
                self.setProgress(min(99.0, pct))
                if pct - last[0] >= 10 or pct >= 100:
                    last[0] = pct
                    self.note.emit("   " + msg)
            gid = client.register_raster(
                tmp, r["token"], r["kind"], r["district"], r["captured"], r["label"],
                server=self.server, on_progress=prog, is_cancelled=self.isCanceled)
        finally:
            try:
                os.remove(tmp)
            except OSError:
                pass
        self.registered.emit(r["key"], gid)
        self.note.emit("   registered - on the server's list and the webapp's map now")
        return gid

    def run(self):
        """Worker thread: register any QGIS raster, start the job, then poll until it ends."""
        try:
            for r in self.registrations:
                self.params[r["param"]] = self._register(r)
                if self.isCanceled():
                    return False
            self.setProgress(0)
        except client.ServerError as e:
            self._error = "Could not send the image to the server: %s" % e
            return False
        except Exception as e:                       # GDAL, disk
            self._error = "Could not prepare the image: %s" % e
            return False
        try:
            job = client.start_area(self.aoi, task=self.task, server=self.server, **self.params)
        except client.ServerError as e:
            self._error = str(e)
            return False
        self.job_id = job["id"]
        self.started_job.emit(self.job_id)
        img = job.get("imagery") or {}
        where = img.get("name") or img.get("id")
        # A large area is split on the server into ~1 km pieces that run in
        # parallel and are joined into one seamless result; say so, because
        # nothing streams in while the pieces run.
        self.note.emit(f"Job {self.job_id} queued" + (f" on {where}" if where else "")
                       + (" - large area, run in pieces and joined" if str(self.job_id).startswith("split_") else ""))

        since = 0
        while True:
            if self.isCanceled():
                self._cancel_remote()
                return False
            try:
                live = client.area_live(self.job_id, since=since, server=self.server)
            except client.ServerError as e:
                # One failed poll is not a failed job - a tunnel hiccups.
                self.note.emit(f"(retrying: {e})")
                self._sleep(2)
                continue

            since = live.get("next", since)
            items = live.get("items") or []
            if items:
                self.total += len(items)
                self.found.emit(items)
            self.setProgress(float(live.get("percent") or 0))

            status = live.get("status")
            if status == "done":
                return True
            if status in ("failed", "cancelled"):
                try:
                    st = client.area_status(self.job_id, server=self.server)
                    self._error = st.get("message") or f"job {status}"
                except client.ServerError:
                    self._error = f"job {status}"
                return False
            self._sleep(1.2)

    def _sleep(self, seconds):
        """Sleep in short slices so cancelling is responsive."""
        import time
        end = time.time() + seconds
        while time.time() < end:
            if self.isCanceled():
                return
            time.sleep(0.1)

    def _cancel_remote(self):
        if not self.job_id:
            return
        try:
            client.area_cancel(self.job_id, server=self.server)
        except client.ServerError:
            pass        # the job ends on its own soon enough

    def finished(self, ok):
        if not ok and self._error:
            self.failed.emit(self._error)


class City3DTask(QgsTask):
    """Fetch a 3D city model run as a ready QGIS package, off the GUI thread.

    Asks the server to pack the run (a no-op when it is packed already), waits
    for it, downloads it - from Cloudflare when the server put it there, else
    through the server - and unpacks it into `out_dir`. A package already
    unpacked there at the same size is not fetched again. The panel opens the
    project when `ready` arrives.
    """
    note = pyqtSignal(str)
    failed = pyqtSignal(str)
    ready = pyqtSignal(str)          # path of city3d.qgz

    def __init__(self, server, jid, out_dir, description="Fetching the 3D city model"):
        super().__init__(description, QgsTask.CanCancel)
        self.server, self.jid, self.out_dir = server, jid, out_dir
        self._error, self._qgz = "", ""

    def run(self):
        import os
        import time
        try:
            st = client.export3d_start(self.jid, server=self.server)
            t0, said = time.time(), ""
            while st.get("state") in ("building", "uploading"):
                if self.isCanceled():
                    return False
                msg = {"building": "Packing the models for QGIS on the server…",
                       "uploading": "Putting the package on the download store…"}[st["state"]]
                if msg != said:
                    self.note.emit(msg)
                    said = msg
                if time.time() - t0 > 3600:
                    raise client.ServerError("the server took over an hour to pack it")
                time.sleep(5)
                st = client.export3d_state(self.jid, server=self.server)
            if st.get("state") != "ready":
                raise client.ServerError(st.get("why") or "the server could not pack this run (%s)"
                                         % st.get("state"))
            size = int(st.get("bytes") or 0)
            qgz = os.path.join(self.out_dir, "city3d.qgz")
            mark = os.path.join(self.out_dir, ".urbanly_package")
            try:
                same = os.path.exists(qgz) and open(mark).read().strip() == str(size)
            except OSError:
                same = False
            if same:
                self.note.emit("Already downloaded - opening it.")
                self._qgz = qgz
                return True
            os.makedirs(self.out_dir, exist_ok=True)
            zpath = os.path.join(self.out_dir, "package.zip")
            url = st.get("url") or (self.server.rstrip("/") + "/area/%s/export3d?download=1" % self.jid)
            self.note.emit("Downloading %.0f MB%s…" % (size / 1e6, " from Cloudflare" if st.get("url") else ""))
            last = [-10]

            def prog(done, total):
                pct = 100.0 * done / (total or size or 1)
                self.setProgress(min(95.0, pct * 0.95))
                if pct - last[0] >= 10:
                    last[0] = pct
                    self.note.emit("   %.0f%% of %.0f MB" % (pct, (total or size) / 1e6))
            client.download(url, zpath, on_progress=prog, is_cancelled=self.isCanceled)
            self.note.emit("Unpacking…")
            client.safe_unzip(zpath, self.out_dir)
            os.remove(zpath)
            with open(mark, "w") as fh:
                fh.write(str(size))
            if not os.path.exists(qgz):
                raise client.ServerError("the package has no city3d.qgz")
            self.setProgress(100)
            self._qgz = qgz
            return True
        except client.ServerError as e:
            self._error = str(e)
            return False
        except Exception as e:                                       # noqa: BLE001
            self._error = "%s: %s" % (e.__class__.__name__, e)
            return False

    def finished(self, ok):
        if ok and self._qgz:
            self.ready.emit(self._qgz)
        elif not self.isCanceled():
            self.failed.emit(self._error or "stopped")
