# Building Delineator — QGIS plugin

One polygon per building, not a semantic mask.

The plugin holds no model. It sends imagery, or the area you drew, to an
Urbanly model server and brings back footprints already regularized to
rectilinear outlines. QGIS needs no PyTorch, no CUDA and no GPU — which is
also why it installs in seconds rather than asking you to pip install into
the QGIS Python.

## The panel

The toolbar's first button opens the **Building Delineator** dock, which is
the same shape as the webapp: draw an area on the map (or use a selected
polygon layer), choose the model and the post-processing, run, and watch the
buildings appear as the server finds them — each in its own colour, as the
detector drew it, settling into its regularized outline a moment later. An
opacity slider and an export button finish the job.

Buildings are drawn live because an area job takes minutes, and a panel that
shows nothing until it finishes is indistinguishable from one that has hung.
QGIS stays responsive throughout: the polling runs on a background task.

**The model list is the server's, not the plugin's.** The panel asks the
server what it can run and how each one has to be run — whether the result is
a class map or countable features, whether it needs two dates, whether it
needs a satellite pass chosen. Nothing here has to be released for a model
added on the server to appear with the right controls. A model the server
cannot run at the moment — water quality with no Copernicus credentials, for
instance — is listed with the reason beside it rather than left out.

Water quality is the one model that asks for a date: it finds the water on
the server's own imagery and then reads Sentinel-2 for a chosen pass, so the
**Satellite pass** box lists the passes over the area you drew with the cloud
cover of each. Draw the area first — the list is specific to it.

## Two algorithms, in Processing ▸ Urbanly ▸ Buildings

**Building footprints from a raster layer** — for imagery on your own
machine. Clips the extent you choose, resamples to 12.5 cm (where the model
scores best), sends it, and writes the footprints as a polygon layer.
Georeferenced input only: the server reads the ground resolution from the
file.

**Building footprints over an area** — for imagery already ingested on the
server. Nothing is uploaded; the server reads only the windows it needs from
the orthomosaic, so the area can be far larger than anything you could send.
The progress bar is the server's real progress, and cancelling in QGIS
cancels the job on the server.

They are Processing algorithms rather than a dialog, so they work in the
graphical modeller, run in batch over many layers, and can be driven headless
from `qgis_process`.

## Install

Plugins ▸ Manage and Install Plugins ▸ Install from ZIP, and pick
`building_delineator.zip`. Then set **Model server URL** to your server —
`http://127.0.0.1:8777` when it is the same machine, or the public address
the webapp uses.

## Licence

GPL-2.0-or-later. A QGIS plugin imports `qgis.core` and is therefore a
derivative work of QGIS, which is GPL; there is no way around that and no
reason to want one. The model weights are a separate work and are not
covered by it — they stay on the server.
