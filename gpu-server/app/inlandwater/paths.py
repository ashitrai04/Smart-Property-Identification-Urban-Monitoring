"""Where this module keeps its data, and how a fresh node gets a head start.

Two directories matter.

  seed/   ships with the repository. It holds the OpenStreetMap inventory and
          a seeded observation history, so a node that has just been cloned
          can answer the inventory and the time-series endpoints before it has
          ever reached Overpass or Copernicus. Read-only; never written to.

  DATA/inlandwater/   is the working copy, under the server's data root
          (config.DATA, i.e. SP_DATA or gpu-server/data). Everything the
          server writes goes here.

On first use each seed file is copied across, once. Copying rather than
reading in place is deliberate: the SQLite store is written to on every
observation, and writing into a checked-out repository would leave a dirty
working tree on a machine whose only job is to serve.

Importing gpu-server's config is wrapped, because this package is also used
by the standalone Matsya Drishti service, which has no such module.
"""
import shutil
from pathlib import Path

_HERE = Path(__file__).resolve().parent
SEED = _HERE / "seed"

try:                                        # inside gpu-server
    import config as _cfg
    DATA = Path(_cfg.DATA) / "inlandwater"
except Exception:                           # standalone, or config absent
    DATA = _HERE.parent.parent / "data" / "inlandwater"


def ensure(name: str) -> Path:
    """Return the working path for `name`, seeding it on first use.

    A seed file is only copied when the working copy is absent, so a node
    that has been observing for a month is never reset by a redeploy.
    """
    DATA.mkdir(parents=True, exist_ok=True)
    live = DATA / name
    if not live.exists():
        src = SEED / name
        if src.exists():
            shutil.copy2(src, live)
    return live
