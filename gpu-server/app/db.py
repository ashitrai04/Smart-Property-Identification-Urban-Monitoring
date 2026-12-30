"""SQLite catalog: imagery, jobs and their results.

SQLite (WAL) needs no database server and no root, which suits a shared GPU box;
the heavy geometry lives in one GeoPackage per job (itself SQLite with an R-tree
index), so bbox queries for the map stay fast.
"""
import json
import os
import sqlite3
import threading
import time
import uuid

from config import DB_PATH

_local = threading.local()

# Which jobs belong to THIS server process. Two model servers on two cards
# share one catalogue, and without this each took whatever was queued first -
# so a card ran buildings, then land use, then buildings again, dropping and
# reloading several GB of weights at every switch. A job now carries the queue
# of the server that accepted it and only that server runs it. Unset is the
# default queue, which also owns every job from before this existed.
QUEUE = os.environ.get("SP_QUEUE", "").strip()
# Which server process holds a running job. Several servers share one queue
# (several per card, both cards), so "requeue the running jobs after a
# restart" has to mean THIS server's running jobs: requeueing a neighbour's
# would run it twice. A server keeps its owner name across restarts (it is
# set by whoever starts it, from its port), so a restarted server still finds
# the jobs it was running when it went down. Unset is the first server, which
# also owns every job from before this column existed.
OWNER = os.environ.get("SP_OWNER", "").strip()
_MINE = "coalesce(json_extract(params, '$._queue'), '') = ?"

SCHEMA = """
CREATE TABLE IF NOT EXISTS imagery (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    kind TEXT NOT NULL,                -- drone | satellite
    district TEXT,
    captured TEXT,                     -- capture date (free text / ISO)
    source_path TEXT,
    cog_path TEXT,
    status TEXT NOT NULL,              -- ingesting | ready | failed
    error TEXT,
    bounds TEXT,                       -- JSON [w, s, e, n] in EPSG:4326
    crs TEXT,
    gsd_m REAL,
    width INTEGER, height INTEGER, bands INTEGER,
    source_bytes INTEGER, cog_bytes INTEGER,
    created REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    imagery_id TEXT NOT NULL REFERENCES imagery(id),
    task TEXT NOT NULL,                -- segment | fusion | pothole
    params TEXT,                       -- JSON
    status TEXT NOT NULL,              -- queued | running | done | failed | cancelled
    progress REAL DEFAULT 0,
    message TEXT,
    result_dir TEXT,
    layers TEXT,                       -- JSON {layer: feature_count}
    stats TEXT,                        -- JSON summary
    device TEXT,
    created REAL NOT NULL, started REAL, finished REAL
);
CREATE INDEX IF NOT EXISTS jobs_imagery ON jobs(imagery_id);
CREATE INDEX IF NOT EXISTS jobs_status ON jobs(status);
"""


def conn():
    c = getattr(_local, "c", None)
    if c is None:
        c = sqlite3.connect(DB_PATH, timeout=30, check_same_thread=False)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("PRAGMA foreign_keys=ON")
        _local.c = c
    return c


def init():
    conn().executescript(SCHEMA)
    try:
        conn().execute("ALTER TABLE jobs ADD COLUMN owner TEXT")
    except sqlite3.OperationalError:
        pass                                    # already there - another server added it
    # A restart interrupts running jobs; put them back in the queue - only the
    # ones THIS server was running (see OWNER).
    conn().execute("UPDATE jobs SET status='queued', message='requeued after restart' "
                   "WHERE status='running' AND coalesce(owner, '') = ? AND " + _MINE,
                   (OWNER, QUEUE))
    conn().commit()


def _row(r, json_cols=("bounds", "params", "layers", "stats")):
    if r is None:
        return None
    d = dict(r)
    for k in json_cols:
        if d.get(k):
            try:
                d[k] = json.loads(d[k])
            except (TypeError, ValueError):
                pass
    return d


def new_id(prefix):
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


# ── imagery ─────────────────────────────────────────────────────
def add_imagery(**f):
    f.setdefault("id", new_id("img"))
    f.setdefault("created", time.time())
    if isinstance(f.get("bounds"), (list, tuple)):
        f["bounds"] = json.dumps(f["bounds"])
    cols = ",".join(f)
    conn().execute(f"INSERT INTO imagery ({cols}) VALUES ({','.join('?' * len(f))})", tuple(f.values()))
    conn().commit()
    return f["id"]


def update_imagery(img_id, **f):
    if isinstance(f.get("bounds"), (list, tuple)):
        f["bounds"] = json.dumps(f["bounds"])
    sets = ",".join(f"{k}=?" for k in f)
    conn().execute(f"UPDATE imagery SET {sets} WHERE id=?", (*f.values(), img_id))
    conn().commit()


def get_imagery(img_id):
    return _row(conn().execute("SELECT * FROM imagery WHERE id=?", (img_id,)).fetchone())


def list_imagery():
    return [_row(r) for r in conn().execute("SELECT * FROM imagery ORDER BY created DESC")]


def delete_imagery(img_id):
    conn().execute("DELETE FROM jobs WHERE imagery_id=?", (img_id,))
    conn().execute("DELETE FROM imagery WHERE id=?", (img_id,))
    conn().commit()


# ── jobs ────────────────────────────────────────────────────────
def add_job(imagery_id, task, params):
    jid = new_id("job")
    conn().execute(
        "INSERT INTO jobs (id, imagery_id, task, params, status, created) VALUES (?,?,?,?, 'queued', ?)",
        (jid, imagery_id, task, json.dumps(dict(params or {}, _queue=QUEUE)), time.time()))
    conn().commit()
    return jid


def update_job(jid, **f):
    for k in ("layers", "stats", "params"):
        if isinstance(f.get(k), (dict, list)):
            f[k] = json.dumps(f[k])
    sets = ",".join(f"{k}=?" for k in f)
    conn().execute(f"UPDATE jobs SET {sets} WHERE id=?", (*f.values(), jid))
    conn().commit()


def get_job(jid):
    return _row(conn().execute("SELECT * FROM jobs WHERE id=?", (jid,)).fetchone())


def delete_job(jid):
    """Forget a job. The caller removes its result directory."""
    conn().execute("DELETE FROM jobs WHERE id=?", (jid,))
    conn().commit()


def list_jobs(imagery_id=None):
    if imagery_id:
        rows = conn().execute("SELECT * FROM jobs WHERE imagery_id=? ORDER BY created DESC", (imagery_id,))
    else:
        rows = conn().execute("SELECT * FROM jobs ORDER BY created DESC")
    return [_row(r) for r in rows]


def _owner_alive(owner):
    """Is the server that owns a running job still answering?

    Owners are named after their port ("port8802"); the unnamed owner is the
    first server on UN_MODEL_PORT. Unknown names count as alive, so nothing
    is requeued on a guess.
    """
    import urllib.request
    if owner == OWNER:
        return True
    if owner == "":
        port = int(os.environ.get("UN_MODEL_PORT", "8800"))
    elif owner.startswith("port") and owner[4:].isdigit():
        port = int(owner[4:])
    else:
        return True
    for path in ("/api/health", "/health"):
        try:
            urllib.request.urlopen("http://127.0.0.1:%d%s" % (port, path), timeout=4)
            return True
        except Exception:
            pass
    return False


def requeue_orphans():
    """Put back in the queue any job held by a server that has stopped.

    A server that dies mid-job leaves that job "running" for ever - nothing
    else will take it, and a split run waits on it without end. Every server
    checks this periodically, so whichever is alive frees the work of
    whichever is not. Returns the ids requeued.
    """
    c = conn()
    rows = c.execute("SELECT id, coalesce(owner, '') AS owner FROM jobs "
                     "WHERE status='running'").fetchall()
    dead_owners = {o for o in {r["owner"] for r in rows} if not _owner_alive(o)}
    out = []
    for r in rows:
        if r["owner"] in dead_owners:
            n = c.execute("UPDATE jobs SET status='queued', progress=0, "
                          "message='requeued: the server running it stopped' "
                          "WHERE id=? AND status='running' AND coalesce(owner,'')=?",
                          (r["id"], r["owner"])).rowcount
            if n:
                out.append(r["id"])
    c.commit()
    return out


def next_queued():
    """The oldest job queued for this server, claimed so no other can take it.

    The claim is a conditional UPDATE: if two processes pick the same row, only
    one sees its UPDATE change it, and the other moves on.
    """
    c = conn()
    while True:
        row = c.execute("SELECT * FROM jobs WHERE status='queued' AND " + _MINE +
                        " ORDER BY created LIMIT 1", (QUEUE,)).fetchone()
        if row is None:
            return None
        won = c.execute("UPDATE jobs SET status='running', owner=? WHERE id=? AND status='queued'",
                        (OWNER, row["id"])).rowcount
        c.commit()
        if won:
            return _row(row)
