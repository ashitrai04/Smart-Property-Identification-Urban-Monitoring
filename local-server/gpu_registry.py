"""Which machine the deployed webapp is sent to, when more than one can serve.

Two laptops can serve the models: the main one (RTX 3050, 6 GB) and trishul
(RTX 3050, 4 GB). Both run local-server/run.py, both open a Cloudflare quick
tunnel, and both wrote their address into the same R2 key — a single slot,
last writer wins. So which machine the webapp talked to was decided by
whichever host published most recently, not by which host is faster. Measured
on the same 0.1 km^2 AOI, satellite building delineation takes ~197 s on the
main laptop and ~1084 s on trishul, so losing that coin flip costs a quarter
of an hour per run. And trishul's tunnel watchdog republishes whenever it
replaces a tunnel, so it could take the slot back at any moment with the main
laptop sitting idle.

The reverse was broken too: stopping the main laptop called publish(clear),
which marked the whole stack offline even though trishul was still up — the
webapp then fell back to the Hugging Face CPU Space instead of to the other
laptop.

So the key now holds a registry: one entry per machine, each with a priority
and a heartbeat. A host rewrites only its OWN entry, then recomputes the
winner — the lowest priority number that is online with a fresh heartbeat.
`url`, `online` and `updated` keep their old meaning, so the backend's
/api/gpu-server and every already-deployed client go on working untouched;
they are simply pointed at the best machine instead of the newest one. The
full list is published alongside as `servers`, for a client that wants to fail
over by itself rather than wait for the next heartbeat.

Priority defaults to 100 minus VRAM in GB, so the bigger card wins on its own
and a new machine needs no configuration. Set URBANLY_PRIORITY to override;
lower wins.
"""
import json
import os
import platform
import subprocess
import time

R2_KEY = "runtime/gpu_server.json"

# How often a serving host refreshes its entry, and how long an entry is
# believed after its last heartbeat. The gap has to cover a missed beat: a
# single slow R2 write must not hand the webapp to the slower laptop.
HEARTBEAT_S = 60
STALE_S = 150


def host_id():
    """Stable name for this machine, so restarts reuse their own entry."""
    return (os.environ.get("URBANLY_HOST") or platform.node() or "unknown").strip().lower()


def vram_gb():
    """Total VRAM, for the default priority. 0 when there is no usable card."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10)
        vals = [float(x) for x in out.stdout.split() if x.replace(".", "").isdigit()]
        if vals:
            return round(max(vals) / 1024.0, 2)
    except Exception:
        pass
    return 0.0


def priority(gb=None):
    """Lower wins. Default ranks by card size so no host needs configuring."""
    env = os.environ.get("URBANLY_PRIORITY", "").strip()
    if env:
        try:
            return int(float(env))
        except ValueError:
            pass
    gb = vram_gb() if gb is None else gb
    return int(round(100 - gb))


def _live(entry, now):
    return bool(entry.get("online")) and (now - float(entry.get("heartbeat") or 0)) <= STALE_S


def pick(servers, now=None):
    """The entry the webapp should be sent to, or None.

    Lowest priority number first; a bigger card breaks a tie, then the fresher
    heartbeat. Entries whose heartbeat has gone stale are ignored — that is
    what makes a host disappearing (lid shut, power cut) hand over on its own,
    with no clean shutdown to write the handover.
    """
    now = time.time() if now is None else now
    alive = [e for e in servers.values() if e.get("url") and _live(e, now)]
    if not alive:
        return None
    return min(alive, key=lambda e: (int(e.get("priority", 100)),
                                     -float(e.get("gpu_gb") or 0),
                                     -float(e.get("heartbeat") or 0)))


def merge(doc, host, url, prio, gb, online=True, now=None):
    """Put this host's entry into `doc` and recompute the winner.

    Returns the document to write. Anything already in the key that is not
    ours is left exactly as it is, including entries for machines this one has
    never heard of.
    """
    now = int(time.time() if now is None else now)
    servers = dict(doc.get("servers") or {})
    # A doc written by the old single-slot publisher has a url and no servers.
    # Keep that address as an entry for its own host so the machine that wrote
    # it is not dropped the first time a new publisher touches the key.
    if not servers and doc.get("url") and doc.get("online"):
        prev = str(doc.get("host") or "legacy").lower()
        if prev != host:
            servers[prev] = {"url": doc["url"], "priority": 99, "gpu_gb": 0,
                             "heartbeat": int(doc.get("updated") or now), "online": True}
    mine = {"url": None if not online else str(url).rstrip("/"),
            "priority": int(prio), "gpu_gb": float(gb or 0),
            "heartbeat": now, "online": bool(online and url)}
    # An entry under another name holding the address we just claimed is the
    # same machine seen twice - the `legacy` placeholder above is exactly that
    # once its machine registers properly. Left in, it would appear in the
    # fallback list as a second copy of one host, and a client would spend a
    # probe timeout on the address that had just failed.
    if mine["url"]:
        servers = {h: v for h, v in servers.items()
                   if h == host or str(v.get("url") or "").rstrip("/") != mine["url"]}
    # Forget a machine that has not beaten in a day, so the key does not grow
    # an entry for every machine that ever served once.
    servers = {h: v for h, v in servers.items()
               if h == host or now - float(v.get("heartbeat") or 0) < 86400}
    servers[host] = mine
    best = pick(servers, now)
    order, seen = [], set()
    for v in sorted([v for v in servers.values() if v.get("url") and _live(v, now)],
                    key=lambda v: (int(v.get("priority", 100)), -float(v.get("gpu_gb") or 0))):
        if v["url"] not in seen:
            seen.add(v["url"])
            order.append(v)
    return {"url": (best or {}).get("url"),
            "online": best is not None,
            "updated": now,
            "host": next((h for h, e in servers.items() if best is not None and e is best), None),
            # Priority order, for a client that would rather try the next host
            # itself than wait out a heartbeat.
            "fallbacks": [v["url"] for v in order],
            "servers": servers}


def r2_client(e):
    """boto3 client for the registry bucket, or None when it is not configured.

    R2_REGISTRY_BUCKET, when set, overrides R2_BUCKET_NAME for this one
    object. It exists because an R2 API token scopes to a BUCKET, never to a
    key: a token minted so a serving node can publish its address would,
    pointed at the main bucket, also be able to read everything else in there
    - the district rasters and the issued reports. Giving the registry its own
    bucket makes a node's token worth nothing beyond announcing an address,
    which matters most for a node on a machine we do not own.

    Unset, it is the main bucket and nothing changes.
    """
    acc = (e.get("R2_ACCOUNT_ID", "").replace("https://", "")
           .replace(".r2.cloudflarestorage.com", "").replace("/", "").strip())
    # Each stripped before the fallback: a key left blank in a .env is a
    # value of "   ", which is truthy, and would otherwise win and then
    # strip away to nothing - silently turning publishing off.
    bucket = ((e.get("R2_REGISTRY_BUCKET") or "").strip()
              or (e.get("R2_BUCKET_NAME") or "").strip())
    if not (acc and e.get("R2_ACCESS_KEY_ID") and e.get("R2_SECRET_ACCESS_KEY")
            and bucket):
        return None, None
    import boto3
    return boto3.client("s3", endpoint_url=f"https://{acc}.r2.cloudflarestorage.com",
                        aws_access_key_id=e["R2_ACCESS_KEY_ID"],
                        aws_secret_access_key=e["R2_SECRET_ACCESS_KEY"],
                        region_name="auto"), bucket


def write(e, url, online=True, host=None, prio=None, gb=None, attempts=3):
    """Read the registry, merge this host's entry, write it back.

    Read-modify-write, so two hosts beating a minute apart can in principle
    collide. The write is read back and retried when our own entry did not
    survive; a loss that slips through is repaired by the next heartbeat, and
    costs nothing worse than one minute of the webapp pointing at the other
    machine. Conditional writes were not used because the cluster's older
    botocore has no IfMatch.

    Returns (published_url, is_us) or (None, False).
    """
    s3, bucket = r2_client(e)
    if s3 is None:
        return None, False
    host = host or host_id()
    gb = vram_gb() if gb is None else gb
    prio = priority(gb) if prio is None else prio
    for n in range(attempts):
        doc = {}
        try:
            doc = json.loads(s3.get_object(Bucket=bucket, Key=R2_KEY)["Body"].read())
        except Exception:
            pass                      # first publish, or the key is unreadable
        if not isinstance(doc, dict):
            doc = {}
        out = merge(doc, host, url, prio, gb, online=online)
        s3.put_object(Bucket=bucket, Key=R2_KEY, Body=json.dumps(out).encode(),
                      ContentType="application/json")
        try:
            back = json.loads(s3.get_object(Bucket=bucket, Key=R2_KEY)["Body"].read())
            mine = (back.get("servers") or {}).get(host) or {}
            if mine.get("heartbeat") == out["servers"][host]["heartbeat"]:
                return back.get("url"), back.get("host") == host
        except Exception:
            return out.get("url"), out.get("host") == host
        if n < attempts - 1:
            time.sleep(0.4 + n)
    return out.get("url"), out.get("host") == host
