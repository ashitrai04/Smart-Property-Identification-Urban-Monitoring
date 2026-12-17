"""Fetch this project's weights, elevation and imagery onto a new node.

Runs ON THE NEW NODE, not on the laptop:

    python pull_node.py --from https://<tunnel>.trycloudflare.com \\
                        --token <token> --base /workspace/.../urbanly

    python pull_node.py ... --plan      list what is missing, fetch nothing
    python pull_node.py ... --only weights,elevation

Why pull and not push. The node is reached through a Jupyter notebook, with
no ssh, so the laptop cannot drive a transfer into it. Going the other way
through the laptop's Cloudflare tunnel, a proxied REQUEST body is capped at
100 MB - an upload would have to be hand-chunked and reassembled - while a
RESPONSE is not capped. So the node pulls, and `curl -C -` makes a dropped
transfer resume for free. Over a 9 Mbit/s uplink and 58 GB, something will
drop; the only question is whether that costs a minute or the whole run.

Order is deliberate. Weights and elevation first, then the small satellite
scenes, then the 45.9 GB drone survey last - so the node can serve satellite
detection after about three hours instead of after fourteen.

Nothing is deleted and nothing is overwritten in place: a file whose size
already matches the manifest is left alone, so this is safe to re-run as
often as the link drops.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request

# Where each manifest root lands on the node, relative to --base. The repo
# itself is cloned separately; weights go inside it because that is where
# gpu-server looks for them.
TARGETS = {
    "weights": "Smart-Property-Identification-Urban-Monitoring/gpu-server/weights",
    "elevation": "DSM/elevation",
    "geo": "GEO_SERVE",
}

# Smallest-useful-first. Anything not matched keeps manifest order, and the
# single huge drone orthophoto is forced last by name.
PRIORITY = ("weights/", "elevation/", "geo/ongole_2017", "geo/ongole_2026")
LAST = "Ongole_ORI_V3"


def human(n):
    for u in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or u == "TB":
            return "%d B" % n if u == "B" else "%.1f %s" % (n, u)
        n /= 1024.0
    return str(n)


def rank(path):
    if LAST in path:
        return (9, path)
    for i, p in enumerate(PRIORITY):
        if path.startswith(p):
            return (i, path)
    return (len(PRIORITY), path)


def manifest(base_url, token, timeout=120):
    req = urllib.request.Request(base_url.rstrip("/") + "/raw/manifest",
                                 headers={"x-urbanly-token": token})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def fetch(base_url, token, rel, dest, want, tries=6):
    """curl with resume until the file is the size the manifest promised.

    Each attempt resumes from whatever is on disk, so a drop costs only the
    bytes in flight. curl exits non-zero on a broken transfer, which is not
    a failure here - it is the normal case this loop exists to absorb.
    """
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    url = base_url.rstrip("/") + "/raw/file/" + rel
    for attempt in range(1, tries + 1):
        have = os.path.getsize(dest) if os.path.exists(dest) else 0
        if have == want:
            return True, have
        if have > want:
            print("      ! %s is larger here (%s) than the manifest says (%s)"
                  " - left alone" % (rel, human(have), human(want)))
            return False, have
        cmd = ["curl", "-sS", "--fail", "-C", "-",
               "-H", "x-urbanly-token: " + token,
               "--connect-timeout", "30", "--max-time", "0",
               "--retry", "3", "--retry-delay", "5",
               "-o", dest, url]
        t0 = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True)
        now = os.path.getsize(dest) if os.path.exists(dest) else 0
        got = now - have
        dt = max(time.time() - t0, 0.001)
        if now == want:
            print("      got %s in %.0fs (%.1f Mbit/s)"
                  % (human(got), dt, got * 8 / dt / 1e6))
            return True, now
        print("      attempt %d/%d stopped at %s of %s (+%s)%s"
              % (attempt, tries, human(now), human(want), human(got),
                 " - " + (r.stderr or "").strip()[:80] if r.stderr else ""))
        if got <= 0 and attempt >= 3:
            # Three attempts that moved nothing is a wall, not a blip.
            return False, now
        time.sleep(min(5 * attempt, 30))
    return os.path.getsize(dest) == want if os.path.exists(dest) else False, 0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="src", required=True, help="laptop tunnel URL")
    ap.add_argument("--token", required=True)
    ap.add_argument("--base", default="/workspace/proj/users/mokshda_tbi/urbanly")
    ap.add_argument("--only", default="", help="comma list: weights,elevation,geo")
    ap.add_argument("--plan", action="store_true")
    a = ap.parse_args()

    only = {x.strip() for x in a.only.split(",") if x.strip()}
    try:
        m = manifest(a.src, a.token)
    except Exception as e:
        print("could not read the manifest from %s: %s" % (a.src, e))
        print("is the laptop's data server up, and is the token right?")
        return 2

    files = [f for f in m["files"]
             if not only or f["path"].split("/")[0] in only]
    files.sort(key=lambda f: rank(f["path"]))

    todo, done, total_todo = [], 0, 0
    for f in files:
        root = f["path"].split("/")[0]
        if root not in TARGETS:
            continue
        dest = os.path.join(a.base, TARGETS[root],
                            f["path"].split("/", 1)[1].replace("/", os.sep))
        have = os.path.getsize(dest) if os.path.exists(dest) else 0
        if have == f["bytes"]:
            done += 1
            continue
        todo.append((f["path"], dest, f["bytes"], have))
        total_todo += f["bytes"] - have

    print("manifest: %d files, %s" % (m["count"], human(m["total_bytes"])))
    print("here already: %d | to fetch: %d files, %s\n"
          % (done, len(todo), human(total_todo)))
    if a.plan or not todo:
        for rel, dest, want, have in todo[:40]:
            print("   %-54s %9s%s" % (rel[:54], human(want - have),
                                      "  (resume)" if have else ""))
        if len(todo) > 40:
            print("   ... and %d more" % (len(todo) - 40))
        return 0

    t0, moved, failed = time.time(), 0, []
    for i, (rel, dest, want, have) in enumerate(todo, 1):
        print("[%d/%d] %s  (%s%s)"
              % (i, len(todo), rel, human(want - have),
                 ", resuming from " + human(have) if have else ""), flush=True)
        ok, now = fetch(a.src, a.token, rel, dest, want)
        if ok:
            moved += want - have
        else:
            failed.append(rel)
            print("      ! not finished - re-run to resume")
    dt = time.time() - t0
    print("\nfetched %s in %.1f min (%.1f Mbit/s average)"
          % (human(moved), dt / 60, moved * 8 / max(dt, 1) / 1e6))
    if failed:
        print("unfinished (%d): %s" % (len(failed), ", ".join(failed[:8])))
        return 1
    print("every file matches the manifest.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
