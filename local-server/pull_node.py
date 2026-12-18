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
    "cogs": "Smart-Property-Identification-Urban-Monitoring/gpu-server/data/cogs",
    "geo": "GEO_SERVE",
}

# Smallest-useful-first. Anything not matched keeps manifest order, and the
# single huge drone orthophoto is forced last by name.
PRIORITY = ("weights/", "elevation/", "cogs/img_499cb7ed73", "cogs/img_c37ce2892f",
            "cogs/img_8e76417cf3", "geo/")
LAST = "img_00a4297fbc"

# Files at or above this are fetched as several concurrent byte ranges.
#
# Running two pullers side by side lifted this link from 5.7 to 7.8 Mbit/s,
# so the limit is partly per-connection rather than the uplink itself. That
# only helps while there are several files left: the Ongole orthophoto is a
# single 45.9 GB file, and one file is one stream, which is eighteen hours on
# its own. The server answers Range (that is what makes -C - work at all), so
# the same trick applies within one file.
PART_THRESHOLD = 2 * 1024**3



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


# Where the laptop announces its own address. Quick tunnels are rate limited
# and short-lived: five were minted in a few minutes here and Cloudflare then
# handed out a hostname that resolved nowhere, with cloudflared holding zero
# connections. Any URL baked into an overnight run is a URL that will be
# wrong by morning, so the node asks the registry each time instead.
REGISTRY = ("https://asashit-smart-property-backend.hf.space/api/gpu-server")


def resolve_source(src, timeout=60):
    """Return a usable base URL. "auto" means find one.

    A direct address is tried first when URBANLY_LAPTOP names one - a
    Tailscale address, say, which is point to point and subject to no quick
    tunnel rate limit. It is read from the environment rather than written
    here because this repo is public and such an address names a machine.
    """
    if src and src != "auto":
        return src
    direct = os.environ.get("URBANLY_LAPTOP", "").strip().rstrip("/")
    if direct:
        try:
            with urllib.request.urlopen(direct + "/health", timeout=10) as r:
                if r.status == 200:
                    return direct
        except Exception:
            print("  %s did not answer; falling back to the registry" % direct)
    try:
        with urllib.request.urlopen(REGISTRY, timeout=timeout) as r:
            doc = json.load(r)
    except Exception as e:
        print("  registry unreachable (%s)" % str(e)[:70])
        return None
    url = (doc or {}).get("url")
    if url and (doc or {}).get("online"):
        return url.rstrip("/")
    # The headline entry may be offline while another host still serves.
    for srv in (doc or {}).get("servers") or []:
        if srv.get("online") and srv.get("url"):
            return srv["url"].rstrip("/")
    print("  registry lists no host that is online")
    return None


def manifest(base_url, token, timeout=120):
    req = urllib.request.Request(base_url.rstrip("/") + "/raw/manifest",
                                 headers={"x-urbanly-token": token})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def fetch_ranged(base_url, token, rel, dest, want, parts, tries=6):
    """Fetch one big file as `parts` concurrent byte ranges.

    Each range goes to its own .partN beside the destination and is opened in
    append mode, so a dropped part resumes from its own length exactly as the
    whole-file path does. They are joined only once every part is the length
    it should be, so an interrupted run never leaves a short file that looks
    complete.

    No shell: curl is spawned as an argument list and its output handed an
    already-open file. The first version built a `curl ... >> part` string and
    ran it with shell=True, which works on the node and silently transfers
    nothing on Windows, where shell=True means cmd.exe and POSIX quoting is
    not understood. A transfer helper that cannot be tested where it is
    written is not worth the few characters it saves.
    """
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    url = base_url.rstrip("/") + "/raw/file/" + rel
    step = want // parts
    spans = [(i * step, (want - 1) if i == parts - 1 else (i + 1) * step - 1)
             for i in range(parts)]

    def part_path(i):
        return "%s.part%d" % (dest, i)

    def part_have(i):
        return os.path.getsize(part_path(i)) if os.path.exists(part_path(i)) else 0

    def short():
        return [i for i, (lo, hi) in enumerate(spans)
                if part_have(i) < hi - lo + 1]

    def drop_overlong():
        """Throw away any part that holds more bytes than its range.

        A part can only be too long one way: curl was asked to retry, broke
        mid-stream, started the same range again and appended it to the file
        it had already written into. The result is a valid prefix followed by
        a second copy that begins partway through - so it cannot be trimmed
        back, only refetched. This is what left a 323 MB checkpoint 1.9 MB
        long on a node, with every byte count elsewhere matching, and the
        join simply reported the wrong size and kept going.
        """
        bad = []
        for i, (lo, hi) in enumerate(spans):
            if part_have(i) > hi - lo + 1:
                bad.append(i)
                try:
                    os.remove(part_path(i))
                except OSError:
                    pass
        if bad:
            print("      part(s) %s came back too long - refetching them"
                  % ", ".join(str(i) for i in bad))

    for attempt in range(1, tries + 1):
        drop_overlong()
        running, handles = [], []
        for i in short():
            lo, hi = spans[i]
            have = part_have(i)
            fh = open(part_path(i), "ab")
            handles.append(fh)
            running.append((i, subprocess.Popen(
                ["curl", "-sS", "--fail",
                 "-H", "x-urbanly-token: " + token,
                 "-r", "%d-%d" % (lo + have, hi),
                 "--connect-timeout", "30", "--max-time", "0",
                 # Deliberately NO --retry. curl's own retry restarts the
                 # range from its first byte, and this writes into an append
                 # handle, so a mid-stream break duplicated whatever had
                 # already landed. The loop around this call resumes from the
                 # part's real length, which is the correct offset.
                 url],
                stdout=fh, stderr=subprocess.PIPE)))
        if not running:
            break
        t0, errs = time.time(), []
        before = sum(part_have(i) for i in range(parts))
        for i, pr in running:
            _, e = pr.communicate()
            if pr.returncode != 0 and e:
                errs.append("part %d: %s" % (i, e.decode(errors="replace").strip()[:70]))
        for fh in handles:
            fh.close()
        got = sum(part_have(i) for i in range(parts)) - before
        dt = max(time.time() - t0, 0.001)
        left = short()
        print("      attempt %d: +%s in %.0fs (%.1f Mbit/s), %s of %s%s"
              % (attempt, human(got), dt, got * 8 / dt / 1e6,
                 human(sum(part_have(i) for i in range(parts))), human(want),
                 "" if not left else " - %d part(s) short" % len(left)))
        for e in errs[:3]:
            print("        %s" % e)
        if not left:
            break
        if got <= 0 and attempt >= 3:
            return False, sum(part_have(i) for i in range(parts))
        time.sleep(min(5 * attempt, 30))
    drop_overlong()
    if short():
        return False, sum(part_have(i) for i in range(parts))

    print("      joining %d parts..." % parts, flush=True)
    with open(dest, "wb") as out:
        for i in range(parts):
            with open(part_path(i), "rb") as fh:
                while True:
                    b = fh.read(8 * 1024 * 1024)
                    if not b:
                        break
                    out.write(b)
    now = os.path.getsize(dest)
    if now != want:
        print("      ! joined to %s, expected %s - parts kept"
              % (human(now), human(want)))
        return False, now
    for i in range(parts):
        try:
            os.remove(part_path(i))
        except OSError:
            pass
    return True, now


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
            # Longer than the source: either a duplicated resume or a file
            # the laptop has since rewritten smaller. A node is a mirror, so
            # both answers are the same - start it again. Leaving it alone
            # was worse: the size could never match, so every later run
            # reported the same one outstanding file forever.
            print("      %s is longer here (%s) than the laptop's (%s)"
                  " - fetching it again from scratch"
                  % (rel, human(have), human(want)))
            try:
                os.remove(dest)
            except OSError as e:
                print("      ! could not remove it: %s" % e)
                return False, have
            have = 0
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
    ap.add_argument("--from", dest="src", default="auto",
                    help="laptop URL, or 'auto' to read it from the registry")
    ap.add_argument("--token", required=True)
    ap.add_argument("--base", default="/workspace/proj/users/mokshda_tbi/urbanly")
    ap.add_argument("--only", default="", help="comma list: weights,elevation,geo")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--skip", default="",
                    help="comma list of substrings; matching files are left")
    ap.add_argument("--parts", type=int, default=1,
                    help="concurrent byte ranges for files over 2 GB")
    a = ap.parse_args()

    only = {x.strip() for x in a.only.split(",") if x.strip()}
    src = resolve_source(a.src)
    if not src:
        print("no source address available yet - try again shortly")
        return 2
    if src != a.src:
        print("laptop is at %s (from the registry)" % src)
    a.src = src
    try:
        m = manifest(a.src, a.token)
    except Exception as e:
        print("could not read the manifest from %s: %s" % (a.src, e))
        print("is the laptop's data server up, and is the token right?")
        return 2

    skips = [x.strip() for x in a.skip.split(",") if x.strip()]
    files = [f for f in m["files"]
             if (not only or f["path"].split("/")[0] in only)
             and not any(k in f["path"] for k in skips)]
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
        if a.parts > 1 and want >= PART_THRESHOLD:
            ok, now = fetch_ranged(a.src, a.token, rel, dest, want, a.parts)
        else:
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
