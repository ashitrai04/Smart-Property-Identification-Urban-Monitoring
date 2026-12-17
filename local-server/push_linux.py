"""Send weights and imagery to a Linux serving node, resumably.

    python push_linux.py --host user@addr status          what differs
    python push_linux.py --host user@addr push --what all send it
    python push_linux.py --host user@addr verify          hash both sides

Why this is not sync_geo.py. That script talks to the other Windows laptop:
it runs `cmd /c` on the far side and makes directories with PowerShell, so it
cannot target a Linux box. It also copies with plain scp, which has no resume
- and the Ongole drone survey is a single 45.9 GB file. Over a home uplink
that is hours, and scp restarts from zero every time the link blinks, so the
transfer can never finish on a connection that drops even once an hour.

So this one appends. It asks the far side how many bytes it already holds,
seeks to that offset locally, and pipes the rest into `cat >>`. If the link
drops at 44 GB the next run sends the last 1.9 GB. `cat >>` writes
sequentially, so the remote size is exactly the number of bytes that arrived
and is always a safe place to resume from.

rsync would do all this, and is the right answer where it exists. It is not
installed in Git Bash on this laptop and the far side is not ours to add
packages to blindly, so this uses what ssh already guarantees: a shell, dd
and cat.

Nothing is ever deleted, and a remote file LARGER than the local one is
reported and skipped rather than truncated - that is either a different file
or a newer one, and neither is ours to throw away.
"""
import argparse
import hashlib
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

# What each payload is, locally and on the far side. The remote root is a
# default: --remote-geo and --remote-weights override it.
PAYLOADS = {
    "weights": (os.path.join(REPO, "gpu-server", "weights"),
                "/workspace/urbanly/weights"),
    "geo": (os.environ.get("GEO_DATA_DIR", r"D:\GEO_SERVE"),
            "/workspace/urbanly/GEO_SERVE"),
}

# Never sent, and why. Matched as a prefix of the relative path, with forward
# slashes. Kept in step with sync_geo.py's list deliberately: a file that is
# wrong to copy between the two laptops is wrong to copy to a third machine.
SKIP = {
    "ongole_2026_sat.tif":
        "superseded: the pre-alignment 2026 scene. The aligned one is "
        "ongole_2026_sat_aligned.tif, and change maps built on this one "
        "come out shifted.",
    "ongole_2026_sat.tif.aux.xml": "sidecar of the superseded scene",
    "GEO_SERVE/": "a stale duplicate of the folder above it on this laptop",
    "hisup_ongole.prev": "the previous checkpoint, kept locally as a rollback",
}

# Directory names never walked into.
PRUNE = {"__pycache__", ".git", ".venv", "node_modules"}


def skipped(rel):
    for pre, why in SKIP.items():
        if rel == pre or rel.startswith(pre):
            return why
    return None


def ssh_base(host, key, port):
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30",
           "-o", "ServerAliveCountMax=6"]
    if key:
        cmd += ["-i", key]
    if port:
        cmd += ["-p", str(port)]
    return cmd + [host]


def ssh_run(host, key, port, script, timeout=600):
    """Run one /bin/sh script on the far side, return stdout."""
    r = subprocess.run(ssh_base(host, key, port) + [script],
                       capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError("ssh failed (%d): %s"
                           % (r.returncode, (r.stderr or "").strip()[:400]))
    return r.stdout


def local_tree(root):
    """{relative path with forward slashes: size}."""
    out = {}
    if not os.path.isdir(root):
        return out
    for dp, dn, fn in os.walk(root):
        dn[:] = [d for d in dn if d not in PRUNE]
        for f in fn:
            p = os.path.join(dp, f)
            try:
                out[os.path.relpath(p, root).replace("\\", "/")] = os.path.getsize(p)
            except OSError:
                pass
    return out


def remote_tree(host, key, port, root):
    """Same shape as local_tree, read in one ssh call.

    `find -printf` is GNU find; BusyBox does not have it, so fall back to a
    `wc -c` loop rather than silently reporting an empty far side - which
    would offer to re-send all 62 GB.
    """
    q = shell_quote(root)
    script = (
        'if [ ! -d %s ]; then echo "__NODIR__"; exit 0; fi; '
        'cd %s || exit 1; '
        'if find . -maxdepth 0 -printf "" 2>/dev/null; then '
        '  find . -type f -printf "%%s %%P\\n"; '
        'else '
        '  find . -type f | while IFS= read -r f; do '
        '    printf "%%s %%s\\n" "$(wc -c < "$f")" "${f#./}"; done; '
        'fi' % (q, q))
    out = ssh_run(host, key, port, script)
    if out.strip() == "__NODIR__":
        return {}
    tree = {}
    for line in out.splitlines():
        line = line.rstrip("\r")
        if not line:
            continue
        size, _, rel = line.partition(" ")
        try:
            tree[rel] = int(size)
        except ValueError:
            continue
    return tree


def shell_quote(s):
    """Single-quote for /bin/sh. The far side is POSIX, whatever we are."""
    return "'" + str(s).replace("'", "'\\''") + "'"


def human(n):
    for u in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or u == "TB":
            return "%.1f %s" % (n, u) if u != "B" else "%d B" % n
        n /= 1024.0
    return str(n)


def plan(local, remote):
    """(to_send, done, conflicts, skips) comparing the two trees by size."""
    to_send, done, conflicts, skips = [], [], [], []
    for rel, lsize in sorted(local.items()):
        why = skipped(rel)
        if why:
            skips.append((rel, why))
            continue
        rsize = remote.get(rel)
        if rsize is None:
            to_send.append((rel, lsize, 0))
        elif rsize < lsize:
            to_send.append((rel, lsize, rsize))
        elif rsize == lsize:
            done.append(rel)
        else:
            conflicts.append((rel, lsize, rsize))
    return to_send, done, conflicts, skips


def send_one(host, key, port, lpath, rpath, lsize, have, bs=4 * 1024 * 1024):
    """Append the missing tail of one file. Returns bytes sent.

    dd seeks with iflag=skip_bytes so the offset is exact rather than rounded
    to a block, which matters because `have` is whatever arrived last time and
    owes nothing to our block size.
    """
    rdir = os.path.dirname(rpath) or "/"
    ssh_run(host, key, port, "mkdir -p %s" % shell_quote(rdir), timeout=120)
    todo = lsize - have
    if todo <= 0:
        # A zero-byte file still has to exist over there. Returning early
        # without creating it left it missing, so every later run planned to
        # send it again and never did - a file that could never arrive.
        ssh_run(host, key, port,
                "[ -e %s ] || : > %s" % (shell_quote(rpath), shell_quote(rpath)),
                timeout=120)
        return 0
    dd = ["dd", "if=" + lpath, "bs=%d" % bs, "status=none"]
    if have:
        dd += ["iflag=skip_bytes", "skip=%d" % have]
    remote_cmd = "cat >> %s" % shell_quote(rpath)
    src = subprocess.Popen(dd, stdout=subprocess.PIPE)
    try:
        dst = subprocess.run(ssh_base(host, key, port) + [remote_cmd],
                             stdin=src.stdout, capture_output=True, text=True)
    finally:
        if src.stdout:
            src.stdout.close()
        src.wait()
    if src.returncode != 0:
        raise RuntimeError("dd failed on the local side (rc=%d)" % src.returncode)
    if dst.returncode != 0:
        raise RuntimeError("ssh failed (%d): %s"
                           % (dst.returncode, (dst.stderr or "").strip()[:400]))
    return todo


def sha256_local(path, bs=4 * 1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(bs)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["status", "push", "verify"])
    ap.add_argument("--host", required=True, help="user@address")
    ap.add_argument("--key", default=os.environ.get("URBANLY_SSH_KEY"))
    ap.add_argument("--port", default=os.environ.get("URBANLY_SSH_PORT"))
    ap.add_argument("--what", default="all",
                    choices=["all", "weights", "geo"])
    ap.add_argument("--remote-weights", default=None)
    ap.add_argument("--remote-geo", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--yes", action="store_true")
    a = ap.parse_args()

    names = ["weights", "geo"] if a.what == "all" else [a.what]
    roots = dict(PAYLOADS)
    if a.remote_weights:
        roots["weights"] = (roots["weights"][0], a.remote_weights)
    if a.remote_geo:
        roots["geo"] = (roots["geo"][0], a.remote_geo)

    grand_send = 0
    jobs = []
    for name in names:
        lroot, rroot = roots[name]
        print("\n== %s\n  here:  %s\n  there: %s:%s" % (name, lroot, a.host, rroot))
        if not os.path.isdir(lroot):
            print("  ! no such local directory - skipped")
            continue
        L = local_tree(lroot)
        R = remote_tree(a.host, a.key, a.port, rroot)
        send, done, conflicts, skips = plan(L, R)
        need = sum(s - h for _, s, h in send)
        grand_send += need
        print("  %d files here, %d there | %d already match"
              % (len(L), len(R), len(done)))
        for rel, why in skips:
            print("  skip  %s  (%s)" % (rel, why))
        for rel, ls, rs in conflicts:
            print("  !!    %s  is BIGGER there (%s vs %s) - left alone"
                  % (rel, human(rs), human(ls)))
        if send:
            print("  to send: %d files, %s" % (len(send), human(need)))
            for rel, ls, have in send[:12]:
                tag = "resume @ %s" % human(have) if have else "new"
                print("     %-52s %9s  (%s)" % (rel[:52], human(ls - have), tag))
            if len(send) > 12:
                print("     ... and %d more" % (len(send) - 12))
        else:
            print("  nothing to send")
        jobs.append((name, lroot, rroot, send))

    if a.action == "status":
        print("\nTotal to send: %s" % human(grand_send))
        return 0

    if a.action == "verify":
        bad = 0
        for name, lroot, rroot, _ in jobs:
            L = local_tree(lroot)
            for rel in sorted(L):
                if skipped(rel):
                    continue
                lp = os.path.join(lroot, rel.replace("/", os.sep))
                rp = rroot.rstrip("/") + "/" + rel
                try:
                    out = ssh_run(a.host, a.key, a.port,
                                  "sha256sum %s 2>/dev/null | cut -d' ' -f1"
                                  % shell_quote(rp), timeout=3600).strip()
                except Exception as e:
                    print("  ?? %s  (%s)" % (rel, e))
                    bad += 1
                    continue
                mine = sha256_local(lp)
                ok = (out == mine)
                print("  %s %s" % ("ok  " if ok else "BAD ", rel))
                if not ok:
                    bad += 1
        print("\n%s" % ("all files match" if not bad else "%d MISMATCHED" % bad))
        return 1 if bad else 0

    if not grand_send:
        print("\nNothing to do.")
        return 0
    if a.dry_run:
        print("\n--dry-run: stopping before any transfer.")
        return 0
    if not a.yes:
        print("\nAbout to send %s to %s." % (human(grand_send), a.host))
        try:
            if input("Type yes to go ahead: ").strip().lower() != "yes":
                print("Stopped.")
                return 1
        except EOFError:
            print("Stopped: no console to confirm on. Re-run with --yes.")
            return 1

    sent = 0
    for name, lroot, rroot, send in jobs:
        for i, (rel, lsize, have) in enumerate(send, 1):
            lp = os.path.join(lroot, rel.replace("/", os.sep))
            rp = rroot.rstrip("/") + "/" + rel
            print("\n[%s %d/%d] %s  (%s%s)"
                  % (name, i, len(send), rel, human(lsize - have),
                     ", resuming from %s" % human(have) if have else ""),
                  flush=True)
            try:
                sent += send_one(a.host, a.key, a.port, lp, rp, lsize, have)
            except Exception as e:
                print("  ! %s" % e)
                print("  the bytes that did arrive are kept; re-run to resume.")
                return 1
            # Size is the contract: cat >> wrote what it received, so a short
            # file here means the link dropped and the next run resumes.
            try:
                got = int(ssh_run(a.host, a.key, a.port,
                                  "wc -c < %s" % shell_quote(rp),
                                  timeout=300).strip() or 0)
            except Exception:
                got = -1
            if got != lsize:
                print("  ! short: %s there vs %s here - re-run to resume."
                      % (human(got), human(lsize)))
                return 1
            print("  done (%s)" % human(lsize))
    print("\nSent %s." % human(sent))
    return 0


if __name__ == "__main__":
    sys.exit(main())
