"""Shared GPU access.

The A100s on this box are shared with other users, so free memory changes under
us. Interactive requests (the webapp) and batch jobs take this lock per unit of
work — a job holds it for one window at a time — so a user's request waits
seconds behind a 50 GB job, not hours.
"""
import threading

import torch

GPU_LOCK = threading.RLock()


def device_info():
    import os
    if not torch.cuda.is_available() or os.environ.get("SEG_DEVICE", "").startswith("cpu"):
        return {"device": "cpu"}
    # The card the MODELS are on, which is not torch.cuda.current_device().
    # Setting SEG_DEVICE=cuda:1 sends every .to() to card 1, but the process's
    # "current device" stays 0 unless something calls set_device - so this
    # reported card 0's free memory while the work ran on card 1, which is a
    # diagnostic that actively misleads.
    want = os.environ.get("SEG_DEVICE", "")
    i = torch.cuda.current_device()
    if want.startswith("cuda:"):
        try:
            i = int(want.split(":", 1)[1])
        except ValueError:
            pass
    free, total = torch.cuda.mem_get_info(i)
    return {"device": f"cuda:{i}", "name": torch.cuda.get_device_name(i),
            "free_gb": round(free / 2**30, 2), "total_gb": round(total / 2**30, 2)}


def all_devices():
    """Every CUDA card on this box, with how much of it is free right now.

    Reported so the operator can see what the server is competing with. On a
    shared box the answer changes minute to minute, and "the GPU is full" is
    not a useful thing to learn from a failed job.
    """
    import os
    if not torch.cuda.is_available() or os.environ.get("SEG_DEVICE", "").startswith("cpu"):
        return []
    out = []
    for i in range(torch.cuda.device_count()):
        try:
            free, total = torch.cuda.mem_get_info(i)
        except Exception:                                     # noqa: BLE001
            free = total = 0
        out.append({"device": "cuda:%d" % i,
                    "name": torch.cuda.get_device_name(i),
                    "free_gb": round(free / 2**30, 2),
                    "total_gb": round(total / 2**30, 2)})
    return out


def autoselect():
    """Pin this process to whichever card has the most free memory.

    Every model module reads SEG_DEVICE once, at import, and falls back to a
    bare "cuda" - which is cuda:0 and nothing else. This box has two A100s
    shared with other people, so cuda:0 is routinely the FULLER one: measured
    at 1.9 GB free on card 0 against 8.3 GB on card 1, with the server
    queueing onto card 0 regardless and competing for the last two gigabytes
    while a third of the other card sat idle.

    Called before the model modules are imported, so their one read of
    SEG_DEVICE sees the answer. An explicit SEG_DEVICE always wins: pinning a
    process to a card by hand is how you keep two servers off each other.

    This is a choice made ONCE, at startup. Re-picking per job would move
    loaded weights between cards mid-run, which costs more than it saves.
    """
    import os
    if os.environ.get("SEG_DEVICE"):
        return os.environ["SEG_DEVICE"]
    try:
        if not torch.cuda.is_available():
            return None
        cards = all_devices()
        if len(cards) < 2:
            return None
        best = max(cards, key=lambda c: c["free_gb"])
        os.environ["SEG_DEVICE"] = best["device"]
        print("[gpu] %d cards: %s" % (len(cards), ", ".join(
            "%s %.1f/%.1f GB free" % (c["device"], c["free_gb"], c["total_gb"])
            for c in cards)), flush=True)
        print("[gpu] running on %s (the most free); set SEG_DEVICE to override"
              % best["device"], flush=True)
        return best["device"]
    except Exception as e:                                    # noqa: BLE001
        print("[gpu] could not choose a card (%s: %s); using the default"
              % (type(e).__name__, str(e)[:120]), flush=True)
        return None


def is_oom(e):
    return isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()


def release():
    """Give cached blocks back to the driver. Never raises.

    This is called from a `finally`, and an exception here is the worst kind
    there is: a CUDA out-of-memory can leave the context in a state where
    `empty_cache()` itself throws, and that exception then propagates out of
    run_job, out of the worker loop, and kills the worker thread. The symptom
    is not a failed job - it is a server that accepts work for ever and never
    runs any of it, with the queue filling up behind a thread that no longer
    exists. One job dying is a job; the queue dying is the service.
    """
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as e:                                   # noqa: BLE001
        print("[gpu] empty_cache failed after a CUDA fault: %s" % e, flush=True)


def healthy():
    """Is the CUDA context still usable? Never raises.

    After an unrecoverable fault every CUDA call fails, so the honest answer
    for the next job is "this process needs restarting", not a stack trace
    per window.
    """
    try:
        if not torch.cuda.is_available():
            return True            # CPU-only is a working state, not a fault
        torch.cuda.mem_get_info(torch.cuda.current_device())
        return True
    except Exception:                                        # noqa: BLE001
        return False
