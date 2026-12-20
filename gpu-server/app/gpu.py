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
    # Under CUDA_VISIBLE_DEVICES torch renumbers the one visible card to 0,
    # so its own index is always right; the PHYSICAL number is kept
    # separately, because "cuda:0" in two different processes on this box can
    # mean two different cards and a log that says only "cuda:0" is useless.
    want = os.environ.get("SEG_DEVICE", "")
    i = torch.cuda.current_device()
    if want.startswith("cuda:"):
        try:
            i = int(want.split(":", 1)[1])
        except ValueError:
            pass
    free, total = torch.cuda.mem_get_info(i)
    phys = os.environ.get("URBANLY_PHYSICAL_GPU")
    out = {"device": f"cuda:{i}", "name": torch.cuda.get_device_name(i),
           "free_gb": round(free / 2**30, 2), "total_gb": round(total / 2**30, 2)}
    if phys is not None:
        out["physical"] = f"cuda:{phys}"
    return out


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


def _smi_free():
    """(index, free_MiB) per card, read WITHOUT touching torch.

    It has to be nvidia-smi and not torch: asking torch how much memory a
    card has initialises CUDA, and once CUDA is initialised
    CUDA_VISIBLE_DEVICES is fixed for the life of the process. The whole
    point of this module is to set that variable before anything else looks
    at a GPU.
    """
    import subprocess
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.free",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20)
        rows = []
        for line in (out.stdout or "").strip().splitlines():
            idx, free = (x.strip() for x in line.split(","))
            rows.append((int(idx), int(free)))
        return rows
    except Exception:                                         # noqa: BLE001
        return []


def autoselect():
    """Make the emptiest card the ONLY card this process can see.

    CUDA_VISIBLE_DEVICES, not SEG_DEVICE. The first attempt set
    SEG_DEVICE="cuda:1" and that was wrong in a way that only showed up
    under load: the modules that read SEG_DEVICE moved to card 1 while
    every hardcoded "cuda" - a default argument in bldgchange_arch, a
    one-line fallback in jobs - stayed on card 0, and the job died with
    "Expected all tensors to be on the same device". It also quietly
    disabled fp16 and TTA, because inference.py tests `DEVICE == "cuda"`
    and "cuda:1" is not equal to "cuda".

    Hiding the other card instead means bare "cuda" IS the chosen card,
    every comparison against the string "cuda" stays true, and code that
    was never told about this still lands in the right place. There is no
    list of call sites to keep up to date, which is the only version of
    this that stays fixed.

    Must run before anything initialises CUDA. An explicit
    CUDA_VISIBLE_DEVICES or SEG_DEVICE always wins.
    """
    import os
    if os.environ.get("CUDA_VISIBLE_DEVICES") or os.environ.get("SEG_DEVICE"):
        return os.environ.get("CUDA_VISIBLE_DEVICES")
    cards = _smi_free()
    if len(cards) < 2:
        return None
    idx, free = max(cards, key=lambda c: c[1])
    os.environ["CUDA_VISIBLE_DEVICES"] = str(idx)
    # Remembered because once the variable is set, torch renumbers the
    # visible card to 0 and can no longer say which physical card it is.
    os.environ.setdefault("URBANLY_PHYSICAL_GPU", str(idx))
    print("[gpu] %d cards: %s" % (len(cards), ", ".join(
        "cuda:%d %.1f GB free" % (i, f / 1024.0) for i, f in cards)), flush=True)
    print("[gpu] using physical cuda:%d (%.1f GB free); the others are hidden "
          "from this process. Set CUDA_VISIBLE_DEVICES to override."
          % (idx, free / 1024.0), flush=True)
    return str(idx)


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
