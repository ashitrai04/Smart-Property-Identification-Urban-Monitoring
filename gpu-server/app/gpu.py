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
    i = torch.cuda.current_device()
    free, total = torch.cuda.mem_get_info(i)
    return {"device": f"cuda:{i}", "name": torch.cuda.get_device_name(i),
            "free_gb": round(free / 2**30, 2), "total_gb": round(total / 2**30, 2)}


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
