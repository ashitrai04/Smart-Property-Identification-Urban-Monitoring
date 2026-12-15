"""Device-level settings that make every model faster without changing what
it predicts.

These are deliberately kept in one file rather than sprinkled through the
model modules. There are six networks on this server and they are loaded
lazily from eight different call sites; a setting applied in whichever module
happened to load first would be a setting that silently depends on the order
jobs arrive in.

What is set here, and why each is safe:

  cudnn.benchmark
      cuDNN picks a convolution algorithm per input shape. With benchmark off
      it uses a heuristic; with it on it times the candidates once per shape
      and then reuses the winner. Every model on this server runs a fixed
      tile - 512 px for land cover and roads, 512 or 384 for HiSup - so the
      autotune is paid once per process and amortised over hundreds of tiles.
      It selects a different algorithm, not different arithmetic: results can
      differ in the last bits of the mantissa, the same way two BLAS
      libraries do, and nothing downstream of here is within a mantissa bit
      of a decision.

      The cost is real but bounded: the FIRST tile of a new shape is slower
      while cuDNN times the candidates. That is why it is wrong for a server
      handling arbitrary user image sizes and right for this one, which tiles
      everything to a constant before it reaches a network.

  TF32 matmuls
      Ampere - and the RTX 3050 in both serving laptops is Ampere - can run
      fp32 matmuls through the tensor cores at roughly 8x the throughput by
      rounding the inputs to 10 mantissa bits and accumulating in full fp32.
      cuDNN already does this for convolutions by default; torch has had the
      matmul path off by default since 1.12. The models that still run in
      true fp32 here (HiSup) are the ones with the most to gain.

  float32_matmul_precision("high")
      The same thing through the newer API, which also covers paths that do
      not consult the allow_tf32 flags.

Everything here is a no-op on CPU and can be switched off from the
environment, one flag per setting, so a machine that ever shows a difference
can be put back to the old behaviour without a code change:

    SP_PERF=0               turn all of it off
    SP_CUDNN_BENCHMARK=0    leave cuDNN on its heuristic
    SP_TF32=0               keep fp32 matmuls in true fp32

`describe()` is reported by /api/health, so what a given host actually has
switched on is visible without reading its console.
"""
import os

import torch

_STATE = {"tuned": False}


def _on(name, default="1"):
    return os.environ.get(name, default) == "1"


def tune():
    """Apply the settings. Idempotent, and safe to call from anywhere."""
    if _STATE["tuned"]:
        return _STATE
    _STATE["tuned"] = True
    _STATE["cuda"] = torch.cuda.is_available()
    if not (_STATE["cuda"] and _on("SP_PERF")):
        _STATE.update(cudnn_benchmark=False, tf32=False, reason="disabled")
        return _STATE

    bench = _on("SP_CUDNN_BENCHMARK")
    tf32 = _on("SP_TF32")
    torch.backends.cudnn.benchmark = bench
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    if tf32:
        # Covers the paths that do not read allow_tf32 (torch >= 2.0).
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:                                    # noqa: BLE001
            pass
    _STATE.update(cudnn_benchmark=bench, tf32=tf32, reason="on")
    print("[perf] cudnn.benchmark=%s tf32=%s" % (bench, tf32), flush=True)
    return _STATE


def describe():
    """What is actually in force, for /api/health."""
    if not _STATE["tuned"]:
        return {"tuned": False}
    return {k: v for k, v in _STATE.items() if k != "tuned"} | {"tuned": True}
