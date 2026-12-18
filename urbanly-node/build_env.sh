#!/usr/bin/env bash
# Build the node's isolated Python environment.
#
#   bash build_env.sh <proj-dir>
#
# Pinned to requirements.lock.txt, not requirements.txt. The committed
# requirements file asks for numpy 1.26.4, scipy 1.13.1 and scikit-image
# 0.24.0 while the laptop that produced every result so far runs numpy
# 2.3.5, scipy 1.18.0 and scikit-image 0.26.0. It also asks for
# opencv-python-headless where the laptop has opencv-contrib-python of the
# same 4.10.0.84 version - same number, different build, and the headless
# one has no cv2.ximgproc at all. scipy's watershed, scikit-image's
# morphology and OpenCV's resize are all in the detection path, so building
# from requirements.txt gives a node that returns different building counts
# for the same imagery and says nothing about it.
#
# A venv, never the system Python: /workspace/proj/jupyterhub is shared with
# everyone else on this box, and installing these pins into it would change
# numpy underneath their work.
set -u
PROJ="${1:?project dir}"
cd "$PROJ/gpu-server" || exit 1
export PATH="$HOME/.local/bin:$PATH"

command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
UV="$(command -v uv || echo "$HOME/.local/bin/uv")"
PY=.venv/bin/python

echo "== venv"
# Resumable: a half-finished run leaves .venv behind, and plain "uv venv"
# treats that as a fatal error, so the whole build stopped before installing
# anything. Reuse a usable one - every pip step below is idempotent - and
# only rebuild when the directory is there without an interpreter in it.
if [ -x "$PY" ]; then
    echo "  reusing the venv already at $PWD/.venv"
elif [ -e .venv ]; then
    echo "  .venv exists but holds no interpreter - rebuilding it"
    "$UV" venv .venv --python 3.12 --seed --clear || exit 1
else
    "$UV" venv .venv --python 3.12 --seed || exit 1
fi
echo "== torch (cu126 - driver 580 runs CUDA 12.x wheels)"
"$UV" pip install --python "$PY" torch==2.13.0+cu126 torchvision==0.28.0+cu126 \
      --index-url https://download.pytorch.org/whl/cu126 || exit 1
echo "== locked requirements"
# The lock is a pip freeze off a Windows laptop, so a handful of entries are
# wheels that only exist for win_amd64 and make the whole resolve fail on
# Linux ("no wheels with a matching platform tag"). Drop exactly those and
# say which, rather than editing the lock, which has to keep describing the
# machine the results came from. triton-windows is the one that bites: on
# Linux the same role is filled by triton, which torch pulls in itself.
LOCK=.venv/requirements.lock.linux.txt
WINONLY='^(triton-windows|pywin32|pywin32-ctypes|pywinpty|windows-curses|wmi|comtypes|winrt[-a-z0-9]*)=='
grep -nEi "$WINONLY" requirements.lock.txt | sed 's/^/  dropping (Windows-only wheel): /'
grep -vEi "$WINONLY" requirements.lock.txt > "$LOCK" || exit 1
"$UV" pip install --python "$PY" -r "$LOCK" || exit 1
echo "== ultralytics and CLIP (no deps: they would move numpy and pull a GUI opencv)"
"$UV" pip install --python "$PY" --no-deps "ultralytics>=8.4,<8.5" ultralytics-thop \
      "clip @ git+https://github.com/ultralytics/CLIP.git@a13192f8cb767260d7dfd98c843b0716593169e7"

echo "== comparing against the laptop that produced the results"
"$PY" - <<'PY'
want = {"torch": "2.13.0+cu126", "numpy": "2.3.5", "scipy": "1.18.0",
        "skimage": "0.26.0", "cv2": "4.10.0", "rasterio": "1.5.0",
        "transformers": "5.12.1", "shapely": "2.1.2", "timm": "1.0.27"}
import importlib
bad = 0
for mod, exp in want.items():
    try:
        got = getattr(importlib.import_module(mod), "__version__", "?")
    except Exception as e:
        print("  MISSING %-13s (%s)" % (mod, str(e)[:40])); bad += 1; continue
    same = got == exp
    bad += 0 if same else 1
    print("  %s %-13s %-14s%s" % ("OK  " if same else "DIFF", mod, got,
                                  "" if same else " (laptop: %s)" % exp))
import cv2, torch
print("  contrib opencv :", hasattr(cv2, "ximgproc"))
try:
    import triton
    print("  triton         :", triton.__version__, "(laptop: triton-windows 3.9.0.post30)")
except Exception:
    print("  triton         : absent - torch.compile paths would fall back")
print("  cuda available :", torch.cuda.is_available(), "|", torch.cuda.device_count(), "GPU(s)")
print("\n%s" % ("environment matches the laptop" if not bad
                else "%d package(s) DIFFER - results may not match" % bad))
PY
echo "== build_env done"
