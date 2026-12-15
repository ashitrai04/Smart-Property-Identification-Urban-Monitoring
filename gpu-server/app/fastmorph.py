"""Drop-in replacements for the SciPy/scikit-image shapes this server spends
its CPU time in. Every function here returns a BIT-IDENTICAL result to the
call it replaces - that is the whole point of the module, and
`tests/test_fastmorph.py` asserts it against adversarial inputs rather than
just typical ones.

Why this exists. Profiling a HiSup tile showed the GPU forward is not what a
building run spends its time on; the per-tile post-processing is. Two shapes
account for most of it, and both appear in four or five places each:

1. "Keep / renumber the components that are big enough."

       out = np.zeros_like(lab)
       for r in regionprops(lab):
           if r.area >= min_px:
               out[lab == r.label] = j

   `lab == r.label` reads every pixel of the tile, once per region. A dense
   ward at 30 cm gives a few hundred regions in a 512 px tile, so this is
   tens of millions of comparisons to compute a relabelling that one lookup
   table does in a single pass. np.bincount gives the areas, and indexing a
   remap array by the label image applies the decision everywhere at once.

   The numbering is preserved exactly: regionprops walks labels in ascending
   order and skips 0, and its `area` is precisely the pixel count, so
   numbering the surviving labels in ascending order reproduces the loop's
   counter value for value.

2. SciPy binary morphology on a 512 px tile.

   `ndi.binary_opening` and `ndi.binary_fill_holes` are 12x to 45x slower
   than the OpenCV equivalents here, measured on this server's tile size.
   OpenCV is already a dependency and is already used for morphology
   elsewhere in this codebase.

   The one place the two libraries can disagree is the frame. SciPy erodes
   with border_value=0, so a blob touching the edge loses its edge row;
   OpenCV only does that if it is told to, hence the explicit
   BORDER_CONSTANT/0 on every call. `fill_holes` matches SciPy's default
   structure, which is 4-connected for the background flood - that is what
   `flags=4` is doing, and switching it to 8 would silently fill fewer
   holes.

Nothing here changes a threshold, a connectivity or a decision rule. If a
function in this module ever returns something different from the call it
replaces, that is a bug in this module, not a tuning choice.
"""
import cv2
import numpy as np

_K3 = np.ones((3, 3), np.uint8)


def _u8(b):
    """A 0/1 uint8 view of a boolean array, without copying when possible."""
    if b.dtype == np.uint8:
        return b
    if b.dtype == bool:
        return b.view(np.uint8)
    return b.astype(np.uint8)


# ── component filtering ──────────────────────────────────────────
def relabel_large(lab, min_px):
    """Renumber the components of `lab` with >= min_px pixels, 1..n.

    Replaces:
        out = np.zeros(lab.shape, np.int32)
        j = 0
        for r in regionprops(lab):
            if r.area >= min_px:
                j += 1
                out[lab == r.label] = j
    """
    lab = np.ascontiguousarray(lab)
    cnt = np.bincount(lab.ravel())
    keep = np.flatnonzero(cnt >= min_px)
    keep = keep[keep != 0]
    remap = np.zeros(cnt.size, np.int32)
    remap[keep] = np.arange(1, keep.size + 1, dtype=np.int32)
    return remap[lab]


def keep_large(lab, min_px, dtype=None):
    """Binary mask of the components of `lab` with >= min_px pixels.

    Replaces:
        out = np.zeros_like(binary)
        for p in regionprops(lab):
            if p.area >= min_px:
                out[lab == p.label] = 1
    """
    lab = np.ascontiguousarray(lab)
    cnt = np.bincount(lab.ravel())
    keep = np.zeros(cnt.size, bool)
    keep[1:] = cnt[1:] >= min_px
    out = keep[lab]
    return out if dtype is None else out.astype(dtype)


def label_sizes(lab, k=None):
    """Pixel count per label, index 0 = background.

    Replaces `ndi.sum(np.ones(lab.shape, np.uint8), lab, range(1, k + 1))`,
    which allocates a full array of ones and walks the labels one at a time.
    The returned array is offset by one from that call: `[0]` is the
    background, so a caller wanting label i reads `sizes[i]`.
    """
    n = (int(lab.max()) if k is None else int(k)) + 1
    return np.bincount(np.ascontiguousarray(lab).ravel(), minlength=n)


# ── binary morphology ────────────────────────────────────────────
def binary_opening3(b):
    """ndi.binary_opening(b, np.ones((3, 3))) — erode then dilate, zero frame."""
    u = _u8(b)
    e = cv2.erode(u, _K3, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    d = cv2.dilate(e, _K3, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return d.astype(bool)


def fill_holes(b):
    """ndi.binary_fill_holes(b) with SciPy's default 4-connected structure.

    Flood the background inward from a one-pixel frame of guaranteed
    background; whatever the flood cannot reach is a hole.
    """
    u = _u8(b)
    pad = cv2.copyMakeBorder(u, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    ffm = np.zeros((pad.shape[0] + 2, pad.shape[1] + 2), np.uint8)
    cv2.floodFill(pad, ffm, (0, 0), 1, flags=4)
    holes = pad[1:-1, 1:-1] == 0
    return (b.astype(bool) if b.dtype != bool else b) | holes


def binary_dilation(b, structure):
    """ndi.binary_dilation(b, structure=structure) for a symmetric structure.

    SciPy reflects the structuring element for dilation; every element used
    in this codebase (`disk`, a box of ones) is symmetric, so the reflection
    is the identity and OpenCV's kernel is the same element.
    """
    k = _u8(np.asarray(structure))
    return cv2.dilate(_u8(b), k, borderType=cv2.BORDER_CONSTANT,
                      borderValue=0).astype(bool)


def binary_erosion(b, structure):
    """ndi.binary_erosion(b, structure=structure), zero outside the frame."""
    k = _u8(np.asarray(structure))
    return cv2.erode(_u8(b), k, borderType=cv2.BORDER_CONSTANT,
                     borderValue=0).astype(bool)


def binary_closing(b, structure):
    """ndi.binary_closing(b, structure=structure).

    Written as an explicit dilate-then-erode rather than MORPH_CLOSE so that
    the border value of each half is stated: SciPy uses 0 for both, and
    morphologyEx does not let the two be set independently.
    """
    return binary_erosion(binary_dilation(b, structure), structure)


def binary_closing_iter(b, iterations):
    """ndi.binary_closing(b, iterations=n) with SciPy's default structure.

    The default is the 4-connected cross, and `iterations` repeats the
    element rather than enlarging it, so this repeats the pair the same way.
    """
    cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)
    out = _u8(b)
    for _ in range(max(1, int(iterations))):
        out = _u8(cv2.dilate(out, cross, borderType=cv2.BORDER_CONSTANT, borderValue=0))
    for _ in range(max(1, int(iterations))):
        out = _u8(cv2.erode(out, cross, borderType=cv2.BORDER_CONSTANT, borderValue=0))
    return out.astype(bool)
