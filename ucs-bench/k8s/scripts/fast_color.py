"""Faster drop-ins for directme.perception.color_attributes.hsv_histogram_from_image_mask and
dominant_hsv_color that return bit-identical results.

UnifiedPerceptionBackend.process_chunk (adapters/composed.py) calls both, back to back, for every
detection, with the same full-frame image and SAM2 mask. Each upstream function extracts the
masked pixels from the whole frame and takes np.max / np.min over axis 1 of an (N, 3) float32
array, a slow reduction in numpy; dominant_hsv_color then repeats both reductions on the
chromatic subset. In the authors' Objects365 setting these two functions took 29% of graph-build
time (profile of video 6b70f1de, 1,434 frames).

What changes, and why the output cannot:
  - pixels come from the mask's bounding box: boolean indexing returns the True positions in
    row-major order, and every True position lies inside the box, so arr[box][m[box]] is the
    same array, in the same order, as arr[m];
  - np.max/np.min(pixels, axis=1) become np.maximum/np.minimum of the three columns: the max or
    min of three floats is exact whatever the order (NaN propagates in both);
  - the masked pixels, max, min, delta and saturation are computed once and shared by the two
    calls (single-use cache, keyed by the identity of the image and mask objects); dominant's
    max/delta over the chromatic subset are the shared arrays indexed by the chromatic mask,
    the same values the upstream reductions produce;
  - every other expression is copied verbatim, so dtypes, and the summation order behind every
    mean/sum/median, are unchanged.
Inputs the upstream functions would reject (wrong ndim or shape) go to the upstream functions.
Verified bit-identical against upstream on real frames: see verify_fast_color.py.
"""

from __future__ import annotations

import numpy as np

from directme.perception import color_attributes as _ca

_orig_hist = _ca.hsv_histogram_from_image_mask
_orig_dominant = _ca.dominant_hsv_color
_last: list = [
    None
]  # (image object, mask object, shared arrays), consumed by the next hit


def _shared(image_rgb, mask):
    hit = _last[0]
    _last[0] = None
    if hit is not None and hit[0] is image_rgb and hit[1] is mask:
        return hit[2]
    arr = np.asarray(image_rgb)
    m = np.asarray(mask, dtype=bool)
    if arr.ndim != 3 or arr.shape[2] != 3 or m.shape != arr.shape[:2]:
        return None
    rows = np.flatnonzero(m.any(axis=1))
    if rows.size:
        cols = np.flatnonzero(m.any(axis=0))
        box = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))
        pixels = arr[box][m[box]].astype(np.float32) / 255.0
    else:
        pixels = arr[m].astype(np.float32) / 255.0
    if pixels.size == 0:
        out = (pixels, None, None, None, None)
    else:
        maxc = np.maximum(np.maximum(pixels[:, 0], pixels[:, 1]), pixels[:, 2])
        minc = np.minimum(np.minimum(pixels[:, 0], pixels[:, 1]), pixels[:, 2])
        delta = maxc - minc
        s = np.where(maxc > 0, delta / np.maximum(maxc, 1e-8), 0.0)
        out = (pixels, maxc, minc, delta, s)
    _last[0] = (image_rgb, mask, out)
    return out


def hsv_histogram_from_image_mask(
    image_rgb, mask, bins=12, saturation_min=0.15, value_min=0.10
):
    sh = _shared(image_rgb, mask)
    if sh is None:
        return _orig_hist(image_rgb, mask, bins, saturation_min, value_min)
    pixels, maxc, _minc, delta, s = sh
    if pixels.size == 0:
        return [1.0 / bins] * bins

    r, g, b = pixels[:, 0], pixels[:, 1], pixels[:, 2]
    v = maxc
    nonzero = delta > 1e-8
    rc = np.where(nonzero, (maxc - r) / np.maximum(delta, 1e-8), 0.0)
    gc = np.where(nonzero, (maxc - g) / np.maximum(delta, 1e-8), 0.0)
    bc = np.where(nonzero, (maxc - b) / np.maximum(delta, 1e-8), 0.0)
    h_red = bc - gc
    h_grn = 2.0 + rc - bc
    h_blu = 4.0 + gc - rc
    h = np.where(maxc == r, h_red, np.where(maxc == g, h_grn, h_blu))
    h = (h / 6.0) % 1.0

    keep = (s >= saturation_min) & (v >= value_min)
    if not keep.any():
        return [1.0 / bins] * bins
    h = h[keep]

    indices = np.minimum((h * bins).astype(int), bins - 1)
    counts = np.bincount(indices, minlength=bins).astype(np.float32)
    total = counts.sum()
    if total <= 0:
        return [1.0 / bins] * bins
    return (counts / total).tolist()


def dominant_hsv_color(image_rgb, mask, bins=36, saturation_min=0.18, value_min=0.15):
    sh = _shared(image_rgb, mask)
    if sh is None:
        return _orig_dominant(image_rgb, mask, bins, saturation_min, value_min)
    pixels, maxc, _minc, delta, s = sh
    if pixels.size == 0:
        return "unknown"

    v = maxc
    chromatic_mask = (s >= saturation_min) & (v >= value_min)
    chromatic_ratio = float(chromatic_mask.mean())
    if chromatic_ratio < 0.20:
        avg_v = float(v.mean())
        if avg_v < 0.20:
            return "black"
        if avg_v > 0.80:
            return "white"
        return "gray"

    chromatic_pixels = pixels[chromatic_mask]
    r, g, b = chromatic_pixels[:, 0], chromatic_pixels[:, 1], chromatic_pixels[:, 2]
    maxc_c = maxc[chromatic_mask]
    delta_c = delta[chromatic_mask]
    rc = (maxc_c - r) / np.maximum(delta_c, 1e-8)
    gc = (maxc_c - g) / np.maximum(delta_c, 1e-8)
    bc = (maxc_c - b) / np.maximum(delta_c, 1e-8)
    h_red = bc - gc
    h_grn = 2.0 + rc - bc
    h_blu = 4.0 + gc - rc
    h = np.where(maxc_c == r, h_red, np.where(maxc_c == g, h_grn, h_blu))
    h = (h / 6.0) % 1.0
    mean_h = float(np.median(h))

    for name, (lo, hi) in _ca._HUE_BINS.items():
        if lo > hi:
            if mean_h >= lo or mean_h < hi:
                return name
        else:
            if lo <= mean_h < hi:
                return name
    return "unknown"
