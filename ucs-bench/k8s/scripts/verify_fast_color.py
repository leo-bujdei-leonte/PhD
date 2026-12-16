#!/usr/bin/env python3
"""Check fast_color against upstream directme.perception.color_attributes, bit for bit, and time it.

    PYTHONPATH=<UCS-Bench>:<this dir> python verify_fast_color.py <frame.jpg> [...]

Calls the two functions the way UnifiedPerceptionBackend.process_chunk does (histogram with
bins=12, then dominant colour, same image and mask objects), plus each one alone, on many masks
per frame: ellipses and boxes of every size (some clipped by the frame edge), unions of them,
scattered colour-threshold and noise masks, and edge cases (empty, full, single pixel, one row,
one column). Also synthetic images built to hit hue ties (r == g, g == b, ...), pure primaries,
greys, near-black and near-white. Histograms are compared by float.hex() of every entry.
"""

import sys
import time

import numpy as np
from PIL import Image

import fast_color as fc
from directme.perception import color_attributes as ca

rng = np.random.default_rng(0)


def masks_for(h, w, n):
    yy, xx = np.mgrid[0:h, 0:w]
    out = [np.zeros((h, w), bool), np.ones((h, w), bool)]
    for y, x in [(0, 0), (h - 1, w - 1), (0, w - 1), (h // 2, w // 2)]:
        m = np.zeros((h, w), bool)
        m[y, x] = True
        out.append(m)
    m = np.zeros((h, w), bool)
    m[h // 3, :] = True
    out.append(m)
    m = np.zeros((h, w), bool)
    m[:, w // 3] = True
    out.append(m)

    def ellipse():
        cy, cx = rng.uniform(-0.1, 1.1) * h, rng.uniform(-0.1, 1.1) * w
        ay, ax = rng.uniform(1, 0.6 * h), rng.uniform(1, 0.6 * w)
        return ((yy - cy) / ay) ** 2 + ((xx - cx) / ax) ** 2 <= 1

    def box():
        y0, x0 = rng.integers(0, h), rng.integers(0, w)
        m = np.zeros((h, w), bool)
        m[y0 : y0 + rng.integers(1, h), x0 : x0 + rng.integers(1, w)] = True
        return m

    while len(out) < n:
        k = rng.integers(5)
        if k == 0:
            out.append(ellipse())
        elif k == 1:
            out.append(box())
        elif k == 2:
            out.append(ellipse() | ellipse() | box())
        elif k == 3:
            out.append(rng.random((h, w)) < rng.choice([1e-4, 1e-2, 0.2, 0.7]))
        else:
            out.append(ellipse() & (rng.random((h, w)) < 0.9))
    return out


def synthetic(h=240, w=320):
    imgs = []
    v = rng.integers(0, 256, (h, w), dtype=np.uint8)
    for perm in [(0, 0, 1), (0, 1, 1), (1, 0, 1), (0, 0, 0)]:  # channel ties
        base = rng.integers(0, 256, (h, w, 2), dtype=np.uint8)
        imgs.append(np.ascontiguousarray(base[:, :, list(perm)]))
    imgs.append(np.repeat(v[:, :, None], 3, axis=2))  # greys
    imgs.append(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))  # noise
    imgs.append(rng.integers(0, 30, (h, w, 3), dtype=np.uint8))  # near black
    imgs.append(rng.integers(225, 256, (h, w, 3), dtype=np.uint8))  # near white
    prim = np.zeros((h, w, 3), np.uint8)
    for i, c in enumerate(
        [
            (255, 0, 0),
            (0, 255, 0),
            (0, 0, 255),
            (255, 255, 0),
            (255, 0, 255),
            (0, 255, 255),
            (255, 0, 1),
            (1, 0, 255),
            (128, 128, 127),
        ]
    ):
        prim[:, i * w // 9 : (i + 1) * w // 9] = c
    imgs.append(prim)
    return imgs


def key(x):
    return [v.hex() for v in x] if isinstance(x, list) else x


def call(f, *a, **k):
    try:
        return key(f(*a, **k))
    except Exception as e:  # noqa: BLE001
        return ("raised", type(e).__name__)


def check(img, masks, label):
    bad = 0
    for i, m in enumerate(masks):
        pairs = [
            (
                (
                    call(ca.hsv_histogram_from_image_mask, img, m, bins=12),
                    call(ca.dominant_hsv_color, img, m),
                ),
                (
                    call(fc.hsv_histogram_from_image_mask, img, m, bins=12),
                    call(fc.dominant_hsv_color, img, m),
                ),
            ),
            (call(ca.dominant_hsv_color, img, m), call(fc.dominant_hsv_color, img, m)),
            (
                call(
                    ca.hsv_histogram_from_image_mask,
                    img,
                    m,
                    bins=36,
                    saturation_min=0.3,
                ),
                call(
                    fc.hsv_histogram_from_image_mask,
                    img,
                    m,
                    bins=36,
                    saturation_min=0.3,
                ),
            ),
        ]
        for up, fast in pairs:
            if up != fast:
                bad += 1
                print(
                    f"MISMATCH {label} mask {i} (area {int(m.sum())}): {up!r} vs {fast!r}"
                )
    return bad


def main(paths):
    n_cases = bad = 0
    colours = set()
    for p in paths:
        img = np.asarray(Image.open(p).convert("RGB"))
        ms = masks_for(*img.shape[:2], 120)
        bad += check(img, ms, p)
        n_cases += len(ms)
        colours |= {ca.dominant_hsv_color(img, m) for m in ms}
    for j, img in enumerate(synthetic()):
        ms = masks_for(*img.shape[:2], 60)
        bad += check(img, ms, f"synthetic {j}")
        n_cases += len(ms)
        colours |= {ca.dominant_hsv_color(img, m) for m in ms}
    img = np.asarray(Image.open(paths[0]).convert("RGB"))
    bad += check(img, [np.ones((10, 10), bool)], "shape mismatch")
    print(
        f"{n_cases} image/mask cases x 3 call patterns, colours seen: {sorted(colours)}"
    )
    print("IDENTICAL" if bad == 0 else f"{bad} MISMATCHES")

    # Timing on SAM2-like masks: single blobs covering 0.5-25% of a real frame.
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    blobs = []
    for frac in np.geomspace(0.005, 0.25, 40):
        a = np.sqrt(frac * h * w / np.pi)
        cy, cx = rng.uniform(0.2, 0.8) * h, rng.uniform(0.2, 0.8) * w
        blobs.append(
            ((yy - cy) / a) ** 2 + ((xx - cx) / (a * rng.uniform(0.6, 1.6))) ** 2 <= 1
        )
    for name, mod in (("upstream", ca), ("fast", fc)):
        t = time.perf_counter()
        for _ in range(3):
            for m in blobs:
                mod.hsv_histogram_from_image_mask(img, m, bins=12)
                mod.dominant_hsv_color(img, m)
        print(
            f"{name}: {1e3 * (time.perf_counter() - t) / (3 * len(blobs)):.2f} ms per detection"
        )
    return bad


if __name__ == "__main__":
    sys.exit(1 if main(sys.argv[1:]) else 0)
