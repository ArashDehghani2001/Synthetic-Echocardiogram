"""Build a scored-ready 256x256 pool from the cached native frames. No GPU.

Reads <cache>/native/synthetic_XXXX/*.png (raw, unmasked, 556x400) and writes
<cache>/<variant>/synthetic_XXXX/*.jpg after applying one operator, the sector mask and the
downsample -- the same order the generator used, so results match a freshly generated pool
exactly.

Operators (--op):

    none            mask only
    gamma:<g>       K = delta + g*M, the fitted 5x5 kernel scaled by g
    shelf:<b>       unsharp mask, Gaussian sigma=3, gain b (the deployed operator)
    shelf_enh:<b>   shelf then the squared-Laplacian boost (the survey display path)
    hist            in-sector histogram match to the pooled real CDF

Several at once:

    python apply_operator_pool.py --ops none gamma:0.10 gamma:0.20 gamma:0.30 gamma:0.77
"""
# --- paths rewritten for the exported copy ------------------------------------
# This file is a copy of C:\Users\Arash\HumanEvaluation\apply_operator_pool.py.
# Roots are absolute so it runs from any directory; override with the
# WORKDIR and PROJECT_ROOT environment variables if the data moves.
import argparse
import os
import re
import time

import numpy as np
import cv2
from PIL import Image

cv2.setNumThreads(0)
HERE = os.environ.get("WORKDIR", r"C:\Users\Arash\HumanEvaluation")
REF_NATIVE = os.path.join(HERE, "data", "allviews", "ref_native")
OUT_W, OUT_H = 556, 400
SIZE, QUALITY = 256, 100

M5 = np.array([
    [-0.037833, -0.041040, -0.040742, -0.041040, -0.037833],
    [-0.041040, -0.044784, -0.044561, -0.044784, -0.041040],
    [-0.040742, -0.044561,  1.000000, -0.044561, -0.040742],
    [-0.041040, -0.044784, -0.044561, -0.044784, -0.041040],
    [-0.037833, -0.041040, -0.040742, -0.041040, -0.037833]], np.float32)
M5 = M5 - M5.sum() / 25.0


def K_gamma(g):
    K = g * M5.copy()
    K[2, 2] += 1.0
    return K


def sector_mask(height=OUT_H, width=OUT_W):
    m = np.zeros((height, width))
    Cx, Cy, R = 0, width / 2, 396
    s = 450 * 2 / 3 / (535 / 2)
    ii, jj = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    x, y = ii - Cx, jj - Cy
    m[(x ** 2 + y ** 2 <= R ** 2) & (x >= -s * y) & (x >= s * y)] = 1
    return m


def enhance(a):
    img = a.astype(np.float32) / 255.0 * 2 - 1
    lap = cv2.Laplacian(img, -1, ksize=5)
    hf = lap ** 2
    hf /= max(float(hf.max()), 1e-12)
    return ((img + 2.0 * hf + 1.0) / 2.0).clip(0, 1) * 255.0


def real_cdf(mask, n_frames=2000, seed=0):
    cache = os.path.join(HERE, "data", "generated", "_real_cdf_%d.npy" % n_frames)
    if os.path.exists(cache):
        return np.load(cache)
    bycine = {}
    for d in sorted(x for x in os.listdir(REF_NATIVE)
                    if os.path.isdir(os.path.join(REF_NATIVE, x))):
        bycine.setdefault(re.sub(r"_c\d+$", "", d), []).append(d)
    paths = []
    for cine in sorted(bycine):
        for ch in sorted(bycine[cine]):
            p = os.path.join(REF_NATIVE, ch)
            paths += [os.path.join(p, f) for f in
                      sorted(x for x in os.listdir(p) if x.lower().endswith(".png"))]
    rng = np.random.default_rng(seed)
    inside = mask > 0
    hist = np.zeros(256)
    for i in rng.permutation(len(paths))[:n_frames]:
        hist += np.bincount(np.asarray(Image.open(paths[i]).convert("L"))[inside].ravel(),
                            minlength=256)
    cdf = np.cumsum(hist) / hist.sum()
    np.save(cache, cdf)
    return cdf


def make_op(spec, mask):
    if spec == "none":
        return lambda a: a
    if spec.startswith("gamma:"):
        K = K_gamma(float(spec.split(":", 1)[1]))
        return lambda a: np.clip(cv2.filter2D(a, -1, K,
                                              borderType=cv2.BORDER_REFLECT), 0, 255)
    if spec.startswith("shelf_enh:"):
        b = float(spec.split(":", 1)[1])

        def f(a):
            bl = cv2.GaussianBlur(a, (0, 0), sigmaX=3)
            s1 = np.clip(cv2.addWeighted(a, 1 + b, bl, -b, 0), 0, 255)
            return enhance(s1)
        return f
    if spec.startswith("shelf:"):
        b = float(spec.split(":", 1)[1])
        return lambda a: np.clip(cv2.addWeighted(
            a, 1 + b, cv2.GaussianBlur(a, (0, 0), sigmaX=3), -b, 0), 0, 255)
    if spec == "hist":
        cdf = real_cdf(mask)
        inside = mask > 0

        def f(a):
            v = np.clip(a[inside], 0, 255).astype(np.uint8)
            src = np.cumsum(np.bincount(v.ravel(), minlength=256)).astype(np.float64)
            src /= src[-1]
            lut = np.interp(src, cdf, np.arange(256))
            out = np.zeros_like(a, np.float32)
            out[inside] = lut[v]
            return out
        return f
    raise SystemExit("unknown op: %s" % spec)


def tag_of(spec):
    return (spec.replace(":", "").replace(".", "") if spec != "none" else "g000")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default=os.path.join(
        HERE, "data", "generated", "_allviews_best_1k"))
    ap.add_argument("--ops", nargs="+", default=["none", "gamma:0.20"])
    args = ap.parse_args()

    nat = os.path.join(args.cache, "native")
    clips = sorted(d for d in os.listdir(nat) if os.path.isdir(os.path.join(nat, d)))
    mask = sector_mask()
    print("native cache: %d clips in %s\n" % (len(clips), nat), flush=True)

    for spec in args.ops:
        op = make_op(spec, mask)
        tag = tag_of(spec)
        dst_root = os.path.join(args.cache, tag)
        t0, n = time.time(), 0
        for c in clips:
            sp, dp = os.path.join(nat, c), os.path.join(dst_root, c)
            fs = sorted(x for x in os.listdir(sp) if x.lower().endswith(".png"))
            if os.path.isdir(dp) and len(os.listdir(dp)) == len(fs):
                continue
            os.makedirs(dp, exist_ok=True)
            for j, f in enumerate(fs):
                a = np.asarray(Image.open(os.path.join(sp, f)).convert("L"), np.float32)
                out = np.clip(mask * op(a), 0, 255).astype(np.uint8)
                Image.fromarray(out).convert("RGB").resize(
                    (SIZE, SIZE), Image.Resampling.BICUBIC).save(
                    os.path.join(dp, "%04d.jpg" % j), "JPEG", quality=QUALITY)
            n += 1
        print("  %-16s -> %-28s (%d new, %.0f s)"
              % (spec, tag, n, time.time() - t0), flush=True)
    print("\nscore with:\n  python run_metrics.py --real data/generated/_allviews_1k/real_A "
          "--fake %s/<tag> --resolution 256" % args.cache)


if __name__ == "__main__":
    main()
