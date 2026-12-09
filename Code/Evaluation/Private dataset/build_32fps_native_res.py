"""Build 32 fps pools at FULL NATIVE 556x400 -- no downsample before the detector.

Everything else in this project scores 256x256 pools, which stretches 556x400 by 39% and
discards resolution before the detector ever sees the frame. The repo's *_native metric
variants skip the square-resolution check, so frames can reach Inception (299) and I3D (224)
from their true size instead. This builds the pools those metrics need.

Both arms use the identical chain, as always: the only change from the 256 pools is that
OUR downsample is removed.

    python build_32fps_native_res.py
"""
# --- paths rewritten for the exported copy ------------------------------------
# This file is a copy of C:\Users\Arash\HumanEvaluation\build_32fps_native_res.py.
# Roots are absolute so it runs from any directory; override with the
# WORKDIR and PROJECT_ROOT environment variables if the data moves.
import argparse
import csv
import os
import sys
import time

import numpy as np
import cv2
from PIL import Image

cv2.setNumThreads(0)
HERE = os.environ.get("WORKDIR", r"C:\Users\Arash\HumanEvaluation")
ROOT = os.environ.get("PROJECT_ROOT", r"C:\Users\Arash")
sys.path.insert(0, HERE)
from apply_operator_pool import make_op, sector_mask, tag_of

MASKED = os.path.join(ROOT, "All_views_full_masked")
CACHE = os.path.join(HERE, "data", "generated", "_allviews_best25_1k", "native")
OUT = os.path.join(HERE, "data", "generated")
IDX = [0, 2, 3, 5, 6, 8, 9, 11, 12, 14, 16, 17, 19, 20, 22, 23]
NFR, QUALITY, DST_FPS = 16, 100, 32.0


def idx_for(n_src, src_fps):
    new_count = int(np.floor(DST_FPS / src_fps * n_src))
    if new_count < NFR:
        return None
    return np.linspace(0, n_src, new_count, endpoint=False).round().astype(int)[:NFR]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--ops", nargs="+", default=["none", "gamma:0.30"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    mask = sector_mask()

    # ---- synthetic, straight from the native cache (no resize at all) ----------------
    clips = sorted(d for d in os.listdir(CACHE)
                   if os.path.isdir(os.path.join(CACHE, d)))[:args.n]
    for spec in args.ops:
        op = make_op(spec, mask)
        root = os.path.join(OUT, "_allviews_best25_32fps_nativeres", tag_of(spec))
        t0, n = time.time(), 0
        for c in clips:
            sp = os.path.join(CACHE, c)
            fs = sorted(x for x in os.listdir(sp) if x.lower().endswith(".png"))
            if len(fs) <= IDX[-1]:
                continue
            dp = os.path.join(root, c)
            if os.path.isdir(dp) and len(os.listdir(dp)) == NFR:
                continue
            os.makedirs(dp, exist_ok=True)
            for j, k in enumerate(IDX):
                a = np.asarray(Image.open(os.path.join(sp, fs[k])).convert("L"), np.float32)
                out = np.clip(mask * op(a), 0, 255).astype(np.uint8)
                Image.fromarray(out).convert("RGB").save(
                    os.path.join(dp, "%04d.jpg" % j), "JPEG", quality=QUALITY)
            n += 1
        print("  synthetic %-12s -> %-26s %4d clips (%d new, %.0f s)"
              % (spec, tag_of(spec), len(clips), n, time.time() - t0), flush=True)

    # ---- real, all 40 patients, rate-aware, no resize --------------------------------
    man = list(csv.DictReader(open(os.path.join(MASKED, "manifest.csv"))))
    windows = []
    for r in sorted(man, key=lambda x: x["folder"]):
        d = os.path.join(MASKED, r["folder"])
        if not os.path.isdir(d):
            continue
        fs = sorted(x for x in os.listdir(d) if x.lower().endswith(".png"))
        try:
            fps = float(r.get("cine_rate") or 50.0)
        except ValueError:
            fps = 50.0
        span = int(np.ceil(NFR * fps / DST_FPS)) + 2
        for s in range(0, len(fs) - span, span):
            sub = fs[s:s + span]
            k = idx_for(len(sub), fps)
            if k is not None:
                windows.append(("%s_%04d" % (r["folder"], s),
                                [os.path.join(d, sub[i]) for i in k]))
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(windows))
    print("\n  real: %d windows available" % len(windows), flush=True)
    for pool, sel in (("real_A", order[:args.n]),
                      ("real_B", order[args.n:2 * args.n])):
        root = os.path.join(OUT, "_allviews_all40_32fps_nativeres", pool)
        t0, n = time.time(), 0
        for w in sel:
            name, paths = windows[w]
            dp = os.path.join(root, name)
            if os.path.isdir(dp) and len(os.listdir(dp)) == NFR:
                continue
            os.makedirs(dp, exist_ok=True)
            for j, p in enumerate(paths):
                Image.open(p).convert("RGB").save(
                    os.path.join(dp, "%04d.jpg" % j), "JPEG", quality=QUALITY)
            n += 1
        print("  real %-7s %4d clips (%d new, %.0f s)"
              % (pool, len(sel), n, time.time() - t0), flush=True)

    print("\nscore with the aspect-preserving metrics:")
    print("  python run_metrics.py --real data/generated/_allviews_all40_32fps_nativeres/real_A \\")
    print("      --fake data/generated/_allviews_best25_32fps_nativeres/gamma030 \\")
    print("      --resolution 256 --metrics fvd2048_16f_native,fid50k_full_native")


if __name__ == "__main__":
    main()
