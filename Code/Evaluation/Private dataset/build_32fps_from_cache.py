"""Build 32 fps synthetic pools from the 25-frame native cache. No GPU.

The consecutive protocol takes frames 0-15 of each clip (0.30 s at 50 fps). The 32 fps
protocol resamples to 32 fps and takes 16 of those, which lands on source indices

    0 2 3 5 6 8 9 11 12 14 16 17 19 20 22 23        -> 0.46 s

so it needs index 23 and cannot be built from a 16-frame cache. That is why the cache was
regenerated at 25 frames.

Scored against data/generated/_allviews_32fps_matched/real_A, whose temporal signature was
verified to be 32 fps (gap2/gap1 1.548 vs 1.628 for the consecutive reference). Both arms
therefore share one temporal protocol -- the failure of the earlier 367-vs-185 comparison
was precisely that they did not.

    python build_32fps_from_cache.py --ops none gamma:0.30
"""
# --- paths rewritten for the exported copy ------------------------------------
# This file is a copy of C:\Users\Arash\HumanEvaluation\build_32fps_from_cache.py.
# Roots are absolute so it runs from any directory; override with the
# WORKDIR and PROJECT_ROOT environment variables if the data moves.
import argparse
import os
import sys
import time

import numpy as np
import cv2
from PIL import Image

cv2.setNumThreads(0)
HERE = os.environ.get("WORKDIR", r"C:\Users\Arash\HumanEvaluation")
sys.path.insert(0, HERE)
from apply_operator_pool import make_op, sector_mask, tag_of, SIZE, QUALITY

IDX = [0, 2, 3, 5, 6, 8, 9, 11, 12, 14, 16, 17, 19, 20, 22, 23]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default=os.path.join(
        HERE, "data", "generated", "_allviews_best25_1k"))
    ap.add_argument("--out", default=os.path.join(
        HERE, "data", "generated", "_allviews_best25_32fps"))
    ap.add_argument("--ops", nargs="+", default=["none", "gamma:0.30"])
    args = ap.parse_args()

    nat = os.path.join(args.cache, "native")
    clips = sorted(d for d in os.listdir(nat) if os.path.isdir(os.path.join(nat, d)))
    mask = sector_mask()
    print("native cache: %d clips\n32 fps indices: %s (span %d frames = %.3f s at 50 fps)\n"
          % (len(clips), IDX, IDX[-1] - IDX[0], (IDX[-1] - IDX[0]) / 50.0), flush=True)

    skipped = 0
    for spec in args.ops:
        op = make_op(spec, mask)
        tag = tag_of(spec)
        t0, n = time.time(), 0
        for c in clips:
            sp = os.path.join(nat, c)
            fs = sorted(x for x in os.listdir(sp) if x.lower().endswith(".png"))
            if len(fs) <= IDX[-1]:
                skipped += 1
                continue
            dp = os.path.join(args.out, tag, c)
            if os.path.isdir(dp) and len(os.listdir(dp)) == len(IDX):
                continue
            os.makedirs(dp, exist_ok=True)
            for j, k in enumerate(IDX):
                a = np.asarray(Image.open(os.path.join(sp, fs[k])).convert("L"),
                               np.float32)
                out = np.clip(mask * op(a), 0, 255).astype(np.uint8)
                Image.fromarray(out).convert("RGB").resize(
                    (SIZE, SIZE), Image.Resampling.BICUBIC).save(
                    os.path.join(dp, "%04d.jpg" % j), "JPEG", quality=QUALITY)
            n += 1
        print("  %-14s -> %-26s %4d clips (%d new, %.0f s)"
              % (spec, tag, len(clips) - skipped // max(len(args.ops), 1), n,
                 time.time() - t0), flush=True)

    print("\nscore against the 32 fps real arm:")
    print("  python run_metrics.py --real data/generated/_allviews_32fps_matched/real_A "
          "--fake %s/<tag> --resolution 256" % args.out)


if __name__ == "__main__":
    main()
