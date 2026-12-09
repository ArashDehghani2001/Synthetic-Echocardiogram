"""Audit the raw (g000) and gamma=0.30 pools before reporting their FID/FVD.

Checks, in order of what would invalidate a result:

 1 PROVENANCE   the generator calls the image model, never a real frame
 2 LEAKAGE      no synthetic frame is byte-identical to any real reference frame
 3 OPERATOR     gamma030 is exactly K(0.30) applied to the cached native frame, then
                masked, then downsampled -- re-derived here and compared pixelwise
 4 RAW          g000 is the mask-only path, i.e. K(0.0), same re-derivation
 5 STRUCTURE    clip counts, frames per clip, resolution, distinctness
 6 PROTOCOL     synthetic and real arms use the same frame count and geometry
 7 DEGENERACY   no blank/collapsed clips hiding behind a distinct-hash check

    python audit_pools.py
"""
# --- paths rewritten for the exported copy ------------------------------------
# This file is a copy of C:\Users\Arash\HumanEvaluation\audit_pools.py.
# Roots are absolute so it runs from any directory; override with the
# WORKDIR and PROJECT_ROOT environment variables if the data moves.
import hashlib
import os
import sys

import numpy as np
import cv2
from PIL import Image

cv2.setNumThreads(0)
HERE = os.environ.get("WORKDIR", r"C:\Users\Arash\HumanEvaluation")
sys.path.insert(0, HERE)
from apply_operator_pool import sector_mask, K_gamma

G = os.path.join(HERE, "data", "generated")
NATIVE = os.path.join(G, "_allviews_best_1k", "native")
POOLS = {"g000": os.path.join(G, "_allviews_best_1k", "g000"),
         "gamma030": os.path.join(G, "_allviews_best_1k", "gamma030")}
REALS = {"real_A (271 curated)": os.path.join(G, "_allviews_1k", "real_A"),
         "real_A (all 40)": os.path.join(G, "_allviews_all40_1k", "real_A")}
SIZE = 256


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def ok(c, msg):
    print("  [%s] %s" % ("PASS" if c else "**FAIL**", msg))
    return c


def main():
    allok = True

    print("1 PROVENANCE")
    src = open(os.path.join(HERE, "build_native_cache.py"), encoding="utf-8").read()
    allok &= ok("ldm.generate(" in src, "generator calls ldm.generate() for the first frame")
    allok &= ok("ref_native" not in src and "All_views" not in src,
                "generator never reads a real-frame directory")
    for k in ("noise_aug", "SCALING = 0.18215", "checkpoint-39500"):
        allok &= ok(k in src, "config contains %r" % k)

    print("\n2 LEAKAGE  (synthetic frames vs real reference frames)")
    real_hashes = set()
    for lbl, d in REALS.items():
        for c in sorted(os.listdir(d))[:400]:
            p = os.path.join(d, c)
            for f in sorted(os.listdir(p))[:4]:
                real_hashes.add(md5(os.path.join(p, f)))
    syn_hashes = set()
    for name, d in POOLS.items():
        for c in sorted(os.listdir(d))[:400]:
            p = os.path.join(d, c)
            for f in sorted(os.listdir(p))[:4]:
                syn_hashes.add(md5(os.path.join(p, f)))
    allok &= ok(len(real_hashes & syn_hashes) == 0,
                "0 shared frame hashes (%d real, %d synthetic sampled)"
                % (len(real_hashes), len(syn_hashes)))

    print("\n3+4 OPERATOR  (re-derive from the cached native frames)")
    mask = sector_mask()
    for name, gamma in (("g000", 0.0), ("gamma030", 0.30)):
        K = K_gamma(gamma)
        worst = 0.0
        for c in sorted(os.listdir(NATIVE))[:12]:
            np_dir = os.path.join(NATIVE, c)
            pool_dir = os.path.join(POOLS[name], c)
            fs = sorted(x for x in os.listdir(np_dir) if x.endswith(".png"))
            for f in fs[:4]:
                a = np.asarray(Image.open(os.path.join(np_dir, f)).convert("L"),
                               np.float32)
                if gamma > 0:
                    a = np.clip(cv2.filter2D(a, -1, K,
                                             borderType=cv2.BORDER_REFLECT), 0, 255)
                exp = np.clip(mask * a, 0, 255).astype(np.uint8)
                exp = np.asarray(Image.fromarray(exp).convert("RGB").resize(
                    (SIZE, SIZE), Image.Resampling.BICUBIC).convert("L"), np.float64)
                got = np.asarray(Image.open(os.path.join(
                    pool_dir, f.replace(".png", ".jpg"))).convert("L"), np.float64)
                worst = max(worst, float(np.abs(exp - got).max()))
        allok &= ok(worst <= 6.0,
                    "%s re-derives from native (max |diff| %.1f, JPEG q100 tolerance)"
                    % (name, worst))

    print("\n5 STRUCTURE")
    for name, d in list(POOLS.items()) + list(REALS.items()):
        clips = sorted(x for x in os.listdir(d) if os.path.isdir(os.path.join(d, x)))
        nf = {len(os.listdir(os.path.join(d, c))) for c in clips}
        sz = {Image.open(os.path.join(d, c, sorted(os.listdir(os.path.join(d, c)))[0])).size
              for c in clips[:60]}
        h = {md5(os.path.join(d, c, sorted(os.listdir(os.path.join(d, c)))[0]))
             for c in clips}
        allok &= ok(len(clips) == 1000 and nf == {16} and sz == {(SIZE, SIZE)}
                    and len(h) == len(clips),
                    "%-22s %4d clips, %s frames, %s, %d distinct"
                    % (name, len(clips), sorted(nf), sorted(sz), len(h)))

    print("\n7 DEGENERACY  (per-clip intensity spread; a collapsed clip would be flat)")
    for name, d in POOLS.items():
        sds = []
        for c in sorted(os.listdir(d)):
            p = os.path.join(d, c)
            a = np.asarray(Image.open(os.path.join(p, "0000.jpg")).convert("L"),
                           np.float64)
            sds.append(a[a > 0].std() if (a > 0).any() else 0.0)
        sds = np.array(sds)
        allok &= ok(sds.min() > 15,
                    "%-9s in-sector sd min %.1f / median %.1f / max %.1f (%d clips)"
                    % (name, sds.min(), np.median(sds), sds.max(), len(sds)))

    print("\n%s" % ("ALL CHECKS PASSED" if allok else "SOME CHECKS FAILED"))


if __name__ == "__main__":
    main()
