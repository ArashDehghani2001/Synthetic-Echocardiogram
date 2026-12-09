"""Build 32 fps real references from All_views_full_masked, rate-aware. No GPU.

The existing 32 fps real arm was built from ref_native with a fixed 50 fps assumption. That
is fine there, but the full cohort is not uniformly 50 fps -- the manifest records 785 cines
at 50.0 and 8 at 47/52/53/62/64 -- so the resampling indices are computed per cine from its
own cine_rate:

    new_count = floor(32 / src_fps * n_src)
    indices   = linspace(0, n_src, new_count, endpoint=False).round()
    take      = indices[0:16]

At 50 fps this reproduces the canonical [0,2,3,5,6,8,9,11,12,14,16,17,19,20,22,23].

Two references are written:

    all40      every patient in the masked cohort
    heldout27  patients contributing nothing to TRAIN or VAL -- the same 27-patient
               definition the memorisation analysis uses (22 never in All_views + 5
               TEST-only), on the masked cohort

Each gets real_A and a disjoint real_B so the protocol has its own floor.

    python build_32fps_references.py
"""
# --- paths rewritten for the exported copy ------------------------------------
# This file is a copy of C:\Users\Arash\HumanEvaluation\build_32fps_references.py.
# Roots are absolute so it runs from any directory; override with the
# WORKDIR and PROJECT_ROOT environment variables if the data moves.
import argparse
import csv
import hashlib
import os
import time

import numpy as np
from PIL import Image

HERE = os.environ.get("WORKDIR", r"C:\Users\Arash\HumanEvaluation")
ROOT = os.environ.get("PROJECT_ROOT", r"C:\Users\Arash")
MASKED = os.path.join(ROOT, "All_views_full_masked")
ALL_VIEWS = os.path.join(ROOT, "All_views")
PATIENT_MAP = os.path.join(ROOT, "All_views_patient_map.csv")
OUT = os.path.join(HERE, "data", "generated")
N_TRAIN, N_VAL = 191, 40
SIZE, QUALITY, NFR, DST_FPS = 256, 100, 16, 32.0


def idx_for(n_src, src_fps):
    new_count = int(np.floor(DST_FPS / src_fps * n_src))
    if new_count < NFR:
        return None
    idx = np.linspace(0, n_src, new_count, endpoint=False).round().astype(int)
    return idx[:NFR]


def seen_patients():
    av = sorted(d for d in os.listdir(ALL_VIEWS)
                if os.path.isdir(os.path.join(ALL_VIEWS, d)))
    pmap = {r["folder"]: r for r in csv.DictReader(open(PATIENT_MAP))}
    anon = lambda x: hashlib.sha1(str(x).encode()).hexdigest()[:4]   # noqa: E731
    seen = set()
    for i, f in enumerate(av[:N_TRAIN + N_VAL]):
        r = pmap.get(f)
        if r:
            seen.add(anon(r["patient_id"]))
    return seen


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=1000, help="clips per pool")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    man = list(csv.DictReader(open(os.path.join(MASKED, "manifest.csv"))))
    seen = seen_patients()
    held = {r["patient"] for r in man} - seen
    print("masked cohort: %d cines, %d patients | seen (TRAIN|VAL) %d | held-out %d"
          % (len(man), len({r['patient'] for r in man}), len(seen), len(held)), flush=True)

    for label, rows in (("all40", man),
                        ("heldout27", [r for r in man if r["patient"] in held])):
        windows = []
        odd = 0
        for r in sorted(rows, key=lambda x: x["folder"]):
            d = os.path.join(MASKED, r["folder"])
            if not os.path.isdir(d):
                continue
            fs = sorted(x for x in os.listdir(d) if x.lower().endswith(".png"))
            try:
                fps = float(r.get("cine_rate") or 50.0)
            except ValueError:
                fps = 50.0
            if abs(fps - 50.0) > 0.5:
                odd += 1
            span = int(np.ceil(DST_FPS and (NFR * fps / DST_FPS))) + 2
            for s in range(0, len(fs) - span, span):
                sub = fs[s:s + span]
                k = idx_for(len(sub), fps)
                if k is None:
                    continue
                windows.append((r["folder"], s, [os.path.join(d, sub[i]) for i in k]))
        rng = np.random.default_rng(args.seed)
        order = rng.permutation(len(windows))
        nb = min(args.n, len(windows) - args.n)
        print("\n%s: %d cines -> %d windows (%d non-50fps cines); real_A %d, real_B %d"
              % (label, len(rows), len(windows), odd, min(args.n, len(windows)),
                 max(nb, 0)), flush=True)

        for pool, sel in (("real_A", order[:args.n]),
                          ("real_B", order[args.n:args.n + nb] if nb > 0 else [])):
            root = os.path.join(OUT, "_allviews_%s_32fps" % label, pool)
            t0, n = time.time(), 0
            for w in sel:
                folder, s, paths = windows[w]
                dst = os.path.join(root, "%s_%04d" % (folder, s))
                if os.path.isdir(dst) and len(os.listdir(dst)) == NFR:
                    continue
                os.makedirs(dst, exist_ok=True)
                for j, p in enumerate(paths):
                    Image.open(p).convert("RGB").resize(
                        (SIZE, SIZE), Image.Resampling.BICUBIC).save(
                        os.path.join(dst, "%04d.jpg" % j), "JPEG", quality=QUALITY)
                n += 1
            if len(sel):
                print("  %-7s %4d clips (%d new, %.0f s)"
                      % (pool, len(sel), n, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
