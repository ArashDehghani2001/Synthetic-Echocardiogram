"""The authenticity ladder, paired across repeats and matched across feature spaces.

This is the version intended for the manuscript. It supersedes authenticity_ladder.py and
authenticity_clip_analysis.py Part A, fixing two methodological defects in those:

  1. SHARED DRAWS. The old script looped feature spaces outside the repeat loop without
     resetting the generator, so DINOv2 saw draws 1-10 and Inception draws 11-20. Encoder
     differences were therefore confounded with sampling noise. Here the generator is
     reseeded at the start of every space, and because `draw()` consumes randomness per
     cine in a fixed order with identical frame counts, all three spaces see the SAME
     splits, window starts and clip picks. Encoder comparisons become paired too.

  2. PAIRED TESTS. The old script kept only per-rung means, so the rung-3-vs-rung-2 gap had
     to be judged by combining two standard deviations as if the rungs were independent.
     They are not -- all four rungs share one reference per repeat, which is the whole
     point of the design -- so that combination is conservative. Per-repeat values are
     retained here and the contrasts are tested paired (scipy ttest_rel, 9 df).

Design (defaults match the 191/41/39 split with patient isolation):

    pool       TRAIN+VAL, 232 cines: everything the model was exposed to
    reference  193 cines, one 16-frame 32 fps window each, redrawn per repeat
    rung 2     the other 39 pool cines         -- a held-out recording of a SEEN patient
    rung 3     39 of the 1000 synthetic clips
    rung 4     all 39 TEST cines               -- unseen patients, the complete split
    rung 5     39 of the 394 HELD-OUT(22) cines -- unseen patients, independent population

Rung 4 draws all 39 TEST cines every repeat (the split has exactly 39), so only its window
starts vary; its error bar carries no cine-selection variance and is not comparable to the
others'. This is noted in the output rather than hidden.

    python authenticity_ladder_paper.py --repeats 10
"""
import argparse
import csv
import hashlib
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# Data root. Was dirname(HERE) when this script lived in HumanEvaluation/; it has to be
# an explicit setting now that the file ships from Code/Evaluation/Private dataset/.
ROOT = os.environ.get("PROJECT_ROOT", "C:/Users/Arash")
sys.path.insert(0, HERE)
from authenticity_clipmatched import draw, split, windows                # noqa: E402
from authenticity_test import nn_min                                     # noqa: E402

N_TRAIN, N_VAL, N_TEST = 191, 41, 39     # positional; NOT patient_map's own 40/40 column
POOLS = {"train": N_TRAIN, "trainval": N_TRAIN + N_VAL}
NFR = 16
R2, R3, R4, R5 = ("2 seen cine (held out)", "3 synthetic", "4 TEST patient",
                  "5 HELD-OUT(22) patient")

SPACES = [
    ("DINOv2", "dino", "authenticity_allviews_rerun/feat_real.npz",
     "authenticity_heldout_split_nativeres_gamma030/feat_synthetic.npz",
     "authenticity_cross_matrix/feat_heldout_masked.npz"),
    ("Inception", "incep", "authenticity_allviews_rerun/feat_real.npz",
     "authenticity_heldout_split_nativeres_gamma030/feat_synthetic.npz",
     "authenticity_cross_matrix/feat_heldout_masked.npz"),
    ("CLIP", "clip", "authenticity_clip/clip_allviews.npz",
     "authenticity_clip/clip_synthetic_g030.npz",
     "authenticity_clip/clip_heldout_masked.npz"),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", choices=sorted(POOLS), default="trainval")
    ap.add_argument("--n-ref", type=int, default=None)
    ap.add_argument("--n-query", type=int, default=N_TEST)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(HERE, "authenticity_ladder_paper"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    n_qry = args.n_query
    n_pool = POOLS[args.pool]
    n_ref = args.n_ref if args.n_ref is not None else n_pool - n_qry

    av = sorted(d for d in os.listdir(os.path.join(ROOT, "All_views"))
                if os.path.isdir(os.path.join(ROOT, "All_views", d)))
    anon = lambda x: hashlib.sha1(str(x).encode()).hexdigest()[:4]       # noqa: E731
    pm = {r["folder"]: r for r in csv.DictReader(
        open(os.path.join(ROOT, "All_views_patient_map.csv")))}
    f2pm = {r["folder"]: r["patient"] for r in csv.DictReader(
        open(os.path.join(ROOT, "All_views_full_masked", "manifest.csv")))}
    roles = {r["patient_hash"]: r["role"] for r in csv.DictReader(
        open(os.path.join(HERE, "authenticity_allviews_27", "heldout_patients.csv")))}
    h22 = {k for k, v in roles.items() if v == "HELD-OUT"}
    seen_p = {anon(pm[c]["patient_id"]) for c in av[:n_pool] if c in pm}

    per_rep, order = {}, [R2, R3, R4, R5]
    for space, key, f_real, f_syn, f_held in SPACES:
        A = np.load(os.path.join(HERE, f_real), allow_pickle=True)
        S = np.load(os.path.join(HERE, f_syn), allow_pickle=True)
        H = np.load(os.path.join(HERE, f_held), allow_pickle=True)
        rfol = np.array([split(p)[0] for p in A["paths"]])
        hfol = np.array([split(p)[0] for p in H["paths"]])
        sfol = np.array([split(p)[0] for p in S["paths"]])
        by_r, by_h = windows(A["paths"], rfol), windows(H["paths"], hfol)

        pool = [c for c in av[:n_pool] if c in by_r]
        test = [c for c in av[N_TRAIN + N_VAL:N_TRAIN + N_VAL + N_TEST] if c in by_r]
        bad = [c for c in test if c in pm and anon(pm[c]["patient_id"]) in seen_p]
        assert not bad, "TEST cines from a seen patient: %s" % bad[:5]
        held22 = sorted({f for f in hfol if f2pm[f] in h22})
        sclips = sorted(set(sfol))
        if space == SPACES[0][0]:
            print("pool=%s %d cines -> ref %d + rung2 %d | TEST %d | HELD-OUT(22) %d | "
                  "synth %d clips" % (args.pool, len(pool), n_ref, n_qry, len(test),
                                      len(held22), len(sclips)))
            print("queries %d clips x %d frames, %d repeats, generator reseeded per space\n"
                  % (n_qry, NFR, args.repeats), flush=True)

        rng = np.random.default_rng(args.seed)          # <-- reseeded for EVERY space
        for rep in range(args.repeats):
            perm = rng.permutation(len(pool))
            rrow, rcid = draw(by_r, [pool[i] for i in perm[:n_ref]], rng)
            R = A[key][rrow]
            d_r, _ = nn_min(R, R, args.device, qsid=rcid, rsid=rcid, chunk=256)

            hrow, _ = draw(by_r, [pool[i] for i in perm[n_ref:n_ref + n_qry]], rng)
            pick = rng.permutation(len(sclips))[:n_qry]
            srow = np.concatenate([np.where(sfol == sclips[i])[0] for i in pick])
            trow, _ = draw(by_r, [test[i] for i in
                                  rng.permutation(len(test))[:n_qry]], rng)
            h2row, _ = draw(by_h, [held22[i] for i in
                                   rng.permutation(len(held22))[:n_qry]], rng)
            for nm, Q in ((R2, A[key][hrow]), (R3, S[key][srow]),
                          (R4, A[key][trow]), (R5, H[key][h2row])):
                d_g, ist = nn_min(Q, R, args.device, chunk=256)
                r = d_g / np.maximum(d_r[ist], 1e-12)
                per_rep.setdefault((space, nm), []).append(
                    (float((d_g > d_r[ist]).mean()), float(r.min())))
        print("  %-10s done" % space, flush=True)

    from scipy.stats import ttest_rel
    print("\n%-10s %-24s %18s %11s" % ("space", "rung", "A (mean+-sd)", "ratio min"))
    rows = []
    for space, _k, _a, _b, _c in SPACES:
        for nm in order:
            a = np.array([x[0] for x in per_rep[(space, nm)]])
            mn = min(x[1] for x in per_rep[(space, nm)])
            note = "  (all 39 cines every repeat)" if nm == R4 else ""
            print("%-10s %-24s   %.4f +- %.4f %11.3f%s"
                  % (space, nm, a.mean(), a.std(ddof=1), mn, note))
            rows.append([space, nm, args.repeats, a.mean(), a.std(ddof=1), mn])
        print("")

    print("PAIRED CONTRASTS (same reference, same draws; ttest_rel, %d df)"
          % (args.repeats - 1))
    print("%-10s %-30s %10s %9s %8s %10s" % ("space", "contrast", "mean diff",
                                             "sd diff", "t", "p"))
    pc = []
    for space, _k, _a, _b, _c in SPACES:
        g = lambda nm: np.array([x[0] for x in per_rep[(space, nm)]])   # noqa: E731
        for lo, hi, lab in ((R2, R3, "synthetic - seen held-out"),
                            (R3, R4, "TEST - synthetic"),
                            (R4, R5, "HELD-OUT(22) - TEST")):
            d = g(hi) - g(lo)
            t, p = ttest_rel(g(hi), g(lo))
            print("%-10s %-30s %10.4f %9.4f %8.2f %10.2e"
                  % (space, lab, d.mean(), d.std(ddof=1), t, p))
            pc.append([space, lab, d.mean(), d.std(ddof=1), float(t), float(p)])
        print("")

    with open(os.path.join(args.out, "ladder_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["space", "rung", "repeats", "A_mean", "A_sd", "ratio_min"])
        w.writerows(rows)
    with open(os.path.join(args.out, "paired_contrasts.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["space", "contrast", "mean_diff", "sd_diff", "t", "p"])
        w.writerows(pc)
    with open(os.path.join(args.out, "per_repeat.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["space", "rung", "repeat", "A", "ratio_min"])
        for (space, nm), v in per_rep.items():
            for i, (a, mn) in enumerate(v):
                w.writerow([space, nm, i, a, mn])
    print("wrote %s" % args.out)


if __name__ == "__main__":
    main()
