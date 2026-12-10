"""Authenticity with a size-matched, one-clip-per-cine reference, repeated.

Every authenticity table so far used ALL frames of every reference cine: 28539 TRAIN
frames over 191 cines, ~150 frames per cine. That makes the reference dense and uneven --
a cine with 200 frames contributes twice the neighbours of one with 100, and three TRAIN
cines are exact duplicates of another three, driving d_r to zero for 0.68% of frames.
Since the statistic compares d_g against d_r, reference density is the one quantity that
has to be held fixed across runs, and it never was.

Here the reference is 191 clips, one per TRAIN cine, 16 frames each on the same 32 fps
index pattern the synthetic pool uses -- 3056 frames, uniform by construction. The window
start is redrawn every repeat, as is the synthetic subset, so the spread across repeats is
an honest sampling error for the statistic.

Note the query set size does NOT bias A: d_r depends only on the reference, and A is a
mean over independent query frames. Matching the query size reduces variance, nothing more.

Two configurations, as requested:

    RUN A   unseen real = TEST-unseen(5), its 39 cines -> 39 clips.
            Source-matched: both reference and query are rendered from All_views.
    RUN B   unseen real = HELD-OUT(22), 191 of its 394 cines -> 191 clips.
            Query is rendered from All_views_full_masked, so this one carries the
            cross-source offset; comparing its calibration against RUN A's measures it.

    python authenticity_clipmatched.py --repeats 5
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
from authenticity_test import nn_min, study_ids          # noqa: E402

IDX = [0, 2, 3, 5, 6, 8, 9, 11, 12, 14, 16, 17, 19, 20, 22, 23]
NFR = 16
SEP = chr(92)


def split(p):
    s = str(p).replace(SEP, "/").split("/")
    return s[-2], s[-1]


def windows(paths, folders):
    """{cine: [row indices sorted by frame name]}"""
    by = {}
    for i, (f, nm) in enumerate(zip(folders, paths)):
        by.setdefault(f, []).append((split(nm)[1], i))
    return {k: [i for _, i in sorted(v)] for k, v in by.items()}


def draw(by, cines, rng):
    """one 16-frame 32 fps window per cine -> (row indices, clip id per frame)"""
    rows, cid = [], []
    for c, k in enumerate(cines):
        idx = by[k]
        if len(idx) <= IDX[-1]:
            continue
        s = int(rng.integers(0, len(idx) - IDX[-1]))
        rows += [idx[s + j] for j in IDX]
        cid += [c] * NFR
    return np.array(rows), np.array(cid)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(HERE, "authenticity_clipmatched"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    av = sorted(d for d in os.listdir(os.path.join(ROOT, "All_views"))
                if os.path.isdir(os.path.join(ROOT, "All_views", d)))
    anon = lambda x: hashlib.sha1(str(x).encode()).hexdigest()[:4]       # noqa: E731
    pm = {r["folder"]: r for r in csv.DictReader(
        open(os.path.join(ROOT, "All_views_patient_map.csv")))}
    f2pm = {r["folder"]: r["patient"] for r in csv.DictReader(
        open(os.path.join(ROOT, "All_views_full_masked", "manifest.csv")))}
    roles = {r["patient_hash"]: r["role"] for r in csv.DictReader(
        open(os.path.join(HERE, "authenticity_allviews_27", "heldout_patients.csv")))}
    h5 = {k for k, v in roles.items() if v == "HELD-OUT/in TEST"}
    h22 = {k for k, v in roles.items() if v == "HELD-OUT"}

    FR = np.load(os.path.join(HERE, "authenticity_allviews_rerun", "feat_real.npz"),
                 allow_pickle=True)
    H = np.load(os.path.join(HERE, "authenticity_cross_matrix",
                             "feat_heldout_masked.npz"), allow_pickle=True)
    S = np.load(os.path.join(HERE, "authenticity_heldout_split_nativeres_gamma030",
                             "feat_synthetic.npz"), allow_pickle=True)

    rfol = np.array([split(p)[0] for p in FR["paths"]])
    hfol = np.array([split(p)[0] for p in H["paths"]])
    sfol = np.array([split(p)[0] for p in S["paths"]])
    by_r, by_h = windows(FR["paths"], rfol), windows(H["paths"], hfol)

    train = [c for c in av[:191] if c in by_r]
    tunseen = [c for c in av[231:271] if pm.get(c) and anon(pm[c]["patient_id"]) in h5
               and c in by_r]
    held22 = sorted({f for f in hfol if f2pm[f] in h22})
    sclips = sorted(set(sfol))
    print("TRAIN cines %d | TEST-unseen cines %d | HELD-OUT(22) cines %d | "
          "synthetic clips %d" % (len(train), len(tunseen), len(held22), len(sclips)))
    print("reference = 191 clips x 16 frames = %d frames, redrawn each repeat\n"
          % (191 * NFR), flush=True)

    rng = np.random.default_rng(args.seed)
    res = {}
    for space, key in (("DINOv2", "dino"), ("Inception", "incep")):
        for rep in range(args.repeats):
            tr_rows, tr_cid = draw(by_r, train, rng)
            R = FR[key][tr_rows]
            d_r, _ = nn_min(R, R, args.device, qsid=tr_cid, rsid=tr_cid, chunk=256)

            qs = {}
            pick = rng.permutation(len(sclips))[:191]
            srow = np.concatenate([np.where(sfol == sclips[i])[0] for i in pick])
            scid = np.repeat(np.arange(191), NFR)
            qs["SYNTH (191 clips)"] = (S[key][srow], scid)

            tu_rows, tu_cid = draw(by_r, tunseen, rng)
            qs["RUN A  TEST-unseen (39 clips)"] = (FR[key][tu_rows], tu_cid)

            hsel = [held22[i] for i in rng.permutation(len(held22))[:191]]
            h_rows, h_cid = draw(by_h, hsel, rng)
            qs["RUN B  HELD-OUT 22 (191 clips)"] = (H[key][h_rows], h_cid)

            for name, (Q, qid) in qs.items():
                d_g, ist = nn_min(Q, R, args.device, chunk=256)
                a = float((d_g > d_r[ist]).mean())
                vids = np.unique(qid)
                res.setdefault((space, name), []).append(
                    (a, float(np.mean([(d_g > d_r[ist])[qid == v].all() for v in vids])),
                     float(np.median(d_g / np.maximum(d_r[ist], 1e-12)))))

    print("%-10s %-32s %17s %15s %12s" % ("space", "query", "A_xstudy (mean+-sd)",
                                          "clip all-auth", "ratio med"))
    rows = []
    for (space, name), v in res.items():
        a = np.array([x[0] for x in v])
        c = np.array([x[1] for x in v])
        r = np.array([x[2] for x in v])
        print("%-10s %-32s   %.4f +- %.4f %13.3f %12.3f"
              % (space, name, a.mean(), a.std(), c.mean(), r.mean()))
        rows.append([space, name, args.repeats, a.mean(), a.std(), a.min(), a.max(),
                     c.mean(), r.mean()])
    p = os.path.join(args.out, "clipmatched_summary.csv")
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["space", "query", "repeats", "A_mean", "A_sd", "A_min", "A_max",
                    "clip_all_authentic", "ratio_median"])
        w.writerows(rows)
    print("\nwrote %s" % p)


if __name__ == "__main__":
    main()
