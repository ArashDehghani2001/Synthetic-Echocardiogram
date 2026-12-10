"""Authenticity test (Alaa et al., "How Faithful is your Synthetic Data?", ICML 2022).

Checks whether synthetic frames are copies of training frames, in a pretrained feature
space (DINOv2 ViT-B/14 and Inception-v3), with L2 distance.

Definition (the paper's hypothesis test):
    for each synthetic sample g_j
        i*        = nearest reference (real) sample
        d_g       = ||g_j - r_i*||
        d_r       = ||r_i* - nearest OTHER real sample||
        authentic = d_g > d_r        (a copy sits closer to a real sample than real data does)
    Authenticity A = fraction of synthetic samples that are authentic.

Columns in the summary:
    A_paper   d_r = nearest other real FRAME, as literally defined. For video frames that
              neighbour is almost always the adjacent frame of the same clip, so d_r collapses
              and A is ~1 for everything. Kept for completeness; do not report it.
    A_xstudy  d_r = nearest real frame from a DIFFERENT study.  <-- the number to report
    A_code    the official repo / synthcity line, verbatim:
                  authen = real_to_real[real_to_synth_args] < real_to_synth
              It indexes real-to-real distances with synthetic indices, so it is also ~1 for
              everything. Kept for comparability with papers that used that code.
    video_all_authentic / video_any_flagged   per synthetic video (all / any frame flagged)
    ratio_median / ratio_p1                   d_g / d_r(cross-study); < 1 means flagged

How to read it: there is no pass threshold in the paper. Compare against the calibration row
(UNSEEN real studies scored against the same training reference). Synthetic A at or above
that level means the samples are no closer to the training set than genuinely new patients.
A near 1 is not purely good: it also means samples sit far from the data (a fidelity gap),
so report it next to FID / alpha-precision.

Data layout: <root>/<study or video>/<frame>.png|jpg  (any frame size; frames are resized
to the detector input, 224 for DINOv2 and 299 for Inception).

Usage
    # memorization vs the training split (first 191 studies, sorted by name) -- recommended
    python authenticity_test.py --real C:/Users/Arash/All_views --synthetic C:/Users/Arash/synthetic_frames --n-train 191

    # explicit training list, one study name per line
    python authenticity_test.py --real ... --synthetic ... --train-list train_studies.txt

    # no split known: scores against all real data, calibrates on a random 20% of studies
    python authenticity_test.py --real ... --synthetic ...

Outputs (in --out, default ./authenticity_<synthetic folder name>):
    authenticity_summary.csv
    per_synthetic_frame_<space>.csv      nearest reference frame, d_g, ratio, flag
    most_suspicious_<space>.png          top-k closest pairs, synthetic left / real right
    feat_<real|synthetic>.npz            cached features (re-used when the file list matches)
"""
import argparse
import csv
import os
import random
import time
import warnings

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

warnings.filterwarnings("ignore")

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# ----------------------------------------------------------------------------- data
def list_frames(root):
    """[(path, study), ...] sorted by study then frame name."""
    items = []
    for s in sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))):
        for f in sorted(os.listdir(os.path.join(root, s))):
            if f.lower().endswith((".png", ".jpg", ".jpeg")):
                items.append((os.path.join(root, s, f), s))
    return items


class Frames(torch.utils.data.Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return torch.from_numpy(np.asarray(Image.open(self.items[i][0]).convert("RGB")).copy())


def study_ids(names):
    u = {s: k for k, s in enumerate(sorted(set(names)))}
    return np.array([u[s] for s in names], dtype=np.int64)


# ----------------------------------------------------------------------------- features
def load_models(device):
    dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14", verbose=False).to(device).eval()
    from torchvision.models import inception_v3, Inception_V3_Weights
    incep = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1)
    incep.fc = torch.nn.Identity()
    return dino, incep.to(device).eval()


@torch.no_grad()
def extract(items, tag, out, models, device, batch, workers):
    cache = os.path.join(out, "feat_{}.npz".format(tag))
    paths = np.array([p for p, _ in items])
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=False)
        if "paths" in z and len(z["paths"]) == len(paths) and (z["paths"] == paths).all():
            print("  {}: using cached features ({:,} frames)".format(tag, len(paths)))
            return z["dino"], z["incep"]
        print("  {}: cache does not match the current file list, re-extracting".format(tag))
    dino, incep = models
    dl = torch.utils.data.DataLoader(Frames(items), batch_size=batch, num_workers=workers)
    D, I, t0 = [], [], time.time()
    for k, x in enumerate(dl):
        x = x.to(device).permute(0, 3, 1, 2).float() / 255.0
        x = (x - MEAN.to(device)) / STD.to(device)
        xd = F.interpolate(x, size=(224, 224), mode="bilinear", antialias=True, align_corners=False)
        xi = F.interpolate(x, size=(299, 299), mode="bilinear", antialias=True, align_corners=False)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
            D.append(dino(xd).float().cpu())
            I.append(incep(xi).float().cpu())
        if k % 100 == 0:
            print("  {} {:,}/{:,}  {:.0f}s".format(tag, min((k + 1) * batch, len(items)), len(items),
                                                  time.time() - t0), flush=True)
    D, I = torch.cat(D).numpy(), torch.cat(I).numpy()
    np.savez(cache, dino=D, incep=I, paths=paths)
    return D, I


# ----------------------------------------------------------------------------- scoring
@torch.no_grad()
def nn_min(Q, R, device, qsid=None, rsid=None, exclude_self=False, chunk=1024):
    """Nearest R row for each Q row (L2). Optionally excludes same-study rows or self."""
    Q = torch.from_numpy(Q).to(device)
    R = torch.from_numpy(R).to(device)
    rs = torch.from_numpy(rsid).to(device) if rsid is not None else None
    dist = torch.empty(len(Q), device=device)
    idx = torch.empty(len(Q), dtype=torch.long, device=device)
    for a in range(0, len(Q), chunk):
        d = torch.cdist(Q[a:a + chunk], R)
        if exclude_self:
            ar = torch.arange(a, min(a + chunk, len(Q)), device=device)
            d[torch.arange(len(ar), device=device), ar] = float("inf")
        if qsid is not None:
            qs = torch.from_numpy(qsid[a:a + chunk]).to(device)
            d[qs[:, None] == rs[None, :]] = float("inf")
        m, j = d.min(1)
        dist[a:a + chunk] = m
        idx[a:a + chunk] = j
    return dist.cpu().numpy(), idx.cpu().numpy()


def score(space, R, rsid, G, gvid, tag, device):
    d_rr_any, _ = nn_min(R, R, device, exclude_self=True)
    d_rr_xs, _ = nn_min(R, R, device, qsid=rsid, rsid=rsid)
    d_g, istar = nn_min(G, R, device)
    auth_paper = d_g > d_rr_any[istar]
    auth_xs = d_g > d_rr_xs[istar]
    d_rs, s_args = nn_min(R, G, device)
    code = float(np.mean(d_rr_any[s_args] < d_rs)) if s_args.max() < len(d_rr_any) else float("nan")
    ratio = d_g / np.maximum(d_rr_xs[istar], 1e-12)
    vids = np.unique(gvid)
    return dict(space=space, tag=tag, n_real=len(R), n_gen=len(G),
                A_paper=float(auth_paper.mean()), A_xstudy=float(auth_xs.mean()), A_code=code,
                video_all_authentic=float(np.mean([auth_xs[gvid == v].all() for v in vids])),
                video_any_flagged=float(np.mean([(~auth_xs[gvid == v]).any() for v in vids])),
                ratio_median=float(np.median(ratio)), ratio_p1=float(np.percentile(ratio, 1)),
                ratio=ratio, istar=istar, d_g=d_g, auth_xs=auth_xs)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", required=True, help="real frames root: <root>/<study>/<frame>")
    ap.add_argument("--synthetic", required=True, help="synthetic frames root: <root>/<video>/<frame>")
    ap.add_argument("--n-train", type=int, default=None,
                    help="training set = first N real studies sorted by name")
    ap.add_argument("--train-list", default=None, help="text file with training study names, one per line")
    ap.add_argument("--out", default=None, help="output folder (default ./authenticity_<synthetic name>)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--top-k", type=int, default=8, help="closest pairs to render per feature space")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    out = args.out or os.path.join(os.getcwd(), "authenticity_" + os.path.basename(os.path.normpath(args.synthetic)))
    os.makedirs(out, exist_ok=True)

    real, syn = list_frames(args.real), list_frames(args.synthetic)
    studies = sorted({s for _, s in real})
    print("real {:,} frames / {} studies   synthetic {:,} frames / {} videos".format(
        len(real), len(studies), len(syn), len({s for _, s in syn})))

    models = load_models(args.device)
    feats = {"real": extract(real, "real", out, models, args.device, args.batch, args.workers),
             "synthetic": extract(syn, "synthetic", out, models, args.device, args.batch, args.workers)}

    rname = np.array([s for _, s in real])
    rsid, gvid = study_ids(list(rname)), study_ids([s for _, s in syn])
    if args.train_list:
        train = {l.strip() for l in open(args.train_list) if l.strip()}
        missing = train - set(studies)
        if missing:
            raise SystemExit("train list has {} studies not found in --real, e.g. {}".format(
                len(missing), sorted(missing)[:3]))
    elif args.n_train:
        train = set(studies[:args.n_train])
    else:
        train = None

    if train is not None:
        tr = np.isin(rname, sorted(train))
        print("training split: {} studies ({:,} frames)   unseen: {} studies ({:,} frames)".format(
            len(train), tr.sum(), len(studies) - len(train), (~tr).sum()))
        plans = [("synthetic vs TRAIN", tr, "synthetic"),
                 ("UNSEEN real vs TRAIN  [calibration]", tr, "unseen"),
                 ("synthetic vs UNSEEN (copying impossible)", ~tr, "synthetic")]
        ref_label = "TRAIN"
    else:
        print("WARNING: no training split given; scoring against ALL real data. The random-study "
              "calibration below can be misleading if held-out patients differ from training ones.")
        held = np.random.permutation(np.unique(rsid))[: len(studies) // 5]
        hm = np.isin(rsid, held)
        tr = np.ones(len(real), bool)
        plans = [("synthetic vs ALL real", tr, "synthetic"),
                 ("synthetic vs 80% real", ~hm, "synthetic"),
                 ("HELD-OUT 20% real vs 80% real  [calibration]", ~hm, "heldout")]
        ref_label = "ALL real"

    rows, main_rows = [], {}
    for space, key in (("DINOv2", 0), ("Inception", 1)):
        print("\n[{}] scoring".format(space), flush=True)
        R, G = feats["real"][key], feats["synthetic"][key]
        for tag, ref_mask, query in plans:
            if query == "synthetic":
                Q, qid = G, gvid
            elif query == "unseen":
                Q, qid = R[~tr], rsid[~tr]
            else:
                Q, qid = R[hm], rsid[hm]
            r = score(space, R[ref_mask], rsid[ref_mask], Q, qid, tag, args.device)
            rows.append(r)
            if len(rows) % len(plans) == 1:
                main_rows[space] = (r, np.where(ref_mask)[0])

    cols = ["space", "tag", "n_real", "n_gen", "A_paper", "A_xstudy", "A_code",
            "video_all_authentic", "video_any_flagged", "ratio_median", "ratio_p1"]
    with open(os.path.join(out, "authenticity_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([r[c] for c in cols])

    print("\n{:<10} {:<45} {:>9} {:>12} {:>11} {:>9} {:>8}".format(
        "space", "set", "A_xstudy", "vid flagged", "vid all-ok", "ratio med", "ratio p1"))
    for r in rows:
        print("{:<10} {:<45} {:>9.4f} {:>12.3f} {:>11.3f} {:>9.3f} {:>8.3f}".format(
            r["space"], r["tag"], r["A_xstudy"], r["video_any_flagged"], r["video_all_authentic"],
            r["ratio_median"], r["ratio_p1"]))

    for space, (k, ref_idx) in main_rows.items():
        ref_items = [real[i] for i in ref_idx]
        flagged = np.where(~k["auth_xs"])[0]
        print("\n[{}] flagged synthetic frames vs {}: {} of {:,} ({:.3f}%) in {} videos".format(
            space, ref_label, len(flagged), len(syn), 100 * len(flagged) / len(syn),
            len({syn[j][1] for j in flagged})))
        with open(os.path.join(out, "per_synthetic_frame_{}.csv".format(space.lower())), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["synthetic", "nearest_reference_frame", "d_g", "ratio_xstudy", "authentic_xstudy"])
            for j, (p, _) in enumerate(syn):
                w.writerow([p, ref_items[k["istar"][j]][0], k["d_g"][j], k["ratio"][j], bool(k["auth_xs"][j])])
        cnt = {}
        for j in range(len(syn)):
            s = ref_items[k["istar"][j]][1]
            cnt[s] = cnt.get(s, 0) + 1
        n_ref = len({s for _, s in ref_items})
        print("  reference studies most often nearest: " + ", ".join(
            "{} ({:.1f}%, uniform {:.2f}%)".format(s, 100 * c / len(syn), 100 / n_ref)
            for s, c in sorted(cnt.items(), key=lambda t: -t[1])[:5]))
        order = np.argsort(k["ratio"])[:args.top_k]
        tiles = []
        for j in order:
            print("  {:<40} -> {:<32} ratio {:.3f}".format(
                os.path.relpath(syn[j][0], args.synthetic),
                os.path.relpath(ref_items[k["istar"][j]][0], args.real), k["ratio"][j]))
            g = Image.open(syn[j][0]).convert("RGB")
            r = Image.open(ref_items[k["istar"][j]][0]).convert("RGB").resize(g.size)
            t = Image.new("RGB", (g.width * 2, g.height + 24), "black")
            t.paste(g, (0, 24))
            t.paste(r, (g.width, 24))
            ImageDraw.Draw(t).text((6, 5), "synthetic {}  |  nearest {} {}   ratio {:.3f}".format(
                os.path.relpath(syn[j][0], args.synthetic), ref_label,
                os.path.relpath(ref_items[k["istar"][j]][0], args.real), k["ratio"][j]), fill="white")
            tiles.append(np.asarray(t))
        if tiles:
            Image.fromarray(np.concatenate(tiles, 0)).save(
                os.path.join(out, "most_suspicious_{}.png".format(space.lower())))
    print("\nsaved:", out)


if __name__ == "__main__":
    main()
