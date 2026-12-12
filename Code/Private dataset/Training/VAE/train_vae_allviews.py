"""VAE fine-tuning on All_views with MSE + a single-VGG-channel perceptual loss.

Structured like train_vae_echonet.py (EchoNet), minus the adversarial half.
Both use the same ch-45 perceptual term; the differences here are:

  DATA     All_views (556x400 PNG frames per study) instead of EchoNet.
           Studies sorted by name: the first 191 are TRAIN, the next 41 VALIDATION.
           That matches the split used for the authenticity and classifier tests, so a
           model trained here can be evaluated against those without leakage.

  LOSS     MSE + w * (squared error of ONE VGG16 relu1_2 channel, default 45).
           No discriminator, no LPIPS network. Channel 45 carries the largest share of the
           stock autoencoder's relu1_2 error (0.569, rank 1 of 64, measured on All_views)
           and responds to speckle rather than edges.

           SCALE, measured on this data: the ch-45 term sits around 0.5-1.6 while pixel MSE
           sits around 0.017, so at --perc-weight 1.0 the perceptual term is ~30-90x the
           pixel term. Deliberate if texture is the goal; if reconstructions drift in
           brightness or geometry, lower --perc-weight first. 0.05 puts the two terms at
           roughly the balance LPIPS gave.

  SIZE     --size resizes to size x size (bicubic by default), so any multiple of 8 works.
           512 is the intended setting and matches how lpips_AE was trained on this data.
           This resize is NOT exactly invertible (unlike nearest x N), so returning to
           native for evaluation costs a little; the baseline row printed at startup
           already includes that cost, which is what keeps epochs comparable.

The encoder is frozen by default, so the latent space stays the stock SVD one and anything
already trained against it remains valid. --train-encoder gives that up.

    python train_vae_allviews.py --size 512 --epochs 70
    python train_vae_allviews.py --size 512 --perc-weight 0.05
    python train_vae_allviews.py --resume
"""
import argparse
import glob
import os
import re
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import warnings

warnings.filterwarnings("ignore")
from torch.utils.data import Dataset, DataLoader
from torchvision import models
from diffusers import AutoencoderKLTemporalDecoder

cv2.setNumThreads(0)
ALLVIEWS = r"C:\Users\Arash\All_views"
N_TRAIN, N_VAL = 191, 41
NATIVE_W, NATIVE_H = 556, 400
INTERP = {"bicubic": cv2.INTER_CUBIC, "bilinear": cv2.INTER_LINEAR,
          "nearest": cv2.INTER_NEAREST, "area": cv2.INTER_AREA}


def studies():
    s = sorted(d for d in os.listdir(ALLVIEWS) if os.path.isdir(os.path.join(ALLVIEWS, d)))
    return s[:N_TRAIN], s[N_TRAIN:N_TRAIN + N_VAL]


def frame_paths(study):
    p = os.path.join(ALLVIEWS, study)
    return [os.path.join(p, f) for f in sorted(os.listdir(p))
            if f.lower().endswith((".png", ".jpg", ".jpeg"))]


class AllViewsFrames(Dataset):
    """k randomly chosen frames per study, redrawn every epoch.

    An epoch is len(studies) * k samples, and because the frame is picked at __getitem__
    time the selection differs each epoch -- so a small k still sees the whole study over
    training, unlike a fixed stride which shows the same frames forever.

    Set k <= 0 to fall back to deterministic striding (every --stride-th frame).
    """

    def __init__(self, names, size, interp, per_study, stride):
        self.size, self.interp = size, interp
        self.per_study = per_study
        self.paths = {s: frame_paths(s) for s in names}      # listed once, not per epoch
        self.names = [s for s in names if self.paths[s]]
        if per_study > 0:
            self.items = None
        else:
            self.items = [p for s in self.names for p in self.paths[s][::stride]]

    def __len__(self):
        return len(self.names) * self.per_study if self.items is None else len(self.items)

    def _pick(self, i):
        if self.items is not None:
            return self.items[i]
        fs = self.paths[self.names[i // self.per_study]]
        # torch's RNG, not numpy's: DataLoader reseeds torch per worker but leaves numpy
        # identical across workers, which would make every worker draw the same frames.
        return fs[int(torch.randint(len(fs), (1,)).item())]

    def __getitem__(self, i):
        g = cv2.imread(self._pick(i), cv2.IMREAD_GRAYSCALE)
        if g is None:
            g = np.zeros((NATIVE_H, NATIVE_W), np.uint8)
        g = cv2.resize(g, (self.size, self.size), interpolation=self.interp).astype(np.float32)
        t = torch.from_numpy(g / 127.5 - 1.0)
        return t.unsqueeze(0).repeat(3, 1, 1)


class VGGChannel(nn.Module):
    """VGG16 relu1_2 (features[0:4]) -- LPIPS' slice1. Inputs in [-1,1], no ImageNet
    normalisation, matching how the perceptual loss was fed in VAE.ipynb."""

    def __init__(self, channel):
        super().__init__()
        f = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).eval().features
        self.slice1 = nn.Sequential(*[f[i] for i in range(4)])
        for p in self.parameters():
            p.requires_grad_(False)
        self.channel = channel

    def forward(self, a, b):
        fa, fb = self.slice1(a), self.slice1(b)
        if self.channel is None or self.channel < 0:
            return ((fa - fb) ** 2).mean()
        return ((fa[:, self.channel] - fb[:, self.channel]) ** 2).mean()


def hf_band(a):
    return a - cv2.GaussianBlur(a, (0, 0), 2.0)


def hf_abs(a):
    f = np.abs(np.fft.fftshift(np.fft.fft2(a))) ** 2
    h, w = a.shape
    yy, xx = np.ogrid[:h, :w]
    r = np.hypot(yy - h / 2, xx - w / 2) / (min(h, w) / 2)
    return f[r > 0.5].sum() / (h * w)


def roundtrip(vae, g_native, size, interp, device):
    """native 556x400 -> size x size -> VAE -> back to native. Returns 0..255 float."""
    dt = next(vae.parameters()).dtype
    up = cv2.resize(g_native, (size, size), interpolation=interp).astype(np.float32)
    t = torch.from_numpy(up / 127.5 - 1.0).to(device, dtype=dt)
    t = t.unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1)
    r = vae.decode(vae.encode(t).latent_dist.mode(), num_frames=1).sample.clamp(-1, 1)
    out = (r[0].float().cpu().numpy().mean(0) + 1) * 127.5
    return cv2.resize(out, (NATIVE_W, NATIVE_H), interpolation=interp)


@torch.no_grad()
def evaluate(vae, frames, device, size, interp, perc):
    """Always scored at native 556x400 so results are comparable across --size."""
    ps, hc, hp, hr, pc = [], [], [], [], []
    dt = next(vae.parameters()).dtype
    for g in frames:
        small = roundtrip(vae, g, size, interp, device)
        m = np.mean((g - small) ** 2)
        ps.append(99.0 if m < 1e-12 else 10 * np.log10(255.0 ** 2 / m))
        hc.append(np.corrcoef(hf_band(g).ravel(), hf_band(small).ravel())[0, 1])
        hp.append(hf_abs(small)); hr.append(hf_abs(g))
        a = torch.from_numpy((g / 127.5 - 1).astype(np.float32)).to(device, dtype=dt)
        b = torch.from_numpy((small / 127.5 - 1).astype(np.float32)).to(device, dtype=dt)
        pc.append(perc(a.unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1),
                       b.unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1)).item())
    return (float(np.mean(ps)), float(np.mean(hc)),
            float(100 * np.mean(hp) / np.mean(hr)), float(np.mean(pc)))


@torch.no_grad()
def fp16_health(vae, frames, device, size, interp, n=4):
    """Score a copy of the model in float16 -- the dtype the pipeline actually deploys.

    Decoder weights drift upward during training. In fp32 that is invisible; eventually the
    intermediate activations exceed fp16 range and every output turns non-finite. The eval
    below ran in fp32 only, so a run could reach its best fp32 PSNR while being unusable as
    deployed -- which is exactly what happened to the 120-epoch run (fp32 31.10 dB, fp16
    non-finite on every frame). Returns (psnr, n_nonfinite).
    """
    import copy
    v16 = copy.deepcopy(vae).half().to(device).eval()
    ps, bad = [], 0
    for g in frames[:n]:
        up = cv2.resize(g, (size, size), interpolation=interp).astype(np.float32)
        t = torch.from_numpy(up / 127.5 - 1.0).to(device, torch.float16)
        t = t.unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1)
        r = v16.decode(v16.encode(t).latent_dist.mode(), num_frames=1).sample
        if not torch.isfinite(r).all():
            bad += 1
        out = (r[0].float().clamp(-1, 1).cpu().numpy().mean(0) + 1) * 127.5
        out = cv2.resize(out, (NATIVE_W, NATIVE_H), interpolation=interp)
        m = np.mean((g - out) ** 2)
        ps.append(99.0 if m < 1e-12 else 10 * np.log10(255.0 ** 2 / m))
    del v16
    torch.cuda.empty_cache()
    return float(np.mean(ps)), bad


def max_abs_weight(vae):
    return max(float(q.detach().abs().max()) for q in vae.parameters() if q.requires_grad)

def save_visuals(vae, frames, device, size, interp, out_dir, epoch, n_show=5):
    """real / reconstruction / |error| at native resolution, plus magnified crops.

    The crops are the point: a perceptual loss can raise high-frequency POWER while high
    frequency CORRELATION falls -- texture in the wrong places. A full-frame thumbnail hides
    that; a 80px crop does not.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    n = min(n_show, len(frames))
    reals, recs = [], []
    with torch.no_grad():
        for g in frames[:n]:
            recs.append(roundtrip(vae, g, size, interp, device))
            reals.append(g)

    fig, axes = plt.subplots(4, n, figsize=(2.6 * n, 9.4))
    axes = np.atleast_2d(axes)
    cy, cx, cs = NATIVE_H // 2, NATIVE_W // 2, 80
    for c in range(n):
        d = np.abs(reals[c] - recs[c])
        m = np.mean((reals[c] - recs[c]) ** 2)
        ps = 99.0 if m < 1e-12 else 10 * np.log10(255.0 ** 2 / m)
        axes[0, c].imshow(reals[c], cmap="gray", vmin=0, vmax=255)
        axes[0, c].set_title("real", fontsize=8)
        axes[1, c].imshow(recs[c], cmap="gray", vmin=0, vmax=255)
        axes[1, c].set_title("{:.1f} dB".format(ps), fontsize=8)
        axes[2, c].imshow(d, cmap="magma", vmin=0, vmax=40)
        axes[2, c].set_title("MAE {:.1f}".format(d.mean()), fontsize=8)
        crop = np.concatenate([reals[c][cy:cy + cs, cx:cx + cs],
                               recs[c][cy:cy + cs, cx:cx + cs]], axis=1)
        axes[3, c].imshow(crop, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        axes[3, c].set_title("crop: real | recon", fontsize=8)
        for r in range(4):
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
    plt.suptitle("epoch {} -- All_views, scored at {}x{}".format(epoch, NATIVE_W, NATIVE_H),
                 fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "epoch_{:03d}.png".format(epoch)), dpi=110)
    plt.close()


def prune_checkpoints(ck_dir, keep_last):
    """state_epoch_*.pth carry the optimizer and are only needed to resume; the small
    vae_epoch_*.pth are always kept."""
    if keep_last <= 0:
        return
    cks = [(int(re.search(r"state_epoch_(\d+)", f).group(1)), f)
           for f in os.listdir(ck_dir) if f.startswith("state_epoch_")]
    for _, f in sorted(cks)[:-keep_last]:
        try:
            os.remove(os.path.join(ck_dir, f))
        except OSError:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=512, help="VAE input size (square); multiple of 8")
    ap.add_argument("--resample", default="bicubic", choices=sorted(INTERP))
    ap.add_argument("--vgg-channel", type=int, default=45,
                    help="relu1_2 channel for the perceptual term; -1 = all 64 channels")
    ap.add_argument("--perc-weight", type=float, default=1.0)
    ap.add_argument("--per-study", type=int, default=8, metavar="K",
                    help="K frames per study per epoch, redrawn each epoch. Epoch = 191*K "
                         "samples. 0 = deterministic striding via --stride instead.")
    ap.add_argument("--stride", type=int, default=4,
                    help="only used when --per-study 0: keep every Nth frame")
    ap.add_argument("--out", default=None)
    ap.add_argument("--init", default=None, help="warm start; default = stock SVD VAE")
    ap.add_argument("--epochs", type=int, default=70)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05,
                    help="AdamW decay. The first run used the 0.01 default and the decoder max |w| grew 3.0 to 9.0 over 120 epochs: harmless in fp32, but the activations then overflow fp16, the dtype the pipeline deploys in.")
    ap.add_argument("--clip-grad", type=float, default=1.0,
                    help="max grad-norm; 0 disables. There was no clipping before.")
    ap.add_argument("--fp16-check", action="store_true", default=True,
                    help="score the model in float16 each eval and abort on non-finite output; the old eval ran fp32 only, so a checkpoint unusable as deployed still looked healthy.")
    ap.add_argument("--no-fp16-check", dest="fp16_check", action="store_false")
    ap.add_argument("--train-encoder", action="store_true")
    ap.add_argument("--grad-checkpoint", action="store_true",
                    help="recompute decoder activations in the backward pass instead of "
                         "storing them: ~2-3x less activation memory, ~30%% slower. The "
                         "first thing to try at 512.")
    ap.add_argument("--amp", action="store_true",
                    help="bfloat16 autocast for the forward pass. Roughly halves activation "
                         "memory again. bf16 needs no GradScaler; master weights stay fp32.")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--eval-n", type=int, default=20, help="validation frames scored each eval")
    ap.add_argument("--keep-last", type=int, default=3)
    ap.add_argument("--no-visuals", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    assert args.size % 8 == 0, "--size must be divisible by 8 (the VAE downsamples 8x)"
    interp = INTERP[args.resample]
    out = args.out or (r"C:\Users\Arash\VAE\vae_allviews_ch{}_{}".format(
        args.vgg_channel if args.vgg_channel >= 0 else "all", args.size))
    os.makedirs(os.path.join(out, "checkpoints"), exist_ok=True)
    dev = args.device

    tr_studies, va_studies = studies()
    print("All_views: {} train studies, {} validation studies".format(len(tr_studies), len(va_studies)))
    if len(va_studies) < N_VAL:
        print("  WARNING: only {} validation studies available".format(len(va_studies)))

    vae = AutoencoderKLTemporalDecoder.from_pretrained(
        "stabilityai/stable-video-diffusion-img2vid-xt", subfolder="vae",
        variant="fp16", torch_dtype=torch.float32)
    if args.init:
        sd = torch.load(args.init, map_location="cpu")
        if isinstance(sd, dict) and "vae" in sd:
            sd = sd["vae"]
        if any(k.startswith("module.") for k in sd):
            sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
        vae.load_state_dict(sd, strict=True)
        print("warm start: " + args.init)
    else:
        print("warm start: stock SVD VAE")
    vae = vae.to(dev)

    for p in vae.parameters():
        p.requires_grad = False
    for p in vae.decoder.parameters():
        p.requires_grad = True
    # NOTE: AutoencoderKLTemporalDecoder has no post_quant_conv -- the TemporalDecoder
    # carries its own conv_in, and decoder.* already covers all 63.6M decoder params.
    if args.train_encoder:
        for p in vae.encoder.parameters():
            p.requires_grad = True
        for p in vae.quant_conv.parameters():
            p.requires_grad = True
    gen_params = [p for p in vae.parameters() if p.requires_grad]
    if args.grad_checkpoint:
        vae.enable_gradient_checkpointing()
        print("gradient checkpointing: ON")

    lat = args.size // 8
    print("input {0}x{0} -> latent {1}x{1}x4 = {2} values for {3} native pixels "
          "({4:.1f}x compression)".format(args.size, lat, lat * lat * 4,
                                          NATIVE_W * NATIVE_H,
                                          NATIVE_W * NATIVE_H / (lat * lat * 4)))
    print("training {}: {:.1f} M params".format(
        "encoder+decoder" if args.train_encoder else "decoder only",
        sum(p.numel() for p in gen_params) / 1e6))

    ch = None if args.vgg_channel < 0 else args.vgg_channel
    perc = VGGChannel(ch).to(dev).eval()
    print("loss: MSE + {:g} * VGG16 relu1_2 {}".format(
        args.perc_weight, "all 64 channels" if ch is None else "channel %d" % ch))

    opt = torch.optim.AdamW(gen_params, lr=args.lr, weight_decay=args.weight_decay)

    start_epoch = 0
    if args.resume:
        cks = glob.glob(os.path.join(out, "checkpoints", "state_epoch_*.pth"))
        if cks:
            latest = max(cks, key=lambda p: int(re.search(r"state_epoch_(\d+)", p).group(1)))
            st = torch.load(latest, map_location=dev)
            vae.load_state_dict(st["vae"]); opt.load_state_dict(st["opt"])
            start_epoch = st["epoch"]
            print("resumed from {} (epoch {})".format(latest, start_epoch))

    ds = AllViewsFrames(tr_studies, args.size, interp, args.per_study, args.stride)
    loader = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                        persistent_workers=args.workers > 0, drop_last=True)
    how = ("{} frames/study, resampled each epoch".format(args.per_study)
           if args.per_study > 0 else "stride {}".format(args.stride))
    print("train frames: {:,} per epoch ({})  -> {:,} steps/epoch".format(
        len(ds), how, len(ds) // args.batch))

    eval_frames = []
    for s in va_studies:
        fs = frame_paths(s)
        if fs:
            g = cv2.imread(fs[len(fs) // 2], cv2.IMREAD_GRAYSCALE)
            if g is not None:
                eval_frames.append(g.astype(np.float64))
        if len(eval_frames) >= args.eval_n:
            break
    print("validation frames: {}".format(len(eval_frames)))

    log = os.path.join(out, "training_log.txt")
    vae.eval()
    p0, h0, hp0, l0 = evaluate(vae, eval_frames, dev, args.size, interp, perc)
    print("\nbaseline before training (scored at native {}x{}):".format(NATIVE_W, NATIVE_H))
    print("  PSNR {:.2f}dB  HFcorr {:.3f}  HFpow {:.1f}%  perc {:.4f}\n".format(p0, h0, hp0, l0))

    best = {"psnr": -1.0, "epoch": -1}

    for epoch in range(start_epoch, args.epochs):
        vae.train()
        agg = {"rec": 0.0, "mse": 0.0, "perc": 0.0, "n": 0}
        t0 = time.time()
        for x in loader:
            x = x.to(dev, non_blocking=True)
            # The encoder is frozen and x needs no grad, so its activations are never
            # retained -- only the decoder and VGG contribute to the graph.
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp):
                rec = vae.decode(vae.encode(x).latent_dist.mode(), num_frames=1).sample
                mse = F.mse_loss(rec, x)
                pl = perc(rec, x)
                loss = mse + args.perc_weight * pl

            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.clip_grad > 0:
                torch.nn.utils.clip_grad_norm_(gen_params, args.clip_grad)
            opt.step()

            agg["rec"] += loss.item(); agg["mse"] += mse.item()
            agg["perc"] += pl.item(); agg["n"] += 1

        n = max(agg["n"], 1)
        line = ("Epoch {}: loss {:.4f}  mse {:.5f}  perc {:.4f}  {:.1f}s"
                .format(epoch + 1, agg["rec"] / n, agg["mse"] / n, agg["perc"] / n,
                        time.time() - t0))
        print(line, flush=True)

        if (epoch + 1) % args.eval_every == 0 or epoch == args.epochs - 1:
            vae.eval()
            p, h, hp, l = evaluate(vae, eval_frames, dev, args.size, interp, perc)
            mw = max_abs_weight(vae)
            line += ("  | PSNR {:.2f} HFcorr {:.3f} HFpow {:.1f}% perc {:.4f} maxw {:.2f}"
                     .format(p, h, hp, l, mw))
            if args.fp16_check:
                p16, bad16 = fp16_health(vae, eval_frames, dev, args.size, interp)
                line += "  fp16 {:.2f}".format(p16)
                if bad16:
                    line += "  NON-FINITE {}/4".format(bad16)
                    msg = ("ABORT at epoch {}: non-finite in float16, the dtype the "
                           "generation pipeline loads the VAE in. fp32 PSNR {:.2f} looks "
                           "healthy, so this would have gone unnoticed. max |w| = {:.2f}. "
                           "Raise --weight-decay or lower --lr, and resume from "
                           "vae_best.pth.")
                    print("")
                    print("".join(msg).format(epoch + 1, p, mw), flush=True)
                    with open(log, "a") as f:
                        f.write(line + "   <-- ABORTED (non-finite in fp16)" + chr(10))
                    raise SystemExit(1)
            if p > best["psnr"]:
                best.update(psnr=p, epoch=epoch + 1)
                torch.save(vae.state_dict(),
                           os.path.join(out, "checkpoints", "vae_best.pth"))
                line += "  *best*"
            print("    -> PSNR {:.2f}dB (base {:.2f})  HFcorr {:.3f} (base {:.3f})  "
                  "HFpow {:.1f}% (base {:.1f}%)  perc {:.4f} (base {:.4f})"
                  .format(p, p0, h, h0, hp, hp0, l, l0), flush=True)
            if not args.no_visuals:
                save_visuals(vae, eval_frames, dev, args.size, interp,
                             os.path.join(out, "visualizations"), epoch + 1)

        with open(log, "a") as f:
            f.write(line + "\n")

        torch.save({"vae": vae.state_dict(), "opt": opt.state_dict(), "epoch": epoch + 1},
                   os.path.join(out, "checkpoints", "state_epoch_{}.pth".format(epoch + 1)))
        torch.save(vae.state_dict(),
                   os.path.join(out, "checkpoints", "vae_epoch_{}.pth".format(epoch + 1)))
        prune_checkpoints(os.path.join(out, "checkpoints"), args.keep_last)

    print("\ndone -> " + out)


if __name__ == "__main__":
    main()
