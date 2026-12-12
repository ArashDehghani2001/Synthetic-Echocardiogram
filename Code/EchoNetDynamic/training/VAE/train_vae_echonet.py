"""VAE + PatchGAN training at native EchoNet resolution (112), no latent-space constraint.

  LOSS     MSE + --perc-weight * (squared error of ONE VGG16 relu1_2 channel, default 45),
           plus the PatchGAN term once gstep >= --disc-start.

           This replaces the LPIPS term the original version of this script used, so it
           matches the perceptual loss measured and applied on the private dataset
           (train_vae_allviews.py). Channel 45 carries the largest share of the stock
           autoencoder's relu1_2 error (0.569, rank 1 of 64, measured on All_views) and
           responds to speckle rather than to edges.

           NOTE: the vae_gan_112 / vae_mseperc_224 / vae_gan_224 checkpoints were trained
           with LPIPS, i.e. with the PREVIOUS version of this file. This version does not
           reproduce them -- it needs its own runs.

           SCALE: on EchoNet the ch-45 term sits around 0.3-0.5 while pixel MSE sits around
           0.01, so at --perc-weight 1.0 the perceptual term dominates by ~30-50x. That is
           deliberate when texture is the objective; lower --perc-weight first if
           reconstructions drift in brightness or geometry.

Freed from having to match lpips_AE's latent space, this trains at 112 directly -- no
upsampling, no interpolation artifacts, and 1/5 the pixels of 256.

  IMPORTANT TRADE-OFF, measured on this data:
    the VAE downsamples 8x, so 112 -> a 14x14 latent (784 values for 12,544 pixels).
    Feeding native 112 scored PSNR 23.00 dB / LPIPS 0.3356, versus 27.00 / 0.1478 at
    cubic-256 and 25.75 / 0.1805 at nearest-224. Latent capacity, not training length,
    was the binding constraint in every sweep.

  --size lets you test that directly. 112 = native. 224 = nearest x2 (EXACTLY invertible
  back to 112 via 2x2 box, so no resampling loss) at 4x the latent capacity. Both output
  112 in the end, so their metrics are directly comparable.

Anything trained here has a NEW latent space, so the DDPM and SVD must be retrained
against it. That is already implied by dropping the lpips_AE constraint.

    python train_vae_echonet.py --size 112 --epochs 100
    python train_vae_echonet.py --size 224 --epochs 100      # 4x latent, still 112 out
    python train_vae_echonet.py --resume
"""
import argparse
import glob
import os
import re
import time

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import warnings
warnings.filterwarnings("ignore")
from torch.utils.data import Dataset, DataLoader
from diffusers import AutoencoderKLTemporalDecoder

cv2.setNumThreads(0)
ECHONET = r"H:\EchoNet\EchoNet-Dynamic"
NATIVE = 112


def up_nearest(a, f):
    return np.repeat(np.repeat(a, f, axis=0), f, axis=1)


def down_box(a, f):
    h, w = a.shape
    return a.reshape(h // f, f, w // f, f).mean(axis=(1, 3))


class EchoFrames(Dataset):
    """One random native-112 frame per video, optionally nearest-upsampled by an integer
    factor. Nearest (not cubic) because block-average inverts it exactly -- so the model is
    never asked to reproduce interpolation artifacts, and the 112 output is recovered
    losslessly."""

    def __init__(self, split, size, max_videos=None):
        fl = pd.read_csv(os.path.join(ECHONET, "FileList.csv"))
        fl = fl[fl.Split == split]
        if max_videos:
            fl = fl.iloc[:max_videos]
        self.names = fl.FileName.astype(str).tolist()
        self.counts = fl.NumberOfFrames.to_numpy().astype(np.int64)
        assert size % NATIVE == 0, "size must be an integer multiple of 112"
        self.factor = size // NATIVE

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        stem = self.names[i]
        stem = stem[:-4] if stem.endswith(".avi") else stem
        cap = cv2.VideoCapture(os.path.join(ECHONET, "Videos", stem + ".avi"))
        n = max(int(self.counts[i]), 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(np.random.randint(0, n)))
        ok, fr = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, fr = cap.read()
        cap.release()
        if not ok:
            fr = np.zeros((NATIVE, NATIVE, 3), np.uint8)
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float64)
        if self.factor > 1:
            g = up_nearest(g, self.factor)
        t = torch.from_numpy((g / 127.5 - 1.0).astype(np.float32))
        return t.unsqueeze(0).repeat(3, 1, 1)


class NLayerDiscriminator(nn.Module):
    """PatchGAN. n_layers sets the receptive field: 1 -> 16px, 2 -> 34px, 3 -> 70px.
    At 112 a 70px patch is most of the frame, which defeats the point of judging texture
    locally, so the default here is 2."""

    def __init__(self, in_ch=3, ndf=64, n_layers=2):
        super().__init__()
        seq = [nn.Conv2d(in_ch, ndf, 4, 2, 1), nn.LeakyReLU(0.2, True)]
        mult = 1
        for n in range(1, n_layers + 1):
            prev, mult = mult, min(2 ** n, 8)
            stride = 2 if n < n_layers else 1
            seq += [nn.Conv2d(ndf * prev, ndf * mult, 4, stride, 1, bias=False),
                    nn.BatchNorm2d(ndf * mult), nn.LeakyReLU(0.2, True)]
        seq += [nn.Conv2d(ndf * mult, 1, 4, 1, 1)]
        self.main = nn.Sequential(*seq)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Conv2d):
            nn.init.normal_(m.weight, 0.0, 0.02)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.normal_(m.weight, 1.0, 0.02)
            nn.init.constant_(m.bias, 0)

    def forward(self, x):
        return self.main(x)


class VGGChannel(nn.Module):
    """VGG16 relu1_2 (features[0:4]) -- LPIPS' slice1, but ONE channel instead of the
    full learned-linear stack. Inputs in [-1,1], 3 channels, no ImageNet normalisation,
    matching how the perceptual loss was fed in VAE.ipynb and in train_vae_allviews.py.

    Channel 45 is a speckle detector: it carries the largest share of the stock
    autoencoder's relu1_2 error (0.569, rank 1 of 64, measured on All_views) and responds
    to texture rather than to edges, which is the right target for ultrasound. channel=-1
    falls back to all 64 channels.
    """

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


def hinge_d_loss(real, fake):
    return 0.5 * (torch.mean(F.relu(1.0 - real)) + torch.mean(F.relu(1.0 + fake)))


def adaptive_weight(rec_loss, g_loss, last_layer, max_w=1e4):
    rg = torch.autograd.grad(rec_loss, last_layer, retain_graph=True)[0]
    gg = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
    w = torch.norm(rg) / (torch.norm(gg) + 1e-4)
    return torch.clamp(w, 0.0, max_w).detach()


def hf_band(a):
    return a - cv2.GaussianBlur(a, (0, 0), 2.0)


def hf_abs(a):
    f = np.abs(np.fft.fftshift(np.fft.fft2(a))) ** 2
    h, w = a.shape
    yy, xx = np.ogrid[:h, :w]
    r = np.hypot(yy - h / 2, xx - w / 2) / (min(h, w) / 2)
    return f[r > 0.5].sum() / (h * w)


@torch.no_grad()
def evaluate(vae, frames, device, loss_fn, factor):
    """Always scored at native 112 so results are comparable across --size."""
    dt = next(vae.parameters()).dtype
    ps, hc, hp, hr, lp = [], [], [], [], []
    for g in frames:
        inp = up_nearest(g, factor) if factor > 1 else g
        t = torch.from_numpy((inp / 127.5 - 1).astype(np.float32)).to(device, dtype=dt)
        t = t.unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1)
        r = vae.decode(vae.encode(t).latent_dist.mode(), num_frames=1).sample.clamp(-1, 1)
        out = (r[0].float().cpu().numpy().mean(0) + 1) * 127.5
        small = down_box(out, factor) if factor > 1 else out
        m = np.mean((g - small) ** 2)
        ps.append(99.0 if m < 1e-12 else 10 * np.log10(255.0 ** 2 / m))
        hc.append(np.corrcoef(hf_band(g).ravel(), hf_band(small).ravel())[0, 1])
        hp.append(hf_abs(small)); hr.append(hf_abs(g))
        a = torch.from_numpy((g / 127.5 - 1).astype(np.float32)).to(device)
        b = torch.from_numpy((small / 127.5 - 1).astype(np.float32)).to(device)
        lp.append(loss_fn(a.unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1),
                          b.unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1)).item())
    return (float(np.mean(ps)), float(np.mean(hc)),
            float(100 * np.mean(hp) / np.mean(hr)), float(np.mean(lp)))


def save_visuals(vae, frames, device, factor, out_dir, epoch, n_show=5):
    """real / reconstruction / |error| at native 112, plus magnified crops.

    The crops are the point: the GAN failure mode is INVENTED texture -- plausible speckle
    in the wrong places, which raises HF power while HF corr falls. That is visible when
    magnified and essentially invisible in a small full-frame preview.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    dt = next(vae.parameters()).dtype
    n = min(n_show, len(frames))
    reals, recs = [], []
    with torch.no_grad():
        for g in frames[:n]:
            inp = up_nearest(g, factor) if factor > 1 else g
            t = torch.from_numpy((inp / 127.5 - 1).astype(np.float32)).to(device, dtype=dt)
            t = t.unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1)
            r = vae.decode(vae.encode(t).latent_dist.mode(), num_frames=1).sample.clamp(-1, 1)
            out = (r[0].float().cpu().numpy().mean(0) + 1) * 127.5
            recs.append(down_box(out, factor) if factor > 1 else out)
            reals.append(g)

    fig, axes = plt.subplots(3, n, figsize=(2.2 * n, 7.0))
    axes = np.atleast_2d(axes)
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
        for r_i in range(3):
            axes[r_i, c].axis("off")
    plt.suptitle("epoch {} -- real / recon / |error| (shared 0-40)".format(epoch), fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "epoch_{:04d}.png".format(epoch)), dpi=100)
    plt.close(fig)

    cy = cx = 40
    S = 45
    fig, axes = plt.subplots(2, n, figsize=(2.4 * n, 5.2))
    axes = np.atleast_2d(axes)
    for c in range(n):
        axes[0, c].imshow(reals[c][cy:cy+S, cx:cx+S], cmap="gray", vmin=0, vmax=255,
                          interpolation="nearest")
        axes[0, c].set_title("real", fontsize=8)
        axes[1, c].imshow(recs[c][cy:cy+S, cx:cx+S], cmap="gray", vmin=0, vmax=255,
                          interpolation="nearest")
        axes[1, c].set_title("recon", fontsize=8)
        for r_i in range(2):
            axes[r_i, c].axis("off")
    plt.suptitle("epoch {} -- magnified {}x{} crop (check for INVENTED speckle)"
                 .format(epoch, S, S), fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "epoch_{:04d}_crop.png".format(epoch)), dpi=100)
    plt.close(fig)


def prune_checkpoints(ck_dir, keep_last):
    """gan_epoch_*.pth are ~900 MB each (model + disc + both optimizers) and only the most
    recent is needed to resume. The small vae_epoch_*.pth are always kept."""
    if keep_last <= 0:
        return
    import re as _re
    cks = [(int(_re.search(r"gan_epoch_(\d+)", f).group(1)), f)
           for f in os.listdir(ck_dir) if f.startswith("gan_epoch_")]
    for _, f in sorted(cks)[:-keep_last]:
        try:
            os.remove(os.path.join(ck_dir, f))
        except OSError:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=224,
                    help="VAE input size; must be a multiple of 112. 112=native, 224=nearest x2")
    ap.add_argument("--out", default=None)
    ap.add_argument("--init", default=None,
                    help="warm-start decoder; default = stock SVD VAE")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=None, help="default 8 at 224; 32 at 112")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--vgg-channel", type=int, default=45,
                    help="relu1_2 channel for the perceptual term; -1 = all 64 channels")
    ap.add_argument("--perc-weight", type=float, default=1.0,
                    help="weight on the ch-45 term. On EchoNet the term is ~0.3-0.5 while "
                         "pixel MSE is ~0.01, so 1.0 makes it dominate; lower this first "
                         "if reconstructions drift in brightness or geometry")
    ap.add_argument("--disc-lr", type=float, default=2e-4)
    ap.add_argument("--disc-start", type=int, default=2000)
    ap.add_argument("--disc-weight", type=float, default=0.5)
    ap.add_argument("--disc-layers", type=int, default=2)
    ap.add_argument("--train-encoder", action="store_true",
                    help="also train the encoder -- valid now that the latent space is free, "
                         "and the 14x14 latent at size=112 is the main bottleneck")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--keep-last", type=int, default=3,
                    help="how many full gan_epoch_*.pth (~900MB each) to keep; 0 = keep all")
    ap.add_argument("--no-visuals", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if args.batch is None:
        args.batch = 8 if args.size == 224 else 32

    assert args.size % NATIVE == 0, "--size must be a multiple of 112"
    factor = args.size // NATIVE
    out = args.out or (r"C:\Users\Arash\VAE\vae_gan_" + str(args.size))
    os.makedirs(os.path.join(out, "checkpoints"), exist_ok=True)
    dev = args.device

    vae = AutoencoderKLTemporalDecoder.from_pretrained(
        "stabilityai/stable-video-diffusion-img2vid-xt", subfolder="vae",
        variant="fp16", torch_dtype=torch.float32)
    if args.init:
        sd = torch.load(args.init, map_location="cpu")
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

    lat = args.size // 8
    print("input {0}x{0} -> latent {1}x{1}x4 = {2} values for {3} real pixels "
          "({4:.1f}x compression)".format(args.size, lat, lat * lat * 4,
                                          NATIVE * NATIVE, NATIVE * NATIVE / (lat * lat * 4)))
    print("training {}: {:.1f} M params".format(
        "encoder+decoder" if args.train_encoder else "decoder only",
        sum(p.numel() for p in gen_params) / 1e6))

    disc = NLayerDiscriminator(3, 64, args.disc_layers).to(dev)
    rf = {1: 16, 2: 34, 3: 70}.get(args.disc_layers, "?")
    print("discriminator: {:.2f} M params, ~{}px receptive field".format(
        sum(p.numel() for p in disc.parameters()) / 1e6, rf))

    opt_g = torch.optim.AdamW(gen_params, lr=args.lr, betas=(0.5, 0.9))
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.disc_lr, betas=(0.5, 0.9))

    start_epoch, gstep = 0, 0
    if args.resume:
        cks = glob.glob(os.path.join(out, "checkpoints", "gan_epoch_*.pth"))
        if cks:
            latest = max(cks, key=lambda p: int(re.search(r"gan_epoch_(\d+)", p).group(1)))
            st = torch.load(latest, map_location=dev)
            vae.load_state_dict(st["vae"]); disc.load_state_dict(st["disc"])
            opt_g.load_state_dict(st["opt_g"]); opt_d.load_state_dict(st["opt_d"])
            start_epoch, gstep = st["epoch"], st["gstep"]
            print("resumed from {} (epoch {})".format(latest, start_epoch))

    ch = None if args.vgg_channel < 0 else args.vgg_channel
    perc = VGGChannel(ch).to(dev).eval()
    print("loss: MSE + {:g} * VGG16 relu1_2 {}".format(
        args.perc_weight, "all 64 channels" if ch is None else "channel %d" % ch))
    loader = DataLoader(EchoFrames("TRAIN", args.size), batch_size=args.batch, shuffle=True,
                        num_workers=args.workers, persistent_workers=args.workers > 0,
                        drop_last=True)

    fl = pd.read_csv(os.path.join(ECHONET, "FileList.csv"))
    eval_frames = []
    for stem in fl[fl.Split == "VAL"].FileName.astype(str).head(30):
        stem = stem[:-4] if stem.endswith(".avi") else stem
        cap = cv2.VideoCapture(os.path.join(ECHONET, "Videos", stem + ".avi"))
        ok, fr = cap.read(); cap.release()
        if ok:
            eval_frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float64))

    log = os.path.join(out, "training_log.txt")
    vae.eval()
    p0, h0, hp0, l0 = evaluate(vae, eval_frames, dev, perc, factor)
    print("\nbaseline before training (scored at native 112):")
    print("  PSNR {:.2f}dB  HFcorr {:.3f}  HFpow {:.1f}%  perc {:.4f}\n"
          .format(p0, h0, hp0, l0))

    last_layer = vae.decoder.conv_out.weight
    for epoch in range(start_epoch, args.epochs):
        vae.train(); disc.train()
        agg = {"rec": 0.0, "mse": 0.0, "perc": 0.0, "g": 0.0, "d": 0.0, "w": 0.0, "n": 0}
        t0 = time.time()
        for x in loader: 
            x = x.to(dev, non_blocking=True)
            rec = vae.decode(vae.encode(x).latent_dist.mode(), num_frames=1).sample
            mse = F.mse_loss(rec, x)
            pl = perc(rec, x)
            rec_loss = mse + args.perc_weight * pl

            if gstep >= args.disc_start:
                g_loss = -torch.mean(disc(rec))
                try:
                    w = adaptive_weight(rec_loss, g_loss, last_layer)
                except RuntimeError:
                    w = torch.tensor(0.0, device=dev)
                total = rec_loss + args.disc_weight * w * g_loss
            else:
                g_loss = torch.tensor(0.0, device=dev)
                w = torch.tensor(0.0, device=dev)
                total = rec_loss

            opt_g.zero_grad(set_to_none=True)
            total.backward()
            opt_g.step()

            if gstep >= args.disc_start:
                d_loss = hinge_d_loss(disc(x), disc(rec.detach()))
                opt_d.zero_grad(set_to_none=True)
                d_loss.backward()
                opt_d.step()
            else:
                d_loss = torch.tensor(0.0, device=dev)

            agg["rec"] += rec_loss.item(); agg["g"] += g_loss.item()
            agg["mse"] += mse.item(); agg["perc"] += pl.item()
            agg["d"] += d_loss.item(); agg["w"] += float(w); agg["n"] += 1
            gstep += 1

        n = max(agg["n"], 1)
        line = ("Epoch {}: rec {:.4f}  mse {:.5f}  perc {:.4f}  g {:.4f}  d {:.4f}  "
                "adaptive_w {:.3f}  step {}  {:.1f}s"
                .format(epoch + 1, agg["rec"] / n, agg["mse"] / n, agg["perc"] / n,
                        agg["g"] / n, agg["d"] / n,
                        agg["w"] / n, gstep, time.time() - t0))
        print(line, flush=True)

        if (epoch + 1) % args.eval_every == 0 or epoch == args.epochs - 1:
            vae.eval()
            p, h, hp, l = evaluate(vae, eval_frames, dev, perc, factor)
            line += ("  | PSNR {:.2f} HFcorr {:.3f} HFpow {:.1f}% perc {:.4f}"
                     .format(p, h, hp, l))
            print("    -> PSNR {:.2f}dB (base {:.2f})  HFcorr {:.3f} (base {:.3f})  "
                  "HFpow {:.1f}% (base {:.1f}%)  perc {:.4f} (base {:.4f})"
                  .format(p, p0, h, h0, hp, hp0, l, l0), flush=True)
            if not args.no_visuals:
                save_visuals(vae, eval_frames, dev, factor,
                             os.path.join(out, "visualizations"), epoch + 1)

        with open(log, "a") as f:
            f.write(line + "\n")

        torch.save({"vae": vae.state_dict(), "disc": disc.state_dict(),
                    "opt_g": opt_g.state_dict(), "opt_d": opt_d.state_dict(),
                    "epoch": epoch + 1, "gstep": gstep},
                   os.path.join(out, "checkpoints", "gan_epoch_{}.pth".format(epoch + 1)))
        torch.save(vae.state_dict(),
                   os.path.join(out, "checkpoints", "vae_epoch_{}.pth".format(epoch + 1)))
        prune_checkpoints(os.path.join(out, "checkpoints"), args.keep_last)

    print("\ndone -> " + out)


if __name__ == "__main__":
    main()
