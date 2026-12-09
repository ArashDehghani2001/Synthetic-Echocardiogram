# VAE fine-tuning — EchoNet-Dynamic

`train_vae_echonet.py` fine-tunes the Stable Video Diffusion autoencoder
(`AutoencoderKLTemporalDecoder`) on EchoNet-Dynamic frames with
**MSE + a single-VGG-channel perceptual loss + a PatchGAN discriminator**.

```
rec_loss = MSE(rec, x) + perc_weight * ch45(rec, x)
total    = rec_loss + disc_weight * w_adaptive * g_loss    # once gstep >= --disc-start
```

The perceptual term is the squared error of **channel 45 of VGG16 `relu1_2`**
(`--vgg-channel 45`), the same loss used on the private dataset by
`../../../Private dataset/Training/VAE/train_vae_allviews.py`. It is VGG16
`features[0:4]` — LPIPS' `slice1` — reduced to one channel, fed inputs in [-1, 1]
with no ImageNet normalisation. Channel 45 carries the largest share of the stock
autoencoder's `relu1_2` error (0.569, rank 1 of 64) and responds to speckle rather
than to edges. `--vgg-channel -1` falls back to all 64 channels. The VGG weights
are frozen.

The discriminator uses the hinge loss with the adaptive weighting of Esser et al.
(the gradient-norm ratio between `rec_loss` and `g_loss` at the decoder's last
layer), capped at 1e4. The encoder is frozen unless `--train-encoder` is passed, so
by default the latent space stays the stock SVD one.

`--size` is the resolution the autoencoder sees; **all three runs are scored at
native 112**, so their numbers are directly comparable:

| `--size` | what it is | latent | note |
|---|---|---|---|
| 112 | EchoNet native | 14×14 | no resampling at all |
| 224 | nearest ×2 | 28×28 | exactly invertible back to 112 via 2×2 box, so no resampling loss, at 4× the latent capacity |

Set `ECHONET` at the top of the script to the dataset root (currently
`H:\EchoNet\EchoNet-Dynamic`). Training uses `Split == TRAIN`; the per-epoch
PSNR / HF-correlation / HF-power / ch-45 row is scored on the first 30 `TEST`
videos.

## Environment

```
conda activate arash          # torch 2.4.1, diffusers 0.32.2
```

## Run 1 — 112, perceptual + GAN

```bash
python train_vae_echonet.py \
    --size 112 \
    --vgg-channel 45 --perc-weight 1.0 \
    --epochs 60 \
    --batch 32 \
    --lr 1e-5 \
    --disc-lr 2e-5 \
    --disc-start 2000 \
    --disc-weight 0.5 \
    --disc-layers 2 \
    --out ./vae_ch45_gan_112
```

## Run 2 — 224, perceptual only (no GAN)

The discriminator is gated purely by `gstep >= --disc-start`, so pushing
`--disc-start` past the run's total step count disables the adversarial half
entirely. At `--batch 32` this run is 933 steps/epoch × 60 epochs ≈ 56k steps, so
`10000000` leaves `g` and `d` at exactly 0 for the whole run.

```bash
python train_vae_echonet.py \
    --size 224 \
    --vgg-channel 45 --perc-weight 1.0 \
    --epochs 60 \
    --batch 32 \
    --lr 1e-5 \
    --disc-start 10000000 \
    --out ./vae_ch45_perc_224
```

## Run 3 — 224, perceptual + GAN

```bash
python train_vae_echonet.py \
    --size 224 \
    --vgg-channel 45 --perc-weight 1.0 \
    --epochs 60 \
    --batch 32 \
    --lr 1e-5 \
    --disc-lr 2e-5 \
    --disc-start 2000 \
    --disc-weight 0.5 \
    --disc-layers 2 \
    --out ./vae_ch45_gan_224
```

Any run resumes from its own latest checkpoint with `--resume` added to the same
command line, `--out` unchanged.

## Notes

* **These commands do not reproduce the existing checkpoints.** `vae_gan_112`,
  `vae_mseperc_224` and `vae_gan_224` were trained with the *previous* version of
  this script, whose perceptual term was full LPIPS (`lpips.LPIPS(net="vgg")`), not
  ch-45. This version matches what the paper describes; the checkpoints on disk do
  not, so the three runs above have to be executed to get ch-45 weights. Output
  directories are named `vae_ch45_*` so they cannot overwrite the LPIPS runs.
* **Loss scale.** On EchoNet the ch-45 term sits around 0.3–0.5 while pixel MSE
  sits around 0.01, so at `--perc-weight 1.0` the perceptual term dominates by
  ~30–50×, as it does on the private dataset. That is deliberate when texture is
  the objective. Lower `--perc-weight` first if reconstructions drift in brightness
  or geometry.
* **Per-epoch log line** now breaks out both terms:
  `Epoch N: rec … mse … perc … g … d … adaptive_w … step … Ns`, so the balance
  between the pixel and perceptual halves is visible while the run proceeds.
* **Latent capacity, not training length, was the binding constraint** in the LPIPS
  sweeps: native 112 scored PSNR 23.00 dB / LPIPS 0.3356, versus 27.00 / 0.1478 at
  cubic-256 and 25.75 / 0.1805 at nearest-224. Those LPIPS figures are the earlier
  measurements and are reported as a metric, not as the training objective.
* The EchoNet video model (`../SVD/`) loads `./vae_gan.pth`, a decoder state dict
  exported from the **LPIPS** `vae_gan_224` run. Retraining with ch-45 means
  re-exporting that file if the video model is to use the new decoder.
