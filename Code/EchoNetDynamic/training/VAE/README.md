# VAE fine-tuning — EchoNet-Dynamic

`train_vae_echonet.py` fine-tunes the Stable Video Diffusion autoencoder
(`AutoencoderKLTemporalDecoder`) on EchoNet-Dynamic frames with **MSE + a
single-VGG-channel perceptual loss + a PatchGAN discriminator**.

```
rec_loss = MSE(rec, x) + perc_weight * ch45(rec, x)
total    = rec_loss + disc_weight * w_adaptive * g_loss    # once gstep >= --disc-start
```

The perceptual term is the squared error of **channel 45 of VGG16 `relu1_2`**, the
same loss the private dataset uses (see
`../../../Private dataset/Training/VAE/README.md`). The discriminator uses the hinge
loss with the adaptive weighting of Esser et al. — the gradient-norm ratio between
`rec_loss` and `g_loss` at the decoder's last layer, capped at 1e4. The encoder is
frozen unless `--train-encoder` is passed, so by default the latent space stays the
stock SVD one.

`--size` is the resolution the autoencoder sees; **all runs are scored at native
112**, so their numbers are directly comparable.

| `--size` | what it is | latent |
|---|---|---|
| 112 | EchoNet native, no resampling | 14×14 |
| 224 | nearest ×2, exactly invertible via 2×2 box | 28×28 |

Set `ECHONET` at the top of the script to the dataset root. Training uses
`Split == TRAIN`; the per-epoch PSNR / HF-correlation / HF-power / ch-45 row is
scored on the first 30 `TEST` videos.

```bash
conda activate arash          # torch 2.4.1, diffusers 0.32.2
```

## Run 1 — 112, perceptual + GAN

```bash
python train_vae_echonet.py \
    --size 112 \
    --vgg-channel 45 --perc-weight 1.0 \
    --epochs 60 --batch 32 --lr 1e-5 \
    --disc-lr 2e-5 --disc-start 2000 --disc-weight 0.5 --disc-layers 2 \
    --out ./vae_ch45_gan_112
```

## Run 2 — 224, perceptual only

The discriminator is gated purely by `gstep >= --disc-start`, so pushing that past
the run's total step count disables the adversarial half. At `--batch 32` this run
is 933 steps/epoch × 60 epochs ≈ 56 k steps, so `10000000` leaves `g` and `d` at
exactly 0 throughout.

```bash
python train_vae_echonet.py \
    --size 224 \
    --vgg-channel 45 --perc-weight 1.0 \
    --epochs 60 --batch 32 --lr 1e-5 \
    --disc-start 10000000 \
    --out ./vae_ch45_perc_224
```

## Run 3 — 224, perceptual + GAN

```bash
python train_vae_echonet.py \
    --size 224 \
    --vgg-channel 45 --perc-weight 1.0 \
    --epochs 60 --batch 32 --lr 1e-5 \
    --disc-lr 2e-5 --disc-start 2000 --disc-weight 0.5 --disc-layers 2 \
    --out ./vae_ch45_gan_224
```

Add `--resume` to any of these, `--out` unchanged, to continue from that run's
latest checkpoint.

## Notes

* **The distributed `vae_gan_224` checkpoint was trained with full LPIPS**, not
  ch-45 — it predates this version of the script. The three commands above produce
  ch-45 weights and write to `vae_ch45_*` directories so they cannot overwrite the
  LPIPS runs. The downstream video model loads `vae_gan.pth`, a decoder state dict
  exported from the LPIPS `vae_gan_224` run, so switching it to a ch-45 decoder
  means re-exporting that file.
* **Loss scale.** The ch-45 term sits around 0.3–0.5 here while pixel MSE sits
  around 0.01, so at `--perc-weight 1.0` the perceptual term dominates by 30–50×, as
  it does on the private dataset. Lower `--perc-weight` first if reconstructions
  drift in brightness or geometry.
* **Per-epoch log line** breaks out both terms —
  `Epoch N: rec … mse … perc … g … d … adaptive_w … step … Ns` — so the balance
  between the pixel and perceptual halves stays visible during the run.
* **Latent capacity, not training length, is the binding constraint.** In the LPIPS
  sweeps native 112 scored PSNR 23.00 dB / LPIPS 0.3356, versus 27.00 / 0.1478 at
  cubic-256 and 25.75 / 0.1805 at nearest-224. Those LPIPS figures are reported as a
  metric, not as the training objective.
