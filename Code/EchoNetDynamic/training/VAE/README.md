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
scored on the first 30 `VAL` videos for new runs. Historical test-set monitoring does not establish validation-based checkpoint selection.

Dependencies are listed in [`../../../README.md`](../../../README.md#requirements).

## Run 1 — 112, perceptual + GAN

```bash
python train_vae_echonet.py \
    --size 112 \
    --vgg-channel 45 --perc-weight 1.0 \
    --epochs 100 --batch 32 --lr 1e-5 \
    --disc-lr 2e-4 --disc-start 2000 --disc-weight 0.5 --disc-layers 2 \
    --out ./vae_ch45_gan_112
```

## Run 2 — 224, perceptual only

The discriminator is gated purely by `gstep >= --disc-start`, so pushing that past
the run's total step count disables the adversarial half. The deliberately large `--disc-start` disables the adversarial half throughout this perceptual-only configuration.

```bash
python train_vae_echonet.py \
    --size 224 \
    --vgg-channel 45 --perc-weight 1.0 \
    --epochs 215 --batch 16 --lr 1e-5 \
    --disc-start 10000000 \
    --out ./vae_ch45_perc_224
```

## Run 3 — 224, perceptual + GAN

```bash
python train_vae_echonet.py \
    --size 224 \
    --vgg-channel 45 --perc-weight 1.0 \
    --epochs 100 --batch 8 --lr 1e-5 \
    --disc-lr 2e-4 --disc-start 2000 --disc-weight 0.5 --disc-layers 2 \
    --out ./vae_ch45_gan_224
```

Add `--resume` to any of these, `--out` unchanged, to continue from that run's
latest checkpoint.


