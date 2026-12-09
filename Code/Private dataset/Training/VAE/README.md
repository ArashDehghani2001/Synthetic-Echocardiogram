# VAE fine-tuning — private dataset (All_views)

`train_vae_allviews.py` fine-tunes the Stable Video Diffusion autoencoder
(`AutoencoderKLTemporalDecoder`) on the private `All_views` studies with
**MSE + a single-VGG-channel perceptual loss**.

The perceptual term is the squared error of **channel 45 of VGG16 `relu1_2`**
(`--vgg-channel 45`). Channel 45 carries the largest share of the stock
autoencoder's `relu1_2` error on this data (0.569, rank 1 of 64) and responds to
speckle rather than to edges, which is why it was selected in place of full
LPIPS. No discriminator and no LPIPS network are used here.

* **Resolution**: `--size 512` (bicubic). 512 is the intended operating point and
  matches the resolution the downstream latent image/video models were trained at.
* **Split**: studies sorted by folder name — the first 191 are TRAIN, the next 40
  VALIDATION. This is the same positional split used for the authenticity and
  classifier tests, so a model trained here can be scored against those without
  leakage.
* **Init**: the stock SVD VAE unless `--init` is given.

## Environment

```
conda activate arash          # torch 2.4.1, diffusers 0.32.2
```

## Run 1 — decoder only (encoder frozen)

The encoder is frozen by default, so the latent space stays the stock SVD one and
anything already trained against that latent space (the latent image DDPM, the
video model) remains valid.

```bash
python train_vae_allviews.py \
    --size 512 \
    --vgg-channel 45 \
    --perc-weight 1.0 \
    --epochs 60 \
    --batch 4 \
    --lr 1e-5 \
    --out ./vae_allviews_ch45_512
```

## Run 2 — encoder + decoder

`--train-encoder` unfreezes the encoder. This **changes the latent space**, so the
latent image DDPM and the video model must be retrained against the resulting
checkpoint; a previously trained UNet is no longer valid with it.

```bash
python train_vae_allviews.py \
    --size 512 \
    --vgg-channel 45 \
    --perc-weight 1.0 \
    --train-encoder \
    --epochs 60 \
    --batch 4 \
    --lr 1e-5 \
    --out ./vae_allviews_ch45_512_encdec
```

Either run resumes from its own latest checkpoint with `--resume` (add it to the
same command line, keeping `--out` unchanged).

## Notes

* **Loss scale.** On this data the ch-45 term sits around 0.5–1.6 while pixel MSE
  sits around 0.017, so at `--perc-weight 1.0` the perceptual term is ~30–90× the
  pixel term. That is deliberate when texture is the objective. If reconstructions
  drift in brightness or geometry, lower `--perc-weight` first; `0.05` puts the two
  terms at roughly the balance LPIPS gave.
* **`--size` resizing is not exactly invertible** (unlike nearest ×N), so returning
  to native 556×400 for evaluation costs a little. The baseline row printed at
  startup already includes that cost, which is what keeps epochs comparable.
* **The video model in `../SVD/` does not load either of these checkpoints.**
  `train_svd.py` loads `./lpips_AE.pth` from a hardcoded path (line 718) — an
  earlier LPIPS-trained VAE on the same data. The two runs above are a later
  decoder refinement scored against that baseline, not the autoencoder the
  released video model was trained with. `lpips_AE.pth` is produced by
  `VAE/VAE.ipynb`, which is not included in this folder.
