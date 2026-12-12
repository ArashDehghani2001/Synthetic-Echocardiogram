# VAE fine-tuning — private dataset

`train_vae_allviews.py` fine-tunes the Stable Video Diffusion autoencoder
(`AutoencoderKLTemporalDecoder`) on the `All_views` studies with **MSE + a
single-VGG-channel perceptual loss**. No discriminator.

The perceptual term is the squared error of **channel 45 of VGG16 `relu1_2`** — VGG
`features[0:4]`, LPIPS' `slice1`, reduced to one channel, fed inputs in [-1, 1] with
no ImageNet normalisation, weights frozen. Channel 45 carries the largest share of
the stock autoencoder's `relu1_2` error on this data (0.569, rank 1 of 64) and
responds to speckle rather than edges, which is why it replaces full LPIPS.
`--vgg-channel -1` falls back to all 64 channels.

Studies are sorted by folder name; the first 191 are TRAIN and the next 41
VALIDATION by default. Verify the actual acquisition identities and subject separation against the manuscript split before training.

Dependencies are listed in [`../../../README.md`](../../../README.md#requirements).

## Run 1 — decoder only

The encoder is frozen by default, so the latent space stays the stock SVD one and
anything already trained against it remains valid.

```bash
python train_vae_allviews.py \
    --size 512 \
    --vgg-channel 45 --perc-weight 1.0 \
    --epochs 70 --batch 4 --lr 1e-4 \
    --out ./vae_allviews_ch45_512
```

## Run 2 — encoder + decoder

`--train-encoder` **changes the latent space**, so the LIDM and the video model must
be retrained against the resulting checkpoint.

```bash
python train_vae_allviews.py \
    --size 512 \
    --vgg-channel 45 --perc-weight 1.0 --train-encoder \
    --epochs 70 --batch 4 --lr 1e-4 \
    --out ./vae_allviews_ch45_512_encdec
```

Add `--resume` to either command, `--out` unchanged, to continue from that run's
latest checkpoint. `--init` starts from a checkpoint other than stock SVD.

## Notes

* **`--size 512`** (bicubic) is the operating point the LIDM and video model were
  trained at. The resize is not exactly invertible, unlike nearest ×N, so returning
  to native 556×400 for evaluation costs a little; the baseline row printed at
  startup includes that cost, which keeps epochs comparable.
* **Loss scale.** The ch-45 term sits around 0.5–1.6 here while pixel MSE sits
  around 0.017, so at `--perc-weight 1.0` the perceptual term is 30–90× the pixel
  term. That is deliberate when texture is the objective. If reconstructions drift
  in brightness or geometry, lower `--perc-weight`; `0.05` puts the two terms at
  roughly the balance LPIPS gave.
* **These runs are not the autoencoder the released video model uses.**
  `../SVD/train_svd.py` loads `lpips_AE.pth`, an earlier LPIPS-trained VAE on the
  same data produced by `VAE/VAE.ipynb` (not included here). The two runs above are
  a later ch-45 decoder refinement scored against it.

The current trainer selects `vae_best.pth` by native-resolution validation PSNR; the manuscript specifies minimum validation loss and ReduceLROnPlateau. These training-logic differences are not changed by the new defaults. Verify the historical training configuration before claiming reproduction.
