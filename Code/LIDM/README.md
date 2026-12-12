# Latent image diffusion model (LIDM)

Stage 2 of both pipelines. `train_lidm.py` trains a `UNet2DModel` to denoise
4-channel latents of a frozen SVD autoencoder; its samples are the conditioning
frame the video model (stage 3) animates.

One script serves both datasets — `--dataset private` and `--dataset echonet`
differ only in the data reader and the input size.

```bash
python train_lidm.py --help
```

Dependencies are listed in [`../README.md`](../README.md#requirements).

## Private dataset → `ddpm-512Epoch149`

```bash
python train_lidm.py \
    --dataset private \
    --data-root /path/to/All_views \
    --vae-ckpt /path/to/lpips_AE.pth \
    --output-dir ddpm-512
```

For new runs, frames are resized to 512×512 (bilinear) and scaled to [-1, 1]. Defaults: `--max-studies 232`, `--image-size 512`, `--batch-size 64`, `--grad-accum 4`, and `--epochs 200`. Supply the manuscript training and validation acquisitions; sorted folder order alone cannot establish their identity. The historical checkpoint is epoch 149; its exact training configuration requires verification.

`lpips_AE.pth` has a **modified encoder**, so its latent space is not the stock SVD
one. It is the autoencoder the private video model
(`../Private dataset/Training/SVD/train_svd.py`) and the evaluation pipeline both
load, so the LIDM must be trained against it too.

## EchoNet-Dynamic → `ddpm-256pad`

```bash
python train_lidm.py \
    --dataset echonet \
    --data-root /path/to/EchoNet-Dynamic \
    --vae-ckpt /path/to/vae_gan_224/checkpoints/vae_epoch_60.pth \
    --output-dir ddpm-256pad \
    --check-encoder-is-stock
```

`--data-root` is the directory holding `FileList.csv` and `Videos/`. Every frame of
every `Split == TRAIN` video is read on demand (≈1.3 M frames). Defaults:
`--image-size 256` (32×32 latents), `--batch-size 64`, `--grad-accum 4`, `--epochs 30` — VAE encode
alone at 256 takes 6.2 GB at batch 64, and the 154 M-param UNet's forward/backward
comes on top.

**Why 112 → 128 → 256.** Pad an 8-px black border (112 → 128), then NEAREST ×2.
Both steps invert exactly, and `unpad_to_native()` is that inverse — block-average
away the upsample, then crop the border — so round-tripping to 112 for scoring loses
nothing. It is *not* a centre crop; cropping 256 → 112 directly returns a zoomed-in
fragment of the heart. Padding straight to 256 would leave the heart at 112 px and
spend 81 % of the latent on black; the ×2 upsample is what buys resolution, and is
what `vae_gan_224` was trained on.

`--check-encoder-is-stock` asserts the checkpoint's encoder is bit-identical to
stock SVD, which it is for `vae_gan_224` (that run froze the encoder). The encoder
fixes the latent space; the decoder matters only at decode time, so a better decoder
can be swapped in later without retraining this LIDM. Do **not** use
`lpips_AE.pth` here — different encoder, different latent space.

## Architecture — identical for both datasets

```python
UNet2DModel(
    sample_size=latent_size,          # 64 private / 32 EchoNet
    in_channels=4, out_channels=4,
    layers_per_block=2,
    block_out_channels=(128, 256, 384, 512, 640),
    down_block_types=("DownBlock2D", "DownBlock2D", "DownBlock2D",
                      "AttnDownBlock2D", "DownBlock2D"),
    up_block_types=("UpBlock2D", "AttnUpBlock2D", "UpBlock2D",
                    "UpBlock2D", "UpBlock2D"),
    attention_head_dim=16, norm_num_groups=32,
    resnet_time_scale_shift="scale_shift",
)
```

154.4 M parameters either way. Five down blocks but **four** downsamplers, so the
latent is reduced 16× — it must be a multiple of 16, which is why 14×14 (112) and
28×28 (224) cannot be used. `sample_size` is the only field that differs between the
two datasets' checkpoints.

| | private | EchoNet |
|---|---|---|
| latent path | 64 → 32 → 16 → 8 → 4 → 4 | 32 → 16 → 8 → 4 → 2 → 2 |
| attention | down block 3 (8×8) + mid (4×4) | down block 3 (4×4) + mid (2×2) |

## Objective and checkpointing

v-prediction DDPM, 1000 train timesteps, MSE on `v = α_t·ε − σ_t·x₀`. AdamW at
`--lr 1e-4` with a cosine schedule and 500 warmup steps, gradients clipped at 1.0,
and an EMA of the weights (decay 0.9999) used for all sampling and saving.

Each epoch writes `<output-dir>Epoch{N}/` (a `DDPMPipeline`), a sample grid to
`<output-dir>/samples/`, and a line to `<output-dir>/training_loss.txt`. Use
`--save-model-epochs N` to checkpoint less often.

`--resume` continues from the highest-numbered `Epoch{N}` folder with a complete
`unet/` (both `config.json` and the `.safetensors` present, so an interrupted save
is skipped) and refuses one whose `sample_size` does not match. It restores **UNet
weights only** — optimizer momentum, the cosine LR position and the EMA restart from
that snapshot.

---

`ImageModelTraining.ipynb` is the notebook this script was ported from, kept for
reference. The notebook is retained as historical reference; script defaults now follow the manuscript for new runs.
