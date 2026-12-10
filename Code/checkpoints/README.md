# Checkpoints

Every weight the evaluation code loads, where it lives, and what opens it. The
weights themselves are **not** in this repository — see the bottom of this file.

All paths are relative to **`CKPT_ROOT`**, which the scripts read from the
environment and which falls back to `PROJECT_ROOT`:

```bat
set CKPT_ROOT=D:\echo_release\checkpoints
```

## Private pipeline — 7.8 GB

| path under `CKPT_ROOT` | MB | loaded by |
|---|---|---|
| `lpips_AE.pth` | 373 | autoencoder (**modified encoder**) — `build_native_cache.py`, `ImageModel.py` |
| `ddpm-512Epoch149/unet/` | 589 | LIDM, 64×64 latents |
| `SVD/outputs/lpips/checkpoint-39500/unet/` | 5816 | LVDM — the final private checkpoint |
| `SVD/outputs/simo_spatial_scaled/image_encoder/` | 1206 | `CLIPVisionModelWithProjection` |
| `SVD/outputs/simo_spatial_scaled/feature_extractor/` | <1 | `CLIPImageProcessor` |

## EchoNet pipeline — 6.8 GB

| path under `CKPT_ROOT` | MB | loaded by |
|---|---|---|
| `ddpm-256pad/unet/` | 589 | LIDM, 32×32 latents |
| `viewResult/echonet_gan/checkpoint-10000/unet/` | 5816 | LVDM, EF-conditioned |
| `VAE/vae_gan_224/checkpoints/vae_epoch_60.pth` | 373 | decoder — `generate_synthetic_videos.py --vae` |

The EchoNet generator takes its image encoder and feature extractor from the base
SVD model on the Hub, not from a local checkpoint.

## Downloaded on first use — not staged

* `stabilityai/stable-video-diffusion-img2vid-xt` — the base SVD model both
  pipelines build on
* DINOv2 ViT-B/14 — `torch.hub`, both memorization analyses
* `inception-2015-12-05.pkl` — NVIDIA NGC, the StyleGAN-V FID detector used by the
  EchoNet memorization analysis

## Staging a copy

```bat
python stage_checkpoints.py --dest D:\echo_release\checkpoints --dry-run
python stage_checkpoints.py --dest D:\echo_release\checkpoints
python stage_checkpoints.py --dest D:\echo_release\checkpoints --verify
```

`--only private` / `--only echonet` stages one pipeline. The copy preserves the
paths in the tables above, because that is the layout the scripts' defaults expect,
and writes `manifest.csv` with a sha256 per file; `--verify` re-hashes a staged copy
against it.

Training leaves ~44 GB on disk, but inference never touches the optimizer state —
`optimizer.bin` alone is 4.1 GB in checkpoint-39500 and 8.4 GB in
checkpoint-10000. Staging copies only the 13 files the code opens: **14.76 GB**.

## Why the weights are distributed separately

Ten of the thirteen files exceed GitHub's 100 MB per-file hard limit, and the two
5.8 GB UNets exceed every Git LFS per-file cap, so they cannot live in a git
repository under any configuration. Download them from the release link, point
`CKPT_ROOT` at the result, and check it against the published `manifest.csv` with
`--verify`. The `.gitignore` here excludes the weight paths in case a copy is ever
staged into this directory.
