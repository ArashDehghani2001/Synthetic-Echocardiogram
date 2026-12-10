# Synthetic Cine Echocardiography with Latent Diffusion Models

Training and evaluation code for a three-stage latent diffusion pipeline that
generates synthetic cine echocardiography, applied to two datasets: a private
multi-view study collection (`All_views`) and the public
[EchoNet-Dynamic](https://echonet.github.io/dynamic/).

```
LIDM/                        train_lidm.py        stage 2, both datasets
Private dataset/Training/
    VAE/                     train_vae_allviews.py
    SVD/                     train_svd.py + fineTune.sh
EchoNetDynamic/training/
    VAE/                     train_vae_echonet.py
    SVD/                     train_svd_echo_cond.py + launchers
Evaluation/
    common/                  FID/FVD driver, authenticity core, StyleGAN-V patch
    Private dataset/         pool build + score, authenticity ladder
    EchoNetDynamic/          pool build + score, authenticity
checkpoints/                 what every script loads, and how to stage it
```

Each folder has a README with the exact command that reproduces its run.

## Stages

1. **VAE** — fine-tune the Stable Video Diffusion autoencoder on the target data.
2. **LIDM** — train a latent image DDPM against that autoencoder's encoder; it
   generates the conditioning frame.
3. **LVDM** — fine-tune SVD-XT image-to-video from that frame. (`SVD/` in each
   tree; "LVDM" is the latent *video* diffusion model.)

## The two configurations

The architecture is the same for both datasets at every stage. What differs is
configuration — input size, clip length, EF conditioning, and which autoencoder.

| | private (All_views) | EchoNet-Dynamic |
|---|---|---|
| native frame | 556×400 | 112×112 |
| autoencoder operates at | 512×512 (bicubic) | 256×256 (pad 8 px → 128, NEAREST ×2) |
| LIDM latent | 64×64 | 32×32 |
| clip length | 25 frames | 50 frames |
| autoencoder | `lpips_AE.pth` (**modified encoder**) | `vae_gan.pth` (stock encoder) |
| EF conditioning | none (no EF labels) | `--condition_on_ef --ef_scale 3.0` |

The two autoencoders have **different latent spaces**, so no checkpoint is
interchangeable between the pipelines at any stage. Each tree's LIDM and LVDM must
be trained against that tree's autoencoder.

Stage 2 is one script for both datasets. Stages 1 and 3 are two scripts each,
because the data readers genuinely differ (study folders of PNGs vs `FileList.csv`
+ `.avi`), only the EchoNet VAE has a PatchGAN half, and the two LVDM scripts are
kept separate as noted in their READMEs.

## Environment

```bash
conda activate arash            # training and generation: torch 2.4.1, diffusers 0.32.2
conda activate sam2env          # metrics and analysis: torch 2.5.1, scipy, cv2
```

On a cluster the training environment is `pytorch-cuda`, loaded after
`module load cuda/11.7.1`. `diffusers 0.32.2` is required — the SVD training scripts
depend on its `AutoencoderKLTemporalDecoder` API.

## Checkpoints

Model weights are **not** in this repository: ten of the thirteen files the code
loads exceed GitHub's 100 MB per-file limit, and the two 5.8 GB UNets exceed every
Git LFS cap. They are distributed separately.

Every script resolves weights through **`CKPT_ROOT`**, falling back to
`PROJECT_ROOT`:

```bash
export CKPT_ROOT=/path/to/checkpoints
```

`checkpoints/README.md` lists each file, its size and what opens it;
`checkpoints/stage_checkpoints.py` assembles the inference-only subset (14.8 GB of
the 44 GB that training leaves on disk).

Three weight files are inputs to the code rather than outputs of it:

* `lpips_AE.pth` — the private autoencoder, produced by `VAE/VAE.ipynb` (not
  included). Loaded by `train_svd.py` and by the evaluation pipeline.
* `vae_gan.pth` — the EchoNet decoder, exported from a `vae_gan_224` checkpoint.
  See `EchoNetDynamic/training/VAE/README.md`.
* `ddpm-512Epoch149/` and `ddpm-256padEpoch{N}/` — the trained LIDM pipelines the
  generation code loads, from the two `LIDM/` commands.
