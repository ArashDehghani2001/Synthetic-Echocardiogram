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

## Requirements

Python 3.10 and a CUDA GPU. Training and generation were run with PyTorch 2.4.1
(CUDA 12.1 build); the FID/FVD and authenticity scripts also run on PyTorch 2.5.1.

| package | version | used for |
|---|---|---|
| `torch` / `torchvision` | 2.4.1 / 0.19.1 | everything |
| `diffusers` | **0.32.2** (required) | VAE, LIDM, SVD; the SVD scripts depend on its `AutoencoderKLTemporalDecoder` API |
| `accelerate` | 1.4.0 | all training scripts |
| `transformers` | 4.57.1 | SVD image encoder (CLIP) |
| `huggingface_hub` | 0.34.4 | model downloads |
| `safetensors` | 0.6.2 | checkpoint loading |
| `einops` | 0.8.1 | SVD training |
| `numpy` | 2.2.6 | everything |
| `scipy` | 1.15.3 | metrics, authenticity |
| `pandas` | 2.3.3 | EchoNet `FileList.csv`, result tables |
| `opencv-python` | 4.12.0 | video and frame I/O |
| `pillow` | 12.2.0 | frame I/O |
| `imageio` | 2.37.0 | EchoNet pool export |
| `matplotlib` | 3.10.7 | figures |
| `tqdm` | 4.68.3 | progress bars |
| `packaging` | 25.0 | version checks |
| `scikit-learn` | 1.7.2 | `LIDM/ImageModelTraining.ipynb` only |
| `omegaconf`, `click`, `requests`, `psutil` | 2.3.1, 8.4.2, 2.32.5, 7.0.0 | StyleGAN-V metric code (`Evaluation/common`) |

```bash
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
pip install diffusers==0.32.2 accelerate==1.4.0 transformers==4.57.1 huggingface_hub==0.34.4 \
    safetensors==0.6.2 einops==0.8.1 numpy==2.2.6 scipy==1.15.3 pandas==2.3.3 \
    opencv-python==4.12.0.88 pillow==12.2.0 imageio==2.37.0 matplotlib==3.10.7 tqdm==4.68.3 \
    packaging==25.0 scikit-learn==1.7.2 omegaconf==2.3.1 click==8.4.2 requests==2.32.5 psutil==7.0.0
```

Optional, each behind its own flag in the SVD training scripts: `xformers`
(`--enable_xformers_memory_efficient_attention`), `bitsandbytes` (`--use_8bit_adam`)
and `wandb` (`--report_to wandb`). DINOv2 (authenticity) is fetched through
`torch.hub` on first use, so that step needs internet access once.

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
