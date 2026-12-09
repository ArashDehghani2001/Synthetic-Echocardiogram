# Synthetic Cine Echocardiography — training code

Training code for the three stages of each pipeline, one folder per stage, with a
README in each giving the exact command that reproduces the run.

```
LIDM/        ImageModelTraining.ipynb     ONE notebook, BOTH datasets
                                          latent image DDPM; 64x64 latents (private),
                                          32x32 (EchoNet). Config A / B in its README.

Private dataset/Training/
    VAE/     train_vae_allviews.py        MSE + VGG relu1_2 ch-45 perceptual
    SVD/     train_svd.py + fineTune.sh   LVDM, 25 frames at 512x512
                                          historical record for checkpoint-39500

EchoNetDynamic/training/
    VAE/     train_vae_echonet.py         MSE + VGG relu1_2 ch-45 + PatchGAN
    SVD/     train_svd_echo_cond.py + finetune_echo_cond.sh
                                          LVDM, 50 frames at 256x256, EF-conditioned
                                          maintained superset: --dataset_type frames
                                          also reads the private layout

Evaluation/
    common/                  shared FID/FVD driver, authenticity core, SGV patches
    Private dataset/         pool build + score, authenticity ladder
    EchoNetDynamic/          pool build + score, authenticity (repeated -> full)
```

## Shared vs per-dataset

The **architecture is the same for both datasets at every stage** — what differs is
configuration (input size, clip length, EF conditioning, which autoencoder), not the
model. Where that made two files identical, there is now one:

* **LIDM** — one notebook at `LIDM/`. The two dataset trees previously held
  byte-identical copies of it. `sample_size` (64 vs 32) is the only field that
  differs between the resulting checkpoints.
* **LVDM** — two files kept deliberately. `train_svd_echo_cond.py` is a superset of
  `train_svd.py` and can read either dataset, but `train_svd.py` is what produced
  the published private checkpoint and the two have not been verified as
  training-equivalent. Each SVD README says which role it plays.
* **VAE** — two files, because the data readers genuinely differ (study folders of
  PNGs vs `FileList.csv` + `.avi`) and only the EchoNet side has the PatchGAN half.
  The perceptual loss is now identical (VGG `relu1_2` channel 45) on both sides.

"LVDM" is the `SVD/` folder in each tree — the latent *video* diffusion model,
fine-tuned from Stable Video Diffusion XT.

## The two pipelines differ more than the folder names suggest

| | private (All_views) | EchoNet-Dynamic |
|---|---|---|
| native frame | 556×400 | 112×112 |
| autoencoder operates at | 512×512 (bicubic) | 256×256 (pad 8 px → 128, NEAREST ×2) |
| LIDM latent | 64×64 | 32×32 |
| clip length | 25 frames | 50 frames |
| autoencoder checkpoint | `lpips_AE.pth` (**modified encoder**) | `vae_gan.pth` (stock encoder) |
| EF conditioning | none (no EF labels) | yes, `--condition_on_ef --ef_scale=3.0` |

The two autoencoders have **different latent spaces**, so checkpoints are not
interchangeable between the pipelines at any stage. Each tree's LIDM and LVDM must
be trained against that tree's autoencoder.

## Stage order

1. **VAE** — fine-tune the SVD autoencoder on the target data.
2. **LIDM** — train the latent image DDPM against that autoencoder's encoder, to
   generate the conditioning frame.
3. **LVDM** — fine-tune SVD-XT image-to-video from that conditioning frame.

## Environment

Generation and training need `diffusers 0.32.2`:

```
conda activate arash            # local:  torch 2.4.1, diffusers 0.32.2
conda activate pytorch-cuda     # cluster: same, loaded after module load cuda/11.7.1
```

Analysis and figure scripts under `Evaluation/` run in a separate
environment (`sam2env`: torch 2.5.1, scipy, cv2, PIL, python-docx).

## Checkpoints not included here

Three state dicts are loaded by hardcoded or default paths and are not produced by
any script in this folder:

* `lpips_AE.pth` — the private autoencoder, loaded by `train_svd.py` (line 718) and
  by the evaluation pipeline. Produced by `VAE/VAE.ipynb`.
* `vae_gan.pth` — the EchoNet decoder, `--vae_ckpt` default for both EchoNet LVDM
  runs. Exported from a `vae_gan_224` checkpoint, which was trained with LPIPS; see
  `EchoNetDynamic/training/VAE/README.md` on reproducing it with the ch-45 loss the
  script now uses.
* `ddpm-512Epoch149/` and `ddpm-256padEpoch{N}/` — the trained LIDM pipelines the
  generation code loads, from `LIDM/` configs A and B respectively.
