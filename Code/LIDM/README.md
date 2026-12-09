# Latent image diffusion model (LIDM) — both datasets

`ImageModelTraining.ipynb` trains the stage-1 latent image DDPM: a `UNet2DModel`
that denoises 4-channel VAE latents, used to produce the conditioning frame the
video model starts from.

**One notebook trains both datasets.** It holds both data paths and is switched by
the `TrainingConfig` cell plus which dataset cell you execute. It lives here rather
than under each dataset because the two trees previously held byte-identical copies
of this file.

## Environment

```
conda activate arash          # torch 2.4.1, diffusers 0.32.2
jupyter lab ImageModelTraining.ipynb
```

## Architecture (cell 16) — identical for both datasets

```python
UNet2DModel(
    sample_size=config.latent_size,   # 64 private / 32 EchoNet
    in_channels=4, out_channels=4,
    layers_per_block=2,
    block_out_channels=(128, 256, 384, 512, 640),
    down_block_types=("DownBlock2D", "DownBlock2D", "DownBlock2D",
                      "AttnDownBlock2D", "DownBlock2D"),
    up_block_types=("UpBlock2D", "AttnUpBlock2D", "UpBlock2D",
                    "UpBlock2D", "UpBlock2D"),
    attention_head_dim=16,
    norm_num_groups=32,
    resnet_time_scale_shift="scale_shift",
)
```

154.4 M parameters. Five down blocks but **four** downsamplers, so the latent is
reduced 16× either way. `sample_size` is the **only** field that differs between
the two datasets' checkpoints.

| | private (All_views) | EchoNet-Dynamic |
|---|---|---|
| latent | 64 → 32 → 16 → 8 → 4 → 4 | 32 → 16 → 8 → 4 → 2 → 2 |
| attention | down block 3 (8×8) + mid (4×4) | down block 3 (4×4) + mid (2×2) |

Training uses an EMA of the weights (`EMAModel`, decay 0.9999) and a cosine LR
schedule with warmup. Checkpoints are written to `<output_dir>Epoch{N}/`. Cell 14
auto-detects the highest *complete* checkpoint (both `unet/config.json` and
`unet/diffusion_pytorch_model.safetensors` present, so an interrupted save is
skipped) and refuses one whose `sample_size` does not match `latent_size`.

---

## Config A — private dataset → `ddpm-512` → `ddpm-512Epoch149`

**`TrainingConfig` (cell 12)**

```python
image_size  = 512               # frames resized to 512x512 (bicubic)
latent_size = image_size // 8   # 64x64 VAE latents
output_dir  = "ddpm-512"
train_batch_size = 2
gradient_accumulation_steps = 1
num_epochs = 200                # released checkpoint is epoch 149
learning_rate = 1e-4
lr_warmup_steps = 500
mixed_precision = "fp16"
save_image_epochs = 1
save_model_epochs = 10
first_epoch = -1                # or a 64x64-latent epoch to resume
seed = 0
```

Delete the `native_size` / `pad_size` fields — those are EchoNet's
exactly-invertible 112 → 128 → 256 path and have no role here.

**Data — run cell 8, skip cell 20**

```python
dataset = ImageDataset("./all_views", 512, channels=3)
```

`ImageDataset` (cell 6) walks `os.listdir(parent_folder)[:271]` and collects every
PNG/JPG in each study folder, resizing to 512×512 and scaling to [-1, 1]. Cell 7
defines the augmented transform (random H/V flip, p=0.3).

**VAE (cell 2) — use `lpips_AE.pth`**

Replace the `vae_gan_224` auto-pick block at the bottom of cell 2 with:

```python
vae = AutoencoderKLTemporalDecoder.from_pretrained(
    "stabilityai/stable-video-diffusion-img2vid-xt", subfolder="vae",
    torch_dtype=torch.float16)
vae.load_state_dict(torch.load(r"C:\Users\Arash\lpips_AE.pth"), strict=True)
```

This matters: `lpips_AE.pth` has a **modified encoder**, i.e. a different latent
space from the stock SVD VAE, and it is the autoencoder the private video model
(`../Private dataset/Training/SVD/train_svd.py`, line 718) and the evaluation
pipeline (`../Evaluation/Private dataset/ImageModel.py`, line 26) both
load. A DDPM trained against any other encoder will not be compatible with them.

---

## Config B — EchoNet-Dynamic → `ddpm-256pad`

This is what the notebook ships configured for, so it runs top to bottom as-is,
skipping cells 8 and 19 (the private `ImageDataset` calls) and using cell 20.

**`TrainingConfig` (cell 12), as shipped**

```python
native_size = 112               # EchoNet's true frame size
pad_size    = 128               # padded intermediate; crop this border to invert
image_size  = 256               # what the VAE sees (pad_size * 2, NEAREST)
latent_size = image_size // 8   # 32x32 VAE latents
output_dir  = "ddpm-256pad"
train_batch_size = 64
gradient_accumulation_steps = 4
num_epochs = 200
learning_rate = 1e-4
lr_warmup_steps = 500
mixed_precision = "fp16"
save_image_epochs = 1
save_model_epochs = 10
first_epoch = -1                # or a 32x32-latent epoch to resume
seed = 0
```

**Why 112 → 128 → 256.** Two exactly-invertible steps: pad an 8-px black border
(112 → 128), then NEAREST ×2 (128 → 256). `unpad_to_native` in cell 20 is the exact
inverse — block-average away the integer upsample, then crop the border — so
nothing is lost round-tripping back to 112 for scoring or for handing a frame to
the video model. Note it is *not* a centre crop; cropping 256 → 112 directly would
return a zoomed-in fragment of the heart.

Padding alone would leave the heart at 112 px inside a 256 canvas: 4× the compute
for no extra detail, with 81% of the latent spent on black. The ×2 upsample is what
actually buys resolution, and it is what `vae_gan_224` was trained on (heart at
224 px). 256 // 8 = a 32×32 latent, which the 5-down-block UNet requires — the
latent must be a multiple of 16, so 14×14 and 28×28 both fail.

**Data (cell 20)** — `EchoNetFrameDataset(root, image_size, split="TRAIN")` reads
`FileList.csv`, indexes every frame of every TRAIN video via a cumulative offset
table, and applies the pad + nearest transform above. Set `root` to the
EchoNet-Dynamic directory.

**VAE (cell 2), as shipped** — auto-picks the newest `vae_epoch_*.pth` from
`C:\Users\Arash\VAE\vae_gan_224\checkpoints` (FVD 47.4 / FID 5.10 at epoch 60,
versus 104.6 / 29.7 for `vae_gan_112`). That run froze the encoder at stock —
verified bit-identical — so its latent space *is* the stock SVD one, which is what
this DDPM learns to generate. The encoder is what fixes the latents; the decoder
only matters at decode time, so a later or better decoder can be swapped in without
retraining this DDPM.

Do **not** substitute `lpips_AE.pth` here: it has a modified encoder, hence a
different latent space, and a DDPM trained against it would not be compatible with
the autoencoder this pipeline deploys.

**Batch size.** VAE encode alone at 256 measures 24.3 GB at batch 256 and 6.2 GB at
64, and the 154 M-param UNet's forward/backward comes on top of that — hence
`train_batch_size = 64` with `gradient_accumulation_steps = 4`.

`ddpm-128pad` checkpoints are **not** compatible with this 32×32-latent run.

---

**Launch (cell 35)**, either config — `notebook_launcher(train_loop, args, num_processes=1)`.
